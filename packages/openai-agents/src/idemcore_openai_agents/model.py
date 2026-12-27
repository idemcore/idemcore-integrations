# SPDX-License-Identifier: Apache-2.0
"""OpenAI Agents SDK ModelProvider and Model wrapper for the Idemcore API."""

from __future__ import annotations

import json
import os
import time
import uuid
from collections.abc import AsyncIterator, Mapping
from typing import Any

import httpx
from agents.agent_output import AgentOutputSchemaBase
from agents.handoffs import Handoff
from agents.items import (
    ModelResponse,
    TResponseInputItem,
    TResponseOutputItem,
    TResponseStreamEvent,
)
from agents.model_settings import ModelSettings
from agents.models.chatcmpl_converter import Converter
from agents.models.interface import Model, ModelProvider, ModelTracing
from agents.tool import Tool
from agents.usage import Usage
from openai import Omit
from openai.types.responses import (
    Response,
    ResponseCompletedEvent,
    ResponseContentPartAddedEvent,
    ResponseContentPartDoneEvent,
    ResponseCreatedEvent,
    ResponseFunctionCallArgumentsDeltaEvent,
    ResponseFunctionToolCall,
    ResponseOutputItemAddedEvent,
    ResponseOutputItemDoneEvent,
    ResponseOutputMessage,
    ResponseOutputText,
    ResponsePromptParam,
    ResponseTextDeltaEvent,
    ResponseUsage,
)
from openai.types.responses.response_usage import InputTokensDetails, OutputTokensDetails

from .errors import IdemcoreAPIError
from .receipt import ReceiptEntry, ReceiptLedger, extract_receipt_fields
from .sse import aiter_sse_json

DEFAULT_API_BASE_URL = "https://api.idemcore.net/v1"
DEFAULT_MODEL = "qwen3-30b-a3b-fp8"
LIVE_MODELS: tuple[str, ...] = (
    "qwen3-30b-a3b-fp8",
    "qwen3-coder-30b-a3b-fp8",
    "qwen3-vl-30b-a3b-fp8",
)


def _is_omit(value: Any) -> bool:
    return isinstance(value, Omit)


def _validate_model_settings(model_settings: ModelSettings) -> None:
    if model_settings.temperature not in (None, 0, 0.0):
        raise ValueError("Idemcore uses greedy decoding; temperature must be 0 or omitted.")
    if model_settings.top_p not in (None, 1, 1.0):
        raise ValueError("Unsupported sampling parameter for Idemcore: 'top_p'")
    if model_settings.frequency_penalty not in (None, 0, 0.0):
        raise ValueError("Unsupported sampling parameter for Idemcore: 'frequency_penalty'")
    if model_settings.presence_penalty not in (None, 0, 0.0):
        raise ValueError("Unsupported sampling parameter for Idemcore: 'presence_penalty'")


def _extract_error_message(response: httpx.Response, body: Any) -> str:
    if isinstance(body, Mapping):
        err = body.get("error")
        if isinstance(err, Mapping) and isinstance(err.get("message"), str):
            return err["message"]
        if isinstance(body.get("message"), str):
            return body["message"]
        if isinstance(body.get("detail"), str):
            return body["detail"]
    text = response.text.strip()
    if text:
        return text[:400]
    return f"HTTP {response.status_code}"


def _parse_error_body(response: httpx.Response) -> Any:
    try:
        return response.json()
    except Exception:
        return response.text


def _build_usage(raw_usage: Any) -> Usage:
    if not isinstance(raw_usage, Mapping):
        return Usage(requests=1)
    prompt_tokens = int(raw_usage.get("prompt_tokens") or 0)
    completion_tokens = int(raw_usage.get("completion_tokens") or 0)
    total_tokens = int(raw_usage.get("total_tokens") or (prompt_tokens + completion_tokens))
    return Usage(
        requests=1,
        input_tokens=prompt_tokens,
        output_tokens=completion_tokens,
        total_tokens=total_tokens,
    )


def _zero_token_details(cls: type[Any], defaults: dict[str, int]) -> Any:
    kwargs: dict[str, Any] = {}
    for field_name, field_info in cls.model_fields.items():
        if field_name in defaults:
            kwargs[field_name] = defaults[field_name]
        elif field_info.is_required():
            kwargs[field_name] = 0
    return cls(**kwargs)


def _build_response_usage(raw_usage: Any) -> ResponseUsage | None:
    if not isinstance(raw_usage, Mapping):
        return None
    prompt_tokens = int(raw_usage.get("prompt_tokens") or 0)
    completion_tokens = int(raw_usage.get("completion_tokens") or 0)
    total_tokens = int(raw_usage.get("total_tokens") or (prompt_tokens + completion_tokens))
    return ResponseUsage(
        input_tokens=prompt_tokens,
        input_tokens_details=_zero_token_details(InputTokensDetails, {"cached_tokens": 0}),
        output_tokens=completion_tokens,
        output_tokens_details=_zero_token_details(OutputTokensDetails, {"reasoning_tokens": 0}),
        total_tokens=total_tokens,
    )


def _normalize_tool_arguments(raw_args: Any) -> str:
    if isinstance(raw_args, str):
        return raw_args
    if raw_args is None:
        return "{}"
    return json.dumps(raw_args, separators=(",", ":"), ensure_ascii=False)


class IdemcoreModel(Model):
    """OpenAI Agents SDK Model calling Idemcore's /v1/chat/completions endpoint."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 60.0,
        max_tokens: int | None = None,
        extra_headers: Mapping[str, str] | None = None,
        receipt_ledger: ReceiptLedger | None = None,
        http_client: httpx.AsyncClient | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.model = model
        self._api_key = api_key if api_key is not None else os.getenv("IDEMCORE_API_KEY")
        resolved_base = base_url or os.getenv("IDEMCORE_BASE_URL") or DEFAULT_API_BASE_URL
        self.base_url = resolved_base.rstrip("/")
        self.timeout = timeout
        self.max_tokens = max_tokens
        self._extra_headers = dict(extra_headers or {})
        self._receipt_ledger = receipt_ledger if receipt_ledger is not None else ReceiptLedger()
        self._http_client = http_client
        self._transport = transport

    @property
    def receipt_ledger(self) -> ReceiptLedger:
        """Thread-safe ledger storing receipts captured by this model."""
        return self._receipt_ledger

    @property
    def last_receipt(self) -> dict[str, Any] | None:
        """Return the most recently captured Idemcore receipt dict, if any."""
        return self._receipt_ledger.last_receipt

    @property
    def receipts(self) -> list[dict[str, Any]]:
        """Return all captured Idemcore receipt dicts in chronological order."""
        return self._receipt_ledger.receipts

    @property
    def receipt_entries(self) -> list[ReceiptEntry]:
        """Return all recorded receipt entries in chronological order."""
        return self._receipt_ledger.entries

    def clear_receipts(self) -> None:
        """Clear all recorded receipts from the ledger."""
        self._receipt_ledger.clear()

    def _headers(self, model_settings: ModelSettings) -> dict[str, str]:
        if not self._api_key:
            raise IdemcoreAPIError(
                "Idemcore API key is required. Pass api_key or set IDEMCORE_API_KEY."
            )
        headers: dict[str, str] = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        headers.update(self._extra_headers)
        if isinstance(model_settings.extra_headers, Mapping):
            for key, value in model_settings.extra_headers.items():
                headers[str(key)] = str(value)
        return headers

    def _build_payload(
        self,
        *,
        system_instructions: str | None,
        input: str | list[TResponseInputItem],
        model_settings: ModelSettings,
        tools: list[Tool],
        output_schema: AgentOutputSchemaBase | None,
        handoffs: list[Handoff],
        stream: bool,
    ) -> dict[str, Any]:
        _validate_model_settings(model_settings)

        messages: list[dict[str, Any]] = []
        if system_instructions:
            messages.append({"role": "system", "content": system_instructions})

        converted = Converter.items_to_messages(input, model=self.model)
        messages.extend(dict(item) for item in converted)

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": 0,
            "stream": stream,
        }
        if stream:
            payload["stream_options"] = {"include_usage": True}

        effective_max_tokens = (
            model_settings.max_tokens if model_settings.max_tokens is not None else self.max_tokens
        )
        if effective_max_tokens is not None:
            if effective_max_tokens <= 0:
                raise ValueError("max_tokens must be a positive number.")
            payload["max_tokens"] = int(effective_max_tokens)

        openai_tools: list[dict[str, Any]] = []
        for tool in tools:
            openai_tools.append(dict(Converter.tool_to_openai(tool)))
        for handoff in handoffs:
            openai_tools.append(dict(Converter.convert_handoff_tool(handoff)))

        if openai_tools:
            payload["tools"] = openai_tools
            tool_choice = Converter.convert_tool_choice(model_settings.tool_choice)
            if tool_choice is not None and not _is_omit(tool_choice):
                payload["tool_choice"] = tool_choice
            if model_settings.parallel_tool_calls is not None:
                payload["parallel_tool_calls"] = bool(model_settings.parallel_tool_calls)

        response_format = Converter.convert_response_format(output_schema)
        if response_format is not None and not _is_omit(response_format):
            payload["response_format"] = response_format

        if isinstance(model_settings.extra_body, Mapping):
            for key, value in model_settings.extra_body.items():
                if key not in ("model", "messages", "stream"):
                    payload[str(key)] = value

        return payload

    def _make_client(self) -> tuple[httpx.AsyncClient, bool]:
        if self._http_client is not None:
            return self._http_client, False
        client = httpx.AsyncClient(timeout=self.timeout, transport=self._transport)
        return client, True

    async def get_response(
        self,
        system_instructions: str | None,
        input: str | list[TResponseInputItem],
        model_settings: ModelSettings,
        tools: list[Tool],
        output_schema: AgentOutputSchemaBase | None,
        handoffs: list[Handoff],
        tracing: ModelTracing,
        *,
        previous_response_id: str | None = None,
        conversation_id: str | None = None,
        prompt: ResponsePromptParam | None = None,
    ) -> ModelResponse:
        del tracing, previous_response_id, conversation_id, prompt
        payload = self._build_payload(
            system_instructions=system_instructions,
            input=input,
            model_settings=model_settings,
            tools=tools,
            output_schema=output_schema,
            handoffs=handoffs,
            stream=False,
        )
        headers = self._headers(model_settings)
        url = f"{self.base_url}/chat/completions"

        client, owns_client = self._make_client()
        try:
            try:
                response = await client.post(url, headers=headers, json=payload)
            except httpx.HTTPError as exc:
                raise IdemcoreAPIError(f"Idemcore HTTP request failed: {exc}") from exc

            if response.status_code >= 400:
                body = _parse_error_body(response)
                raise IdemcoreAPIError(
                    _extract_error_message(response, body),
                    status_code=response.status_code,
                    response_body=body,
                )

            try:
                data = response.json()
            except ValueError as exc:
                raise IdemcoreAPIError(f"Invalid JSON response from Idemcore: {exc}") from exc
        finally:
            if owns_client:
                await client.aclose()

        if not isinstance(data, Mapping):
            raise IdemcoreAPIError("Expected a JSON object from Idemcore /chat/completions.")

        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise IdemcoreAPIError(
                "Idemcore response contained no choices.",
                response_body=dict(data),
            )

        choice0 = choices[0] if isinstance(choices[0], Mapping) else {}
        message = choice0.get("message") if isinstance(choice0.get("message"), Mapping) else {}

        response_id = str(data.get("id") or f"resp_{uuid.uuid4().hex}")
        request_id = response.headers.get("x-request-id") or response.headers.get(
            "x-idemcore-request-id"
        )

        receipt_fields = extract_receipt_fields(data, response.headers)
        self._receipt_ledger.record(
            model=str(data.get("model") or self.model),
            response_id=response_id,
            fields=receipt_fields,
        )

        output_items: list[TResponseOutputItem] = []
        raw_content = message.get("content")
        tool_calls = message.get("tool_calls")

        if isinstance(raw_content, str) and (raw_content or not tool_calls):
            output_items.append(
                ResponseOutputMessage(
                    id=f"msg_{uuid.uuid4().hex}",
                    type="message",
                    role="assistant",
                    status="completed",
                    content=[
                        ResponseOutputText(
                            type="output_text",
                            text=raw_content,
                            annotations=[],
                        )
                    ],
                )
            )

        if isinstance(tool_calls, list):
            for idx, tc in enumerate(tool_calls):
                if not isinstance(tc, Mapping):
                    continue
                fn = tc.get("function") if isinstance(tc.get("function"), Mapping) else {}
                call_id = str(tc.get("id") or f"call_{uuid.uuid4().hex}_{idx}")
                fn_name = str(fn.get("name") or "")
                fn_args = _normalize_tool_arguments(fn.get("arguments"))
                output_items.append(
                    ResponseFunctionToolCall(
                        id=call_id,
                        call_id=call_id,
                        name=fn_name,
                        arguments=fn_args,
                        type="function_call",
                        status="completed",
                    )
                )

        usage = _build_usage(data.get("usage"))
        return ModelResponse(
            output=output_items,
            usage=usage,
            response_id=response_id,
            request_id=request_id,
        )

    async def stream_response(
        self,
        system_instructions: str | None,
        input: str | list[TResponseInputItem],
        model_settings: ModelSettings,
        tools: list[Tool],
        output_schema: AgentOutputSchemaBase | None,
        handoffs: list[Handoff],
        tracing: ModelTracing,
        *,
        previous_response_id: str | None = None,
        conversation_id: str | None = None,
        prompt: ResponsePromptParam | None = None,
    ) -> AsyncIterator[TResponseStreamEvent]:
        del tracing, previous_response_id, conversation_id, prompt
        payload = self._build_payload(
            system_instructions=system_instructions,
            input=input,
            model_settings=model_settings,
            tools=tools,
            output_schema=output_schema,
            handoffs=handoffs,
            stream=True,
        )
        headers = self._headers(model_settings)
        headers["Accept"] = "text/event-stream"
        url = f"{self.base_url}/chat/completions"

        client, owns_client = self._make_client()
        seq = 0

        def _next_seq() -> int:
            nonlocal seq
            current = seq
            seq += 1
            return current

        try:
            try:
                stream_cm = client.stream("POST", url, headers=headers, json=payload)
                response = await stream_cm.__aenter__()
            except httpx.HTTPError as exc:
                raise IdemcoreAPIError(f"Idemcore streaming request failed: {exc}") from exc

            try:
                if response.status_code >= 400:
                    await response.aread()
                    body = _parse_error_body(response)
                    raise IdemcoreAPIError(
                        _extract_error_message(response, body),
                        status_code=response.status_code,
                        response_body=body,
                    )

                response_id = f"resp_{uuid.uuid4().hex}"
                created_at = float(int(time.time()))
                resolved_model = self.model
                parallel_tools = bool(payload.get("parallel_tool_calls", False))

                initial_response = Response(
                    id=response_id,
                    created_at=created_at,
                    model=resolved_model,
                    object="response",
                    output=[],
                    parallel_tool_calls=parallel_tools,
                    tool_choice="auto",
                    tools=[],
                    status="in_progress",
                )
                yield ResponseCreatedEvent(
                    type="response.created",
                    response=initial_response,
                    sequence_number=_next_seq(),
                )

                next_output_index = 0
                text_item_id: str | None = None
                text_output_index: int | None = None
                text_chunks: list[str] = []

                tool_states: dict[int, dict[str, Any]] = {}
                merged_receipt_fields: dict[str, Any] = extract_receipt_fields({}, response.headers)
                raw_usage: Mapping[str, Any] | None = None

                try:
                    async for chunk in aiter_sse_json(response.aiter_lines()):
                        if isinstance(chunk.get("id"), str) and chunk["id"]:
                            response_id = chunk["id"]
                        if isinstance(chunk.get("model"), str) and chunk["model"]:
                            resolved_model = chunk["model"]
                        if isinstance(chunk.get("created"), (int, float)):
                            created_at = float(chunk["created"])
                        if isinstance(chunk.get("usage"), Mapping):
                            raw_usage = chunk["usage"]

                        chunk_fields = extract_receipt_fields(chunk, response.headers)
                        for key, value in chunk_fields.items():
                            if value is not None:
                                merged_receipt_fields[key] = value

                        choices = chunk.get("choices")
                        if not isinstance(choices, list) or not choices:
                            continue
                        choice0 = choices[0] if isinstance(choices[0], Mapping) else {}
                        delta = (
                            choice0.get("delta")
                            if isinstance(choice0.get("delta"), Mapping)
                            else {}
                        )

                        delta_text = delta.get("content")
                        if isinstance(delta_text, str) and delta_text:
                            if text_item_id is None:
                                text_item_id = f"msg_{uuid.uuid4().hex}"
                                text_output_index = next_output_index
                                next_output_index += 1
                                yield ResponseOutputItemAddedEvent(
                                    type="response.output_item.added",
                                    output_index=text_output_index,
                                    item=ResponseOutputMessage(
                                        id=text_item_id,
                                        type="message",
                                        role="assistant",
                                        status="in_progress",
                                        content=[],
                                    ),
                                    sequence_number=_next_seq(),
                                )
                                yield ResponseContentPartAddedEvent(
                                    type="response.content_part.added",
                                    item_id=text_item_id,
                                    output_index=text_output_index,
                                    content_index=0,
                                    part=ResponseOutputText(
                                        type="output_text",
                                        text="",
                                        annotations=[],
                                    ),
                                    sequence_number=_next_seq(),
                                )
                            text_chunks.append(delta_text)
                            assert text_output_index is not None
                            yield ResponseTextDeltaEvent(
                                type="response.output_text.delta",
                                item_id=text_item_id,
                                output_index=text_output_index,
                                content_index=0,
                                delta=delta_text,
                                logprobs=[],
                                sequence_number=_next_seq(),
                            )

                        delta_tools = delta.get("tool_calls")
                        if isinstance(delta_tools, list):
                            for tc_delta in delta_tools:
                                if not isinstance(tc_delta, Mapping):
                                    continue
                                tc_idx = int(tc_delta.get("index") or 0)
                                state = tool_states.get(tc_idx)
                                if state is None:
                                    state = {
                                        "id": str(
                                            tc_delta.get("id")
                                            or f"call_{uuid.uuid4().hex}_{tc_idx}"
                                        ),
                                        "name": "",
                                        "arguments": [],
                                        "output_index": next_output_index,
                                        "added": False,
                                    }
                                    next_output_index += 1
                                    tool_states[tc_idx] = state
                                elif isinstance(tc_delta.get("id"), str) and tc_delta["id"]:
                                    state["id"] = tc_delta["id"]

                                fn = (
                                    tc_delta.get("function")
                                    if isinstance(tc_delta.get("function"), Mapping)
                                    else {}
                                )
                                if isinstance(fn.get("name"), str) and fn["name"]:
                                    state["name"] += fn["name"]

                                if not state["added"] and state["name"]:
                                    state["added"] = True
                                    yield ResponseOutputItemAddedEvent(
                                        type="response.output_item.added",
                                        output_index=state["output_index"],
                                        item=ResponseFunctionToolCall(
                                            id=state["id"],
                                            call_id=state["id"],
                                            name=state["name"],
                                            arguments="",
                                            type="function_call",
                                            status="in_progress",
                                        ),
                                        sequence_number=_next_seq(),
                                    )

                                arg_delta = fn.get("arguments")
                                if isinstance(arg_delta, str) and arg_delta:
                                    state["arguments"].append(arg_delta)
                                    if state["added"]:
                                        yield ResponseFunctionCallArgumentsDeltaEvent(
                                            type="response.function_call_arguments.delta",
                                            item_id=state["id"],
                                            output_index=state["output_index"],
                                            delta=arg_delta,
                                            sequence_number=_next_seq(),
                                        )
                except httpx.HTTPError as exc:
                    raise IdemcoreAPIError(f"Idemcore SSE stream interrupted: {exc}") from exc

                final_items_by_index: list[tuple[int, TResponseOutputItem]] = []

                if text_item_id is not None and text_output_index is not None:
                    full_text = "".join(text_chunks)
                    final_part = ResponseOutputText(
                        type="output_text",
                        text=full_text,
                        annotations=[],
                    )
                    yield ResponseContentPartDoneEvent(
                        type="response.content_part.done",
                        item_id=text_item_id,
                        output_index=text_output_index,
                        content_index=0,
                        part=final_part,
                        sequence_number=_next_seq(),
                    )
                    final_msg = ResponseOutputMessage(
                        id=text_item_id,
                        type="message",
                        role="assistant",
                        status="completed",
                        content=[final_part],
                    )
                    yield ResponseOutputItemDoneEvent(
                        type="response.output_item.done",
                        output_index=text_output_index,
                        item=final_msg,
                        sequence_number=_next_seq(),
                    )
                    final_items_by_index.append((text_output_index, final_msg))

                for tc_idx in sorted(tool_states):
                    state = tool_states[tc_idx]
                    full_args = "".join(state["arguments"]) or "{}"
                    tc_item = ResponseFunctionToolCall(
                        id=state["id"],
                        call_id=state["id"],
                        name=state["name"],
                        arguments=full_args,
                        type="function_call",
                        status="completed",
                    )
                    if not state["added"]:
                        yield ResponseOutputItemAddedEvent(
                            type="response.output_item.added",
                            output_index=state["output_index"],
                            item=tc_item,
                            sequence_number=_next_seq(),
                        )
                    yield ResponseOutputItemDoneEvent(
                        type="response.output_item.done",
                        output_index=state["output_index"],
                        item=tc_item,
                        sequence_number=_next_seq(),
                    )
                    final_items_by_index.append((state["output_index"], tc_item))

                final_items_by_index.sort(key=lambda pair: pair[0])
                final_output = [item for _, item in final_items_by_index]

                self._receipt_ledger.record(
                    model=resolved_model,
                    response_id=response_id,
                    fields=merged_receipt_fields,
                )

                final_response = Response(
                    id=response_id,
                    created_at=created_at,
                    model=resolved_model,
                    object="response",
                    output=final_output,
                    parallel_tool_calls=parallel_tools,
                    tool_choice="auto",
                    tools=[],
                    status="completed",
                    usage=_build_response_usage(raw_usage),
                )
                yield ResponseCompletedEvent(
                    type="response.completed",
                    response=final_response,
                    sequence_number=_next_seq(),
                )
            finally:
                await stream_cm.__aexit__(None, None, None)
        finally:
            if owns_client:
                await client.aclose()


class IdemcoreModelProvider(ModelProvider):
    """OpenAI Agents SDK ModelProvider backed by Idemcore's API and a shared receipt ledger."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        default_model: str = DEFAULT_MODEL,
        timeout: float = 60.0,
        max_tokens: int | None = None,
        extra_headers: Mapping[str, str] | None = None,
        receipt_ledger: ReceiptLedger | None = None,
        http_client: httpx.AsyncClient | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._api_key = api_key if api_key is not None else os.getenv("IDEMCORE_API_KEY")
        resolved_base = base_url or os.getenv("IDEMCORE_BASE_URL") or DEFAULT_API_BASE_URL
        self.base_url = resolved_base.rstrip("/")
        self.default_model = default_model
        self.timeout = timeout
        self.max_tokens = max_tokens
        self._extra_headers = dict(extra_headers or {})
        self._receipt_ledger = receipt_ledger if receipt_ledger is not None else ReceiptLedger()
        self._http_client = http_client
        self._transport = transport

    @property
    def receipt_ledger(self) -> ReceiptLedger:
        """Shared thread-safe receipt ledger for all models created by this provider."""
        return self._receipt_ledger

    @property
    def last_receipt(self) -> dict[str, Any] | None:
        """Return the most recently captured Idemcore receipt dict across all turns."""
        return self._receipt_ledger.last_receipt

    @property
    def receipts(self) -> list[dict[str, Any]]:
        """Return all captured Idemcore receipt dicts in chronological order."""
        return self._receipt_ledger.receipts

    @property
    def receipt_entries(self) -> list[ReceiptEntry]:
        """Return all recorded receipt entries in chronological order."""
        return self._receipt_ledger.entries

    def clear_receipts(self) -> None:
        """Clear all recorded receipts from the shared ledger."""
        self._receipt_ledger.clear()

    def get_model(self, model_name: str | None) -> IdemcoreModel:
        """Return an IdemcoreModel bound to this provider's configuration and receipt ledger."""
        resolved_model = model_name or self.default_model
        return IdemcoreModel(
            model=resolved_model,
            api_key=self._api_key,
            base_url=self.base_url,
            timeout=self.timeout,
            max_tokens=self.max_tokens,
            extra_headers=self._extra_headers,
            receipt_ledger=self._receipt_ledger,
            http_client=self._http_client,
            transport=self._transport,
        )
