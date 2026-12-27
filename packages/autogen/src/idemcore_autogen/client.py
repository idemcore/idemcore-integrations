# SPDX-License-Identifier: Apache-2.0
"""Microsoft AutoGen ChatCompletionClient wrapper for the Idemcore OpenAI-compatible API."""

from __future__ import annotations

import asyncio
import json
import os
import threading
from collections.abc import AsyncGenerator, Mapping, Sequence
from types import MappingProxyType
from typing import Any, Literal

import httpx
from autogen_core import CancellationToken, FunctionCall
from autogen_core.models import (
    AssistantMessage,
    ChatCompletionClient,
    CreateResult,
    FinishReasons,
    FunctionExecutionResultMessage,
    LLMMessage,
    ModelCapabilities,
    ModelFamily,
    ModelInfo,
    RequestUsage,
    SystemMessage,
    UserMessage,
)
from autogen_core.tools import Tool, ToolSchema
from pydantic import BaseModel

from .errors import IdemcoreAPIError
from .receipt import ReceiptEntry, ReceiptLedger, extract_receipt_fields
from .sse import aiter_sse_json

DEFAULT_BASE_URL = "https://api.idemcore.net/v1"
DEFAULT_MODEL = "qwen3-30b-a3b-fp8"
SUPPORTED_MODELS: tuple[str, ...] = (
    "qwen3-30b-a3b-fp8",
    "qwen3-coder-30b-a3b-fp8",
    "qwen3-vl-30b-a3b-fp8",
)
MODEL_CONTEXT_WINDOWS: Mapping[str, int] = MappingProxyType(
    {
        "qwen3-30b-a3b-fp8": 131072,
        "qwen3-coder-30b-a3b-fp8": 131072,
        "qwen3-vl-30b-a3b-fp8": 131072,
    }
)
DEFAULT_CONTEXT_WINDOW = 131072
_EMPTY_MAPPING: Mapping[str, Any] = MappingProxyType({})
_RECEIPT_KEYS = (
    "idemcore",
    "idemcore_receipt",
    "receipt",
    "receipt_id",
    "receipt_sha256",
    "idemcore_salt",
    "idemcore_privacy",
    "salt",
    "privacy",
)


def _validate_temperature(temperature: float) -> float:
    temp = float(temperature)
    if temp != 0.0:
        raise ValueError(
            "Idemcore requires greedy decoding with temperature=0.0; "
            f"received temperature={temperature!r}."
        )
    return 0.0


def _normalize_finish_reason(raw: Any) -> FinishReasons:
    if raw == "stop":
        return "stop"
    if raw == "length":
        return "length"
    if raw in ("tool_calls", "function_call"):
        return "function_calls"
    if raw == "content_filter":
        return "content_filter"
    return "unknown"


def _convert_messages(messages: Sequence[LLMMessage]) -> list[dict[str, Any]]:
    """Convert AutoGen LLMMessage objects to OpenAI-compatible chat message dicts."""
    converted: list[dict[str, Any]] = []
    for msg in messages:
        if isinstance(msg, SystemMessage):
            converted.append({"role": "system", "content": msg.content})
        elif isinstance(msg, UserMessage):
            if isinstance(msg.content, str):
                converted.append({"role": "user", "content": msg.content})
            else:
                text_parts: list[str] = []
                for part in msg.content:
                    if isinstance(part, str):
                        text_parts.append(part)
                    else:
                        raise ValueError(
                            "Non-text UserMessage parts (such as images) are not supported "
                            "by text-mode Idemcore models."
                        )
                converted.append({"role": "user", "content": "\n".join(text_parts)})
        elif isinstance(msg, AssistantMessage):
            if isinstance(msg.content, str):
                converted.append({"role": "assistant", "content": msg.content})
            else:
                tool_calls = [
                    {
                        "id": fc.id,
                        "type": "function",
                        "function": {"name": fc.name, "arguments": fc.arguments},
                    }
                    for fc in msg.content
                ]
                converted.append(
                    {
                        "role": "assistant",
                        "content": msg.thought if msg.thought else None,
                        "tool_calls": tool_calls,
                    }
                )
        elif isinstance(msg, FunctionExecutionResultMessage):
            for result in msg.content:
                converted.append(
                    {
                        "role": "tool",
                        "tool_call_id": result.call_id,
                        "name": result.name,
                        "content": result.content,
                    }
                )
        else:
            raise TypeError(f"Unsupported AutoGen message type: {type(msg).__name__}")
    return converted


def _convert_tools(tools: Sequence[Tool | ToolSchema]) -> list[dict[str, Any]]:
    """Convert AutoGen Tool or ToolSchema objects to OpenAI function tool definitions."""
    formatted: list[dict[str, Any]] = []
    for item in tools:
        schema: Mapping[str, Any] = item if isinstance(item, Mapping) else item.schema
        fn: dict[str, Any] = {"name": schema["name"]}
        if "description" in schema and schema["description"] is not None:
            fn["description"] = schema["description"]
        if "parameters" in schema and schema["parameters"] is not None:
            fn["parameters"] = dict(schema["parameters"])
        if "strict" in schema and schema["strict"] is not None:
            fn["strict"] = bool(schema["strict"])
        formatted.append({"type": "function", "function": fn})
    return formatted


def _convert_tool_choice(
    tool_choice: Tool | Literal["auto", "required", "none"],
) -> str | dict[str, Any]:
    if isinstance(tool_choice, str):
        return tool_choice
    return {"type": "function", "function": {"name": tool_choice.name}}


def _parse_usage(usage_raw: Any) -> RequestUsage:
    if not isinstance(usage_raw, Mapping):
        return RequestUsage(prompt_tokens=0, completion_tokens=0)
    prompt_tokens = int(usage_raw.get("prompt_tokens") or 0)
    completion_tokens = int(usage_raw.get("completion_tokens") or 0)
    return RequestUsage(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens)


def _parse_tool_calls(raw_tool_calls: Any) -> list[FunctionCall]:
    if not isinstance(raw_tool_calls, list):
        return []
    calls: list[FunctionCall] = []
    for idx, item in enumerate(raw_tool_calls):
        if not isinstance(item, Mapping):
            continue
        fn = item.get("function") if isinstance(item.get("function"), Mapping) else {}
        call_id = str(item.get("id") or f"call_{idx}")
        name = str(fn.get("name") or "")
        arguments = fn.get("arguments")
        if not isinstance(arguments, str):
            arguments = json.dumps(arguments if arguments is not None else {}, ensure_ascii=False)
        calls.append(FunctionCall(id=call_id, name=name, arguments=arguments))
    return calls


def _extract_error_message(response: httpx.Response) -> tuple[str, Any]:
    body: Any = None
    try:
        body = response.json()
    except ValueError:
        body = response.text
    if isinstance(body, Mapping):
        err = body.get("error")
        if isinstance(err, Mapping) and isinstance(err.get("message"), str):
            return err["message"], body
        if isinstance(body.get("message"), str):
            return body["message"], body
    return f"Idemcore API request failed with HTTP {response.status_code}.", body


class IdemcoreChatCompletionClient(ChatCompletionClient):
    """AutoGen ChatCompletionClient calling Idemcore's OpenAI-compatible chat API.

    Every completion turn enforces temperature=0.0 and records the returned
    signed Idemcore receipt in a thread-safe ReceiptLedger.
    """

    def __init__(
        self,
        *,
        model: str = DEFAULT_MODEL,
        api_key: str | None = None,
        base_url: str | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        timeout: float = 60.0,
        default_headers: Mapping[str, str] | None = None,
        model_info: ModelInfo | None = None,
        context_window: int | None = None,
        receipt_ledger: ReceiptLedger | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._model = model
        self._api_key = api_key if api_key is not None else os.environ.get("IDEMCORE_API_KEY")
        resolved_base = (
            base_url
            if base_url is not None
            else (os.environ.get("IDEMCORE_BASE_URL") or DEFAULT_BASE_URL)
        )
        self._base_url = resolved_base.rstrip("/")
        self._temperature = _validate_temperature(temperature)
        self._max_tokens = max_tokens
        self._timeout = float(timeout)
        self._default_headers = dict(default_headers) if default_headers else {}
        self._model_info: ModelInfo = (
            dict(model_info)  # type: ignore[assignment]
            if model_info is not None
            else ModelInfo(
                vision=False,
                function_calling=True,
                json_output=True,
                family=ModelFamily.UNKNOWN,
                structured_output=True,
                multiple_system_messages=True,
            )
        )
        self._context_window = (
            int(context_window)
            if context_window is not None
            else MODEL_CONTEXT_WINDOWS.get(model, DEFAULT_CONTEXT_WINDOW)
        )
        self._ledger = receipt_ledger if receipt_ledger is not None else ReceiptLedger()
        self._http_client = http_client
        self._owns_http_client = http_client is None
        self._usage_lock = threading.Lock()
        self._actual_prompt_tokens = 0
        self._actual_completion_tokens = 0
        self._total_prompt_tokens = 0
        self._total_completion_tokens = 0

    @property
    def model(self) -> str:
        """Return the configured Idemcore model identifier."""
        return self._model

    @property
    def base_url(self) -> str:
        """Return the configured Idemcore API base URL."""
        return self._base_url

    @property
    def receipt_ledger(self) -> ReceiptLedger:
        """Return the thread-safe receipt ledger attached to this client."""
        return self._ledger

    @property
    def last_receipt(self) -> dict[str, Any] | None:
        """Return a shallow copy of the most recently captured receipt dict, if any."""
        return self._ledger.last_receipt

    @property
    def last_receipt_entry(self) -> ReceiptEntry | None:
        """Return the most recently recorded turn receipt entry, if any."""
        return self._ledger.last_entry

    @property
    def receipts(self) -> list[dict[str, Any]]:
        """Return shallow copies of all captured receipt dicts in chronological order."""
        return self._ledger.receipts

    @property
    def receipt_entries(self) -> list[ReceiptEntry]:
        """Return all recorded turn receipt entries in chronological order."""
        return self._ledger.entries

    def clear_receipts(self) -> None:
        """Clear all recorded receipt entries from the attached ledger."""
        self._ledger.clear()

    @property
    def model_info(self) -> ModelInfo:
        """Return AutoGen ModelInfo describing this model's capabilities."""
        return dict(self._model_info)  # type: ignore[return-value]

    @property
    def capabilities(self) -> ModelCapabilities:
        """Return deprecated AutoGen ModelCapabilities derived from model_info."""
        return ModelCapabilities(
            vision=bool(self._model_info.get("vision", False)),
            function_calling=bool(self._model_info.get("function_calling", True)),
            json_output=bool(self._model_info.get("json_output", True)),
        )

    def actual_usage(self) -> RequestUsage:
        """Return cumulative non-cached token usage across completed turns."""
        with self._usage_lock:
            return RequestUsage(
                prompt_tokens=self._actual_prompt_tokens,
                completion_tokens=self._actual_completion_tokens,
            )

    def total_usage(self) -> RequestUsage:
        """Return cumulative total token usage across completed turns."""
        with self._usage_lock:
            return RequestUsage(
                prompt_tokens=self._total_prompt_tokens,
                completion_tokens=self._total_completion_tokens,
            )

    def count_tokens(
        self,
        messages: Sequence[LLMMessage],
        *,
        tools: Sequence[Tool | ToolSchema] = (),
    ) -> int:
        """Estimate token count for messages and tools using a deterministic heuristic."""
        serialized = json.dumps(
            {
                "messages": _convert_messages(messages),
                "tools": _convert_tools(tools) if tools else [],
            },
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        return max(1, (len(serialized) + 3) // 4)

    def remaining_tokens(
        self,
        messages: Sequence[LLMMessage],
        *,
        tools: Sequence[Tool | ToolSchema] = (),
    ) -> int:
        """Return estimated remaining tokens in the configured context window."""
        used = self.count_tokens(messages, tools=tools)
        return max(0, self._context_window - used)

    def _record_usage(self, usage: RequestUsage) -> None:
        with self._usage_lock:
            self._actual_prompt_tokens += usage.prompt_tokens
            self._actual_completion_tokens += usage.completion_tokens
            self._total_prompt_tokens += usage.prompt_tokens
            self._total_completion_tokens += usage.completion_tokens

    def _get_http_client(self) -> httpx.AsyncClient:
        if self._http_client is None:
            self._http_client = httpx.AsyncClient(timeout=self._timeout)
            self._owns_http_client = True
        return self._http_client

    def _build_headers(self) -> dict[str, str]:
        if not self._api_key:
            raise IdemcoreAPIError(
                "Missing Idemcore API key. Pass api_key=... or set IDEMCORE_API_KEY."
            )
        headers: dict[str, str] = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        headers.update(self._default_headers)
        return headers

    def _build_payload(
        self,
        messages: Sequence[LLMMessage],
        *,
        tools: Sequence[Tool | ToolSchema],
        tool_choice: Tool | Literal["auto", "required", "none"],
        json_output: bool | type[BaseModel] | None,
        extra_create_args: Mapping[str, Any],
        stream: bool,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": _convert_messages(messages),
            "temperature": self._temperature,
            "stream": stream,
        }
        if self._max_tokens is not None:
            payload["max_tokens"] = self._max_tokens
        if stream:
            payload["stream_options"] = {"include_usage": True}

        if tools:
            payload["tools"] = _convert_tools(tools)
            payload["tool_choice"] = _convert_tool_choice(tool_choice)

        if json_output is True:
            payload["response_format"] = {"type": "json_object"}
        elif isinstance(json_output, type) and issubclass(json_output, BaseModel):
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": json_output.__name__,
                    "schema": json_output.model_json_schema(),
                    "strict": True,
                },
            }

        for key, value in extra_create_args.items():
            if key == "temperature":
                _validate_temperature(value)
                continue
            if key == "stream":
                continue
            payload[key] = value

        return payload

    async def create(
        self,
        messages: Sequence[LLMMessage],
        *,
        tools: Sequence[Tool | ToolSchema] = (),
        tool_choice: Tool | Literal["auto", "required", "none"] = "auto",
        json_output: bool | type[BaseModel] | None = None,
        extra_create_args: Mapping[str, Any] = _EMPTY_MAPPING,
        cancellation_token: CancellationToken | None = None,
    ) -> CreateResult:
        """Create a single chat completion response and record its Idemcore receipt."""
        if cancellation_token is not None and cancellation_token.is_cancelled():
            raise asyncio.CancelledError("Request cancelled before dispatch.")

        payload = self._build_payload(
            messages,
            tools=tools,
            tool_choice=tool_choice,
            json_output=json_output,
            extra_create_args=extra_create_args,
            stream=False,
        )
        headers = self._build_headers()
        url = f"{self._base_url}/chat/completions"
        client = self._get_http_client()

        async def _send() -> httpx.Response:
            return await client.post(url, headers=headers, json=payload)

        task = asyncio.create_task(_send())
        if cancellation_token is not None:
            cancellation_token.link_future(task)

        try:
            response = await task
        except httpx.HTTPError as exc:
            raise IdemcoreAPIError(f"HTTP transport error calling Idemcore: {exc}") from exc

        if response.status_code >= 400:
            msg, body = _extract_error_message(response)
            raise IdemcoreAPIError(msg, status_code=response.status_code, response_body=body)

        try:
            data = response.json()
        except ValueError as exc:
            raise IdemcoreAPIError(
                f"Invalid JSON payload from Idemcore: {exc}",
                status_code=response.status_code,
                response_body=response.text,
            ) from exc

        if not isinstance(data, Mapping):
            raise IdemcoreAPIError(
                "Expected a JSON object from Idemcore chat completions endpoint.",
                status_code=response.status_code,
                response_body=data,
            )

        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise IdemcoreAPIError(
                "Idemcore response missing choices.",
                status_code=response.status_code,
                response_body=data,
            )

        choice = choices[0]
        if not isinstance(choice, Mapping):
            raise IdemcoreAPIError(
                "Malformed choice entry in Idemcore response.",
                status_code=response.status_code,
                response_body=data,
            )

        message = choice.get("message") if isinstance(choice.get("message"), Mapping) else {}
        tool_calls = _parse_tool_calls(message.get("tool_calls"))
        raw_text = message.get("content")
        reasoning = message.get("reasoning_content")

        content: str | list[FunctionCall]
        thought: str | None = None
        if tool_calls:
            content = tool_calls
            thought_parts = [p for p in (reasoning, raw_text) if isinstance(p, str) and p]
            thought = "\n".join(thought_parts) if thought_parts else None
        else:
            content = raw_text if isinstance(raw_text, str) else ""
            thought = reasoning if isinstance(reasoning, str) and reasoning else None

        usage = _parse_usage(data.get("usage"))
        self._record_usage(usage)

        response_model = str(data.get("model") or self._model)
        response_id = str(data.get("id") or "")
        receipt_fields = extract_receipt_fields(data, response.headers)
        self._ledger.record(
            model=response_model,
            response_id=response_id,
            fields=receipt_fields,
        )

        finish_reason = _normalize_finish_reason(choice.get("finish_reason"))
        if tool_calls and finish_reason == "unknown":
            finish_reason = "function_calls"

        return CreateResult(
            finish_reason=finish_reason,
            content=content,
            usage=usage,
            cached=False,
            thought=thought,
        )

    async def create_stream(
        self,
        messages: Sequence[LLMMessage],
        *,
        tools: Sequence[Tool | ToolSchema] = (),
        tool_choice: Tool | Literal["auto", "required", "none"] = "auto",
        json_output: bool | type[BaseModel] | None = None,
        extra_create_args: Mapping[str, Any] = _EMPTY_MAPPING,
        cancellation_token: CancellationToken | None = None,
    ) -> AsyncGenerator[str | CreateResult, None]:
        """Stream text chunks from Idemcore SSE and yield a final CreateResult."""
        if cancellation_token is not None and cancellation_token.is_cancelled():
            raise asyncio.CancelledError("Stream cancelled before dispatch.")

        payload = self._build_payload(
            messages,
            tools=tools,
            tool_choice=tool_choice,
            json_output=json_output,
            extra_create_args=extra_create_args,
            stream=True,
        )
        headers = self._build_headers()
        headers["Accept"] = "text/event-stream"
        url = f"{self._base_url}/chat/completions"
        client = self._get_http_client()

        text_chunks: list[str] = []
        thought_chunks: list[str] = []
        tool_call_acc: dict[int, dict[str, str]] = {}
        finish_reason_raw: Any = None
        usage = RequestUsage(prompt_tokens=0, completion_tokens=0)
        response_id = ""
        response_model = self._model
        receipt_payload: dict[str, Any] = {}
        response_headers: Mapping[str, str] = {}

        try:
            async with client.stream("POST", url, headers=headers, json=payload) as response:
                if response.status_code >= 400:
                    await response.aread()
                    msg, body = _extract_error_message(response)
                    raise IdemcoreAPIError(
                        msg,
                        status_code=response.status_code,
                        response_body=body,
                    )

                response_headers = response.headers

                async for event in aiter_sse_json(response.aiter_lines()):
                    if cancellation_token is not None and cancellation_token.is_cancelled():
                        raise asyncio.CancelledError("Stream cancelled during reception.")

                    if isinstance(event.get("id"), str) and event["id"]:
                        response_id = event["id"]
                    if isinstance(event.get("model"), str) and event["model"]:
                        response_model = event["model"]
                    if isinstance(event.get("usage"), Mapping):
                        usage = _parse_usage(event["usage"])

                    for key in _RECEIPT_KEYS:
                        if key in event and event[key] is not None:
                            receipt_payload[key] = event[key]

                    choices = event.get("choices")
                    if not isinstance(choices, list) or not choices:
                        continue
                    choice = choices[0]
                    if not isinstance(choice, Mapping):
                        continue

                    if choice.get("finish_reason") is not None:
                        finish_reason_raw = choice["finish_reason"]

                    delta = choice.get("delta")
                    if not isinstance(delta, Mapping):
                        continue

                    reasoning_delta = delta.get("reasoning_content")
                    if isinstance(reasoning_delta, str) and reasoning_delta:
                        thought_chunks.append(reasoning_delta)

                    content_delta = delta.get("content")
                    if isinstance(content_delta, str) and content_delta:
                        text_chunks.append(content_delta)
                        yield content_delta

                    tc_deltas = delta.get("tool_calls")
                    if isinstance(tc_deltas, list):
                        for tc in tc_deltas:
                            if not isinstance(tc, Mapping):
                                continue
                            idx = int(tc.get("index", 0))
                            slot = tool_call_acc.setdefault(
                                idx, {"id": "", "name": "", "arguments": ""}
                            )
                            if isinstance(tc.get("id"), str) and tc["id"]:
                                slot["id"] = tc["id"]
                            fn = tc.get("function")
                            if isinstance(fn, Mapping):
                                if isinstance(fn.get("name"), str) and fn["name"]:
                                    slot["name"] += fn["name"]
                                if isinstance(fn.get("arguments"), str) and fn["arguments"]:
                                    slot["arguments"] += fn["arguments"]
        except httpx.HTTPError as exc:
            raise IdemcoreAPIError(f"HTTP transport error streaming from Idemcore: {exc}") from exc

        self._record_usage(usage)

        receipt_fields = extract_receipt_fields(receipt_payload, response_headers)
        self._ledger.record(
            model=response_model,
            response_id=response_id,
            fields=receipt_fields,
        )

        content: str | list[FunctionCall]
        thought: str | None = None
        if tool_call_acc:
            calls = [
                FunctionCall(
                    id=slot["id"] or f"call_{idx}",
                    name=slot["name"],
                    arguments=slot["arguments"],
                )
                for idx, slot in sorted(tool_call_acc.items())
            ]
            content = calls
            combined_thought = ["".join(thought_chunks), "".join(text_chunks)]
            non_empty = [p for p in combined_thought if p]
            thought = "\n".join(non_empty) if non_empty else None
        else:
            content = "".join(text_chunks)
            thought = "".join(thought_chunks) if thought_chunks else None

        finish_reason = _normalize_finish_reason(finish_reason_raw)
        if tool_call_acc and finish_reason == "unknown":
            finish_reason = "function_calls"

        yield CreateResult(
            finish_reason=finish_reason,
            content=content,
            usage=usage,
            cached=False,
            thought=thought,
        )

    async def close(self) -> None:
        """Close the underlying async HTTP client if owned by this instance."""
        if self._http_client is not None and self._owns_http_client:
            await self._http_client.aclose()
            self._http_client = None

    async def __aenter__(self) -> IdemcoreChatCompletionClient:
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.close()
