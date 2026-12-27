"""PydanticAI Model implementation backed by Idemcore OpenAI-compatible API."""

from __future__ import annotations

import json
import os
from collections.abc import AsyncGenerator, AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import httpx
from pydantic_ai.messages import (
    FinishReason,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ModelResponsePart,
    ModelResponseStreamEvent,
    RetryPromptPart,
    SystemPromptPart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import Model, ModelRequestParameters, StreamedResponse
from pydantic_ai.profiles import ModelProfileSpec
from pydantic_ai.settings import ModelSettings
from pydantic_ai.tools import RunContext, ToolDefinition
from pydantic_ai.usage import RequestUsage

from .receipts import ReceiptEntry, ReceiptLedger, extract_receipt

DEFAULT_BASE_URL = "https://api.idemcore.net/v1"
DEFAULT_MODEL = "qwen3-30b-a3b-fp8"
SUPPORTED_MODELS: tuple[str, ...] = (
    "qwen3-30b-a3b-fp8",
    "qwen3-coder-30b-a3b-fp8",
    "qwen3-vl-30b-a3b-fp8",
)
IDEMCORE_ENV_KEY = "IDEMCORE_API_KEY"

_FINISH_REASON_MAP: dict[str, FinishReason] = {
    "stop": "stop",
    "length": "length",
    "content_filter": "content_filter",
    "tool_calls": "tool_call",
    "function_call": "tool_call",
}


class IdemcoreError(RuntimeError):
    """Base error raised by idemcore-pydantic-ai."""


class IdemcoreConfigError(IdemcoreError):
    """Raised when configuration such as API key or base URL is invalid."""


class IdemcoreAPIError(IdemcoreError):
    """Raised when the Idemcore HTTP endpoint returns a non-2xx status."""

    def __init__(self, status_code: int, message: str, body: str = "") -> None:
        super().__init__(f"Idemcore API error ({status_code}): {message}")
        self.status_code = status_code
        self.body = body


def _map_finish_reason(raw: str | None) -> FinishReason | None:
    if not raw:
        return None
    return _FINISH_REASON_MAP.get(raw)


def _extract_usage(raw_usage: Mapping[str, Any] | None) -> RequestUsage:
    if not isinstance(raw_usage, Mapping):
        return RequestUsage()
    prompt_tokens = raw_usage.get("prompt_tokens") or raw_usage.get("input_tokens") or 0
    completion_tokens = raw_usage.get("completion_tokens") or raw_usage.get("output_tokens") or 0
    return RequestUsage(
        input_tokens=int(prompt_tokens),
        output_tokens=int(completion_tokens),
    )


def _serialize_user_content(content: str | Sequence[Any]) -> str:
    if isinstance(content, str):
        return content
    chunks: list[str] = []
    for item in content:
        if isinstance(item, str):
            chunks.append(item)
        elif hasattr(item, "url"):
            chunks.append(str(item.url))
        else:
            chunks.append(str(item))
    return "\n".join(chunks)


def _convert_messages(messages: list[ModelMessage]) -> list[dict[str, Any]]:
    """Convert PydanticAI ModelMessage list into OpenAI chat message dicts."""
    out: list[dict[str, Any]] = []
    instructions_added = False

    for msg in messages:
        if isinstance(msg, ModelRequest):
            if msg.instructions and not instructions_added:
                out.append({"role": "system", "content": msg.instructions})
                instructions_added = True
            for part in msg.parts:
                if isinstance(part, SystemPromptPart):
                    out.append({"role": "system", "content": part.content})
                elif isinstance(part, UserPromptPart):
                    out.append({"role": "user", "content": _serialize_user_content(part.content)})
                elif isinstance(part, ToolReturnPart):
                    out.append(
                        {
                            "role": "tool",
                            "tool_call_id": part.tool_call_id,
                            "content": part.model_response_str(),
                        }
                    )
                elif isinstance(part, RetryPromptPart):
                    if part.tool_name is not None:
                        out.append(
                            {
                                "role": "tool",
                                "tool_call_id": part.tool_call_id,
                                "content": part.model_response(),
                            }
                        )
                    else:
                        out.append({"role": "user", "content": part.model_response()})
        elif isinstance(msg, ModelResponse):
            text_parts: list[str] = []
            tool_calls: list[dict[str, Any]] = []
            for part in msg.parts:
                if isinstance(part, TextPart):
                    text_parts.append(part.content)
                elif isinstance(part, ToolCallPart):
                    tool_calls.append(
                        {
                            "id": part.tool_call_id,
                            "type": "function",
                            "function": {
                                "name": part.tool_name,
                                "arguments": part.args_as_json_str(),
                            },
                        }
                    )
            assistant_msg: dict[str, Any] = {
                "role": "assistant",
                "content": "".join(text_parts) if text_parts else None,
            }
            if tool_calls:
                assistant_msg["tool_calls"] = tool_calls
            out.append(assistant_msg)

    return out


def _tool_def_to_openai(tool: ToolDefinition) -> dict[str, Any]:
    func: dict[str, Any] = {
        "name": tool.name,
        "description": tool.description or "",
        "parameters": tool.parameters_json_schema,
    }
    if tool.strict is not None:
        func["strict"] = bool(tool.strict)
    return {"type": "function", "function": func}


def _parse_response_parts(message: Mapping[str, Any]) -> list[ModelResponsePart]:
    parts: list[ModelResponsePart] = []
    content = message.get("content")
    if isinstance(content, str) and content:
        parts.append(TextPart(content=content))

    tool_calls = message.get("tool_calls")
    if isinstance(tool_calls, list):
        for idx, tc in enumerate(tool_calls):
            if not isinstance(tc, Mapping):
                continue
            func = tc.get("function")
            if not isinstance(func, Mapping):
                continue
            name = str(func.get("name", ""))
            raw_args = func.get("arguments", "{}")
            args: str | dict[str, Any]
            if isinstance(raw_args, (str, dict)):
                args = raw_args
            else:
                args = json.dumps(raw_args)
            call_id = str(tc.get("id") or f"call_{idx}")
            parts.append(ToolCallPart(tool_name=name, args=args, tool_call_id=call_id))

    if not parts and content == "":
        parts.append(TextPart(content=""))
    return parts


@dataclass
class IdemcoreStreamedResponse(StreamedResponse):
    """Streaming response adapter for Idemcore SSE chat completions."""

    _model_name: str
    _provider_url: str
    _response: httpx.Response
    _ledger: ReceiptLedger
    _timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def provider_name(self) -> str:
        return "idemcore"

    @property
    def provider_url(self) -> str:
        return self._provider_url

    @property
    def timestamp(self) -> datetime:
        return self._timestamp

    async def _get_event_iterator(self) -> AsyncIterator[ModelResponseStreamEvent]:
        receipt_recorded = False
        headers = dict(self._response.headers)

        async for raw_line in self._response.aiter_lines():
            line = raw_line.strip()
            if not line or line.startswith(":"):
                continue
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                chunk = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            if not isinstance(chunk, dict):
                continue

            if chunk.get("id") and self.provider_response_id is None:
                self.provider_response_id = str(chunk["id"])

            if isinstance(chunk.get("usage"), Mapping):
                self._usage = _extract_usage(chunk["usage"])

            receipt, receipt_sha256 = extract_receipt(chunk, None)
            if receipt is not None and not receipt_recorded:
                entry = self._ledger.record(
                    receipt,
                    receipt_sha256=receipt_sha256,
                    response_id=self.provider_response_id,
                    model=str(chunk.get("model") or self._model_name),
                )
                self.provider_details = {
                    "idemcore_receipt": entry.receipt,
                    "receipt_sha256": entry.receipt_sha256,
                }
                receipt_recorded = True

            choices = chunk.get("choices")
            if not isinstance(choices, list) or not choices:
                continue
            choice = choices[0]
            if not isinstance(choice, Mapping):
                continue

            finish = _map_finish_reason(choice.get("finish_reason"))
            if finish is not None:
                self.finish_reason = finish

            delta = choice.get("delta")
            if not isinstance(delta, Mapping):
                continue

            text_delta = delta.get("content")
            if isinstance(text_delta, str) and text_delta:
                for event in self._parts_manager.handle_text_delta(
                    vendor_part_id="content",
                    content=text_delta,
                ):
                    yield event

            tool_deltas = delta.get("tool_calls")
            if isinstance(tool_deltas, list):
                for tc in tool_deltas:
                    if not isinstance(tc, Mapping):
                        continue
                    tc_index = tc.get("index", 0)
                    tc_id = tc.get("id")
                    func = tc.get("function") or {}
                    tc_name = func.get("name") if isinstance(func, Mapping) else None
                    tc_args = func.get("arguments") if isinstance(func, Mapping) else None
                    for event in self._parts_manager.handle_tool_call_delta_events(
                        vendor_part_id=f"tool_{tc_index}",
                        tool_name=tc_name,
                        args=tc_args,
                        tool_call_id=tc_id,
                    ):
                        yield event

        if not receipt_recorded:
            hdr_receipt, hdr_sha = extract_receipt(None, headers)
            if hdr_receipt is not None:
                entry = self._ledger.record(
                    hdr_receipt,
                    receipt_sha256=hdr_sha,
                    response_id=self.provider_response_id,
                    model=self._model_name,
                )
                self.provider_details = {
                    "idemcore_receipt": entry.receipt,
                    "receipt_sha256": entry.receipt_sha256,
                }


class IdemcoreModel(Model):
    """PydanticAI Model calling Idemcore's OpenAI-compatible API.

    Enforces temperature=0.0 for deterministic greedy decoding and captures
    signed Idemcore receipts in a thread-safe ReceiptLedger.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        *,
        api_key: str | None = None,
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = 60.0,
        http_client: httpx.AsyncClient | None = None,
        extra_headers: Mapping[str, str] | None = None,
        ledger: ReceiptLedger | None = None,
        settings: ModelSettings | None = None,
        profile: ModelProfileSpec | None = None,
    ) -> None:
        super().__init__(settings=settings, profile=profile)
        resolved_key = api_key if api_key is not None else os.environ.get(IDEMCORE_ENV_KEY)
        if not resolved_key or not resolved_key.strip():
            raise IdemcoreConfigError(
                f"Missing Idemcore API key. Pass api_key=... or set {IDEMCORE_ENV_KEY}."
            )
        if not model_name or not model_name.strip():
            raise IdemcoreConfigError("model_name must be a non-empty string.")
        cleaned_url = base_url.strip().rstrip("/")
        if not cleaned_url:
            raise IdemcoreConfigError("base_url must be a non-empty URL.")

        self._model_name = model_name.strip()
        self._api_key = resolved_key.strip()
        self._base_url = cleaned_url
        self._timeout = timeout
        self._extra_headers = dict(extra_headers) if extra_headers else {}
        self._ledger = ledger if ledger is not None else ReceiptLedger()
        self._client = http_client
        self._owns_client = http_client is None

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def system(self) -> str:
        return "idemcore"

    @property
    def base_url(self) -> str:
        return self._base_url

    @property
    def ledger(self) -> ReceiptLedger:
        """Thread-safe ReceiptLedger capturing receipts for this model."""
        return self._ledger

    @property
    def last_receipt(self) -> dict[str, Any] | None:
        """Most recently captured Idemcore receipt, if any."""
        return self._ledger.last_receipt

    @property
    def last_receipt_entry(self) -> ReceiptEntry | None:
        """Most recently captured ReceiptEntry, if any."""
        return self._ledger.last_receipt_entry

    @property
    def receipts(self) -> list[dict[str, Any]]:
        """All captured receipts in chronological order."""
        return self._ledger.receipts

    @property
    def receipt_entries(self) -> list[ReceiptEntry]:
        """All captured ReceiptEntry objects in chronological order."""
        return self._ledger.receipt_entries

    def clear_receipts(self) -> None:
        """Clear all recorded receipts from the model's ledger."""
        self._ledger.clear()

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self._timeout)
            self._owns_client = True
        return self._client

    async def aclose(self) -> None:
        """Close the underlying httpx.AsyncClient when owned by this model."""
        if self._client is not None and self._owns_client:
            await self._client.aclose()
            self._client = None

    async def __aenter__(self) -> IdemcoreModel:
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.aclose()

    def _build_headers(self) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        headers.update(self._extra_headers)
        return headers

    def _build_payload(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
        *,
        stream: bool,
    ) -> dict[str, Any]:
        if model_settings is not None:
            temp = model_settings.get("temperature")
            if temp is not None and float(temp) != 0.0:
                raise ValueError(
                    f"Idemcore requires temperature=0.0 for deterministic decoding, got {temp!r}."
                )

        payload: dict[str, Any] = {
            "model": self._model_name,
            "messages": _convert_messages(messages),
            "temperature": 0.0,
            "stream": stream,
        }

        if stream:
            payload["stream_options"] = {"include_usage": True}

        if model_settings is not None:
            if model_settings.get("max_tokens") is not None:
                payload["max_tokens"] = model_settings["max_tokens"]
            if model_settings.get("top_p") is not None:
                payload["top_p"] = model_settings["top_p"]
            if model_settings.get("stop_sequences") is not None:
                payload["stop"] = list(model_settings["stop_sequences"])
            if model_settings.get("seed") is not None:
                payload["seed"] = model_settings["seed"]
            if model_settings.get("presence_penalty") is not None:
                payload["presence_penalty"] = model_settings["presence_penalty"]
            if model_settings.get("frequency_penalty") is not None:
                payload["frequency_penalty"] = model_settings["frequency_penalty"]

        all_tools: list[ToolDefinition] = [
            *model_request_parameters.function_tools,
            *model_request_parameters.output_tools,
        ]
        if all_tools:
            payload["tools"] = [_tool_def_to_openai(t) for t in all_tools]
            if (
                not model_request_parameters.allow_text_output
                and model_request_parameters.output_tools
            ):
                payload["tool_choice"] = "required"

        if (
            model_request_parameters.output_mode == "native"
            and model_request_parameters.output_object is not None
        ):
            obj = model_request_parameters.output_object
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": obj.name or "output",
                    "schema": obj.json_schema,
                    "strict": bool(obj.strict),
                },
            }

        return payload

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        model_settings, model_request_parameters = self.prepare_request(
            model_settings, model_request_parameters
        )
        payload = self._build_payload(
            messages, model_settings, model_request_parameters, stream=False
        )
        url = f"{self._base_url}/chat/completions"
        client = self._get_client()

        response = await client.post(url, json=payload, headers=self._build_headers())
        if response.status_code >= 400:
            raise IdemcoreAPIError(
                response.status_code,
                response.reason_phrase or "request failed",
                body=response.text,
            )

        data = response.json()
        choices = data.get("choices") or []
        if not choices or not isinstance(choices[0], Mapping):
            raise IdemcoreAPIError(
                response.status_code,
                "Response missing choices[0]",
                body=response.text,
            )

        choice = choices[0]
        message = choice.get("message") or {}
        parts = _parse_response_parts(message)
        usage = _extract_usage(data.get("usage"))
        finish_reason = _map_finish_reason(choice.get("finish_reason"))
        response_id = str(data["id"]) if data.get("id") is not None else None
        resp_model = str(data.get("model") or self._model_name)

        receipt, receipt_sha256 = extract_receipt(data, response.headers)
        provider_details: dict[str, Any] | None = None
        if receipt is not None:
            entry = self._ledger.record(
                receipt,
                receipt_sha256=receipt_sha256,
                response_id=response_id,
                model=resp_model,
            )
            provider_details = {
                "idemcore_receipt": entry.receipt,
                "receipt_sha256": entry.receipt_sha256,
            }

        return ModelResponse(
            parts=parts,
            usage=usage,
            model_name=resp_model,
            timestamp=datetime.now(timezone.utc),
            provider_name=self.system,
            provider_url=self._base_url,
            provider_response_id=response_id,
            provider_details=provider_details,
            finish_reason=finish_reason,
        )

    @asynccontextmanager
    async def request_stream(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
        run_context: RunContext[Any] | None = None,
    ) -> AsyncGenerator[StreamedResponse, None]:
        del run_context
        model_settings, model_request_parameters = self.prepare_request(
            model_settings, model_request_parameters
        )
        payload = self._build_payload(
            messages, model_settings, model_request_parameters, stream=True
        )
        url = f"{self._base_url}/chat/completions"
        headers = self._build_headers()
        headers["Accept"] = "text/event-stream"
        client = self._get_client()

        async with client.stream("POST", url, json=payload, headers=headers) as response:
            if response.status_code >= 400:
                body_bytes = await response.aread()
                raise IdemcoreAPIError(
                    response.status_code,
                    response.reason_phrase or "streaming request failed",
                    body=body_bytes.decode("utf-8", errors="replace"),
                )
            yield IdemcoreStreamedResponse(
                model_request_parameters=model_request_parameters,
                _model_name=self._model_name,
                _provider_url=self._base_url,
                _response=response,
                _ledger=self._ledger,
            )
