"""Agno Model provider backed by the Idemcore OpenAI-compatible API."""

from __future__ import annotations

import json
import os
from collections.abc import AsyncIterator, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import httpx
from agno.exceptions import ModelProviderError
from agno.metrics import MessageMetrics
from agno.models.base import Model
from agno.models.message import Message
from agno.models.response import ModelResponse
from pydantic import BaseModel

from .receipts import ReceiptEntry, ReceiptLedger, extract_receipt

DEFAULT_BASE_URL = "https://api.idemcore.net/v1"
DEFAULT_MODEL = "qwen3-30b-a3b-fp8"
SUPPORTED_MODELS: tuple[str, ...] = (
    "qwen3-30b-a3b-fp8",
    "qwen3-coder-30b-a3b-fp8",
    "qwen3-vl-30b-a3b-fp8",
)
IDEMCORE_ENV_KEY = "IDEMCORE_API_KEY"
IDEMCORE_ENV_BASE_URL = "IDEMCORE_BASE_URL"
DETERMINISTIC_TEMPERATURE = 0.0
DEFAULT_TIMEOUT = 120.0
PACKAGE_VERSION = "0.1.0"
RECEIPT_PROVIDER_KEY = "idemcore_receipt"

_RESERVED_BODY_KEYS = frozenset(
    {"model", "messages", "stream", "stream_options", "tools", "tool_choice", "temperature"}
)


class IdemcoreError(RuntimeError):
    """Base error raised by idemcore-agno."""


class IdemcoreConfigError(IdemcoreError):
    """Raised when configuration such as the API key or base URL is invalid."""


# ---------------------------------------------------------------------- message conversion
def _content_to_openai(message: Message, compress_tool_results: bool = False) -> Any:
    content = message.get_content(use_compressed_content=compress_tool_results)
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[Any] = []
        for item in content:
            if isinstance(item, str):
                parts.append({"type": "text", "text": item})
            elif isinstance(item, Mapping):
                parts.append(dict(item))
            else:
                parts.append({"type": "text", "text": str(item)})
        if parts and all(isinstance(p, Mapping) and p.get("type") == "text" for p in parts):
            return "\n".join(str(p.get("text", "")) for p in parts)
        return parts
    return str(content)


def message_to_openai(message: Message, compress_tool_results: bool = False) -> dict[str, Any]:
    """Convert an Agno Message into an OpenAI-style chat message."""
    role = message.role or "user"
    if role == "developer":
        role = "system"
    elif role == "model":
        role = "assistant"
    content = _content_to_openai(message, compress_tool_results)
    if role == "tool":
        if not isinstance(content, str):
            content = json.dumps(content, ensure_ascii=False)
        entry: dict[str, Any] = {"role": "tool", "content": content}
        if message.tool_call_id:
            entry["tool_call_id"] = message.tool_call_id
        return entry
    entry = {"role": role, "content": content}
    if role == "assistant" and message.tool_calls:
        entry["tool_calls"] = [dict(call) for call in message.tool_calls]
        if content == "":
            entry["content"] = None
    if message.name and role != "assistant":
        entry["name"] = message.name
    return entry


def messages_to_openai(
    messages: Sequence[Message], compress_tool_results: bool = False
) -> list[dict[str, Any]]:
    """Convert a list of Agno Message objects into OpenAI-style chat messages."""
    return [message_to_openai(m, compress_tool_results) for m in messages]


def tools_to_openai(tools: Sequence[Any] | None) -> list[dict[str, Any]]:
    """Normalise Agno tool definitions (already formatted dicts or Function objects)."""
    result: list[dict[str, Any]] = []
    for tool in tools or []:
        if isinstance(tool, Mapping):
            if "type" in tool and "function" in tool:
                result.append(dict(tool))
            elif "name" in tool:
                result.append({"type": "function", "function": dict(tool)})
        elif hasattr(tool, "to_dict"):
            result.append({"type": "function", "function": tool.to_dict()})
    return result


def response_format_to_openai(response_format: Any) -> dict[str, Any] | None:
    """Map an Agno response_format (dict or pydantic model) to the OpenAI form."""
    if response_format is None:
        return None
    if isinstance(response_format, Mapping):
        return dict(response_format)
    if isinstance(response_format, type) and issubclass(response_format, BaseModel):
        return {
            "type": "json_schema",
            "json_schema": {
                "name": response_format.__name__,
                "schema": response_format.model_json_schema(),
                "strict": True,
            },
        }
    return None


def _int(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def usage_to_metrics(usage: Any) -> MessageMetrics | None:
    """Map an OpenAI-style usage object to Agno MessageMetrics."""
    if not isinstance(usage, Mapping):
        return None
    metrics = MessageMetrics()
    metrics.input_tokens = _int(usage.get("prompt_tokens", usage.get("input_tokens", 0)))
    metrics.output_tokens = _int(usage.get("completion_tokens", usage.get("output_tokens", 0)))
    total = usage.get("total_tokens")
    metrics.total_tokens = (
        _int(total) if total is not None else metrics.input_tokens + metrics.output_tokens
    )
    details = usage.get("prompt_tokens_details")
    if isinstance(details, Mapping):
        metrics.cache_read_tokens = _int(details.get("cached_tokens", 0))
        metrics.audio_input_tokens = _int(details.get("audio_tokens", 0))
    completion = usage.get("completion_tokens_details")
    if isinstance(completion, Mapping):
        metrics.reasoning_tokens = _int(completion.get("reasoning_tokens", 0))
        metrics.audio_output_tokens = _int(completion.get("audio_tokens", 0))
    metrics.audio_total_tokens = metrics.audio_input_tokens + metrics.audio_output_tokens
    return metrics


def _normalise_tool_call(raw: Mapping[str, Any], index: int) -> dict[str, Any]:
    function = raw.get("function") if isinstance(raw.get("function"), Mapping) else {}
    arguments = function.get("arguments", "")
    if isinstance(arguments, (Mapping, list)):
        arguments = json.dumps(arguments, ensure_ascii=False)
    elif arguments is None:
        arguments = ""
    return {
        "id": str(raw.get("id") or f"call_{index}"),
        "type": str(raw.get("type") or "function"),
        "function": {"name": str(function.get("name") or ""), "arguments": str(arguments)},
    }


def merge_stream_tool_calls(deltas: Sequence[Any]) -> list[dict[str, Any]]:
    """Merge streamed OpenAI tool-call deltas (keyed by index) into complete tool calls."""
    merged: list[dict[str, Any]] = []
    for delta in deltas:
        if not isinstance(delta, Mapping):
            continue
        index = delta.get("index")
        if not isinstance(index, int) or isinstance(index, bool) or index < 0:
            index = len(merged) if delta.get("id") or not merged else len(merged) - 1
        while len(merged) <= index:
            merged.append({"id": None, "type": None, "function": {"name": "", "arguments": ""}})
        entry = merged[index]
        if delta.get("id"):
            entry["id"] = delta["id"]
        if delta.get("type"):
            entry["type"] = delta["type"]
        function = delta.get("function")
        if isinstance(function, Mapping):
            if function.get("name"):
                entry["function"]["name"] = str(function["name"])
            args = function.get("arguments")
            if args:
                if not isinstance(args, str):
                    args = json.dumps(args, ensure_ascii=False)
                entry["function"]["arguments"] += args
    return [_normalise_tool_call(entry, i) for i, entry in enumerate(merged)]


def _text_content(content: Any) -> str | None:
    if content is None:
        return None
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            str(part.get("text", ""))
            for part in content
            if isinstance(part, Mapping) and part.get("type") == "text"
        )
    return str(content)


def _sse_payload(line: str) -> tuple[bool, dict[str, Any] | None]:
    """Return (done, object) for one SSE line."""
    line = line.strip()
    if not line or line.startswith(":") or not line.startswith("data:"):
        return False, None
    data = line[5:].strip()
    if data == "[DONE]":
        return True, None
    try:
        obj = json.loads(data)
    except ValueError:
        return False, None
    return False, obj if isinstance(obj, dict) else None


def parse_sse_lines(lines: Iterator[str]) -> Iterator[dict[str, Any]]:
    """Yield JSON objects from Server-Sent Events data lines."""
    for line in lines:
        done, obj = _sse_payload(line)
        if done:
            return
        if obj is not None:
            yield obj


async def aparse_sse_lines(lines: AsyncIterator[str]) -> AsyncIterator[dict[str, Any]]:
    """Async variant of parse_sse_lines."""
    async for line in lines:
        done, obj = _sse_payload(line)
        if done:
            return
        if obj is not None:
            yield obj


def _error_message(response: httpx.Response) -> str:
    message = response.reason_phrase or "request failed"
    try:
        body = response.json()
        if isinstance(body, dict) and body.get("error") is not None:
            err = body["error"]
            message = err.get("message", message) if isinstance(err, dict) else str(err)
    except ValueError:
        if response.text:
            message = response.text[:500]
    return str(message)


@dataclass
class _StreamState:
    response_id: str | None = None
    model: str | None = None
    receipt: dict[str, Any] | None = None
    digest: str | None = None
    headers: Mapping[str, str] | None = None


# ---------------------------------------------------------------------- model
@dataclass
class IdemcoreModel(Model):
    """Agno Model for Idemcore hosted models with signed verifiable receipts.

    Every request is sent with temperature=0.0 (greedy decoding), whatever
    value is configured on the model or passed in request_params.
    """

    id: str = DEFAULT_MODEL
    name: str | None = "Idemcore"
    provider: str | None = "Idemcore"

    api_key: str | None = field(default=None, repr=False)
    base_url: str | None = None
    timeout: float = DEFAULT_TIMEOUT

    max_tokens: int | None = None
    top_p: float | None = None
    seed: int | None = None
    stop: str | list[str] | None = None
    frequency_penalty: float | None = None
    presence_penalty: float | None = None
    # Accepted for Agno compatibility; always sent as 0.0.
    temperature: float | None = None
    extra_headers: dict[str, str] | None = None
    extra_body: dict[str, Any] | None = None
    request_params: dict[str, Any] | None = None

    http_client: httpx.Client | None = field(default=None, repr=False)
    async_http_client: httpx.AsyncClient | None = field(default=None, repr=False)

    _ledger: ReceiptLedger = field(default_factory=ReceiptLedger, repr=False)

    def __post_init__(self) -> None:
        super().__post_init__()
        if not self.id:
            self.id = DEFAULT_MODEL

    # ------------------------------------------------------------------ config
    def _resolve_api_key(self) -> str:
        key = self.api_key or os.environ.get(IDEMCORE_ENV_KEY)
        if not key:
            raise IdemcoreConfigError(
                "An Idemcore API key is required. Pass api_key=... or set IDEMCORE_API_KEY."
            )
        return key

    def _resolve_base_url(self) -> str:
        base = self.base_url or os.environ.get(IDEMCORE_ENV_BASE_URL) or DEFAULT_BASE_URL
        if not isinstance(base, str) or not base.strip():
            raise IdemcoreConfigError("base_url must be a non-empty URL.")
        return base.strip().rstrip("/")

    @property
    def endpoint(self) -> str:
        base = self._resolve_base_url()
        if base.endswith("/chat/completions"):
            return base
        return f"{base}/chat/completions"

    def get_provider(self) -> str:
        return "Idemcore"

    def _headers(self, stream: bool = False) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self._resolve_api_key()}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream" if stream else "application/json",
            "User-Agent": f"idemcore-agno/{PACKAGE_VERSION}",
        }
        if self.extra_headers:
            headers.update({str(k): str(v) for k, v in self.extra_headers.items()})
        return headers

    def get_client(self) -> httpx.Client:
        if self.http_client is None:
            self.http_client = httpx.Client(timeout=self.timeout)
        return self.http_client

    def get_async_client(self) -> httpx.AsyncClient:
        if self.async_http_client is None:
            self.async_http_client = httpx.AsyncClient(timeout=self.timeout)
        return self.async_http_client

    def close(self) -> None:
        """Close the sync HTTP client held by this model."""
        if self.http_client is not None:
            self.http_client.close()
            self.http_client = None

    async def aclose(self) -> None:
        """Close the async HTTP client held by this model."""
        if self.async_http_client is not None:
            await self.async_http_client.aclose()
            self.async_http_client = None

    # ------------------------------------------------------------------ receipts
    @property
    def ledger(self) -> ReceiptLedger:
        """Return the thread-safe receipt ledger used by this model."""
        return self._ledger

    @property
    def last_receipt(self) -> dict[str, Any] | None:
        return self._ledger.last_receipt

    @property
    def last_receipt_entry(self) -> ReceiptEntry | None:
        return self._ledger.last_receipt_entry

    @property
    def receipts(self) -> list[dict[str, Any]]:
        return self._ledger.receipts

    @property
    def receipt_entries(self) -> list[ReceiptEntry]:
        return self._ledger.receipt_entries

    def clear_receipts(self) -> None:
        """Remove all receipts recorded by this model."""
        self._ledger.clear_receipts()

    def _record(
        self, data: Mapping[str, Any], headers: Mapping[str, str] | None
    ) -> tuple[dict[str, Any] | None, str | None]:
        receipt, digest = extract_receipt(data, headers)
        if receipt is None:
            return None, None
        entry = self._ledger.record(
            receipt,
            receipt_sha256=digest,
            response_id=str(data["id"]) if data.get("id") is not None else None,
            model=str(data.get("model") or self.id),
        )
        return receipt, entry.receipt_sha256

    # ------------------------------------------------------------------ request
    def build_request(
        self,
        messages: Sequence[Message],
        *,
        response_format: Any = None,
        tools: Sequence[Any] | None = None,
        tool_choice: Any = None,
        stream: bool = False,
        compress_tool_results: bool = False,
    ) -> dict[str, Any]:
        """Build the JSON body for /chat/completions with temperature=0.0."""
        payload: dict[str, Any] = {
            "model": self.id or DEFAULT_MODEL,
            "messages": messages_to_openai(messages, compress_tool_results),
            "stream": bool(stream),
        }
        if stream:
            payload["stream_options"] = {"include_usage": True}
        for key in ("max_tokens", "top_p", "seed", "stop", "frequency_penalty", "presence_penalty"):
            value = getattr(self, key)
            if value is not None:
                payload[key] = value
        fmt = response_format_to_openai(response_format)
        if fmt is not None:
            payload["response_format"] = fmt
        openai_tools = tools_to_openai(tools)
        if openai_tools:
            payload["tools"] = openai_tools
            if tool_choice is not None:
                payload["tool_choice"] = tool_choice
        for source in (self.extra_body, self.request_params):
            if isinstance(source, Mapping):
                for key, value in source.items():
                    if key not in _RESERVED_BODY_KEYS and value is not None:
                        payload[key] = value
        # Greedy decoding is enforced regardless of model settings or request params.
        payload["temperature"] = DETERMINISTIC_TEMPERATURE
        return payload

    def _raise_for_status(self, status_code: int, message: str) -> None:
        raise ModelProviderError(
            message=f"Idemcore API error ({status_code}): {message}",
            status_code=status_code,
            model_name=self.name,
            model_id=self.id,
        )

    def _decode_body(self, response: httpx.Response) -> dict[str, Any]:
        if response.status_code >= 400:
            self._raise_for_status(response.status_code, _error_message(response))
        try:
            data = response.json()
        except ValueError:
            self._raise_for_status(response.status_code, "response was not valid JSON")
        if not isinstance(data, dict):
            self._raise_for_status(response.status_code, "response JSON was not an object")
        if isinstance(data.get("error"), (dict, str)):
            err = data["error"]
            message = err.get("message", "request failed") if isinstance(err, dict) else err
            self._raise_for_status(response.status_code, str(message))
        return data

    def _transport_error(self, exc: Exception) -> ModelProviderError:
        return ModelProviderError(
            message=f"Idemcore API request failed: {exc}",
            model_name=self.name,
            model_id=self.id,
        )

    # ------------------------------------------------------------------ invoke
    def invoke(
        self,
        messages: list[Message],
        assistant_message: Message,
        response_format: Any = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        run_response: Any = None,
        compress_tool_results: bool = False,
    ) -> ModelResponse:
        """Send a chat completion request and parse the response."""
        payload = self.build_request(
            messages,
            response_format=response_format,
            tools=tools,
            tool_choice=tool_choice,
            compress_tool_results=compress_tool_results,
        )
        try:
            response = self.get_client().post(
                self.endpoint, json=payload, headers=self._headers(), timeout=self.timeout
            )
        except httpx.HTTPError as exc:
            raise self._transport_error(exc) from exc
        data = self._decode_body(response)
        return self._parse_provider_response(data, headers=response.headers)

    async def ainvoke(
        self,
        messages: list[Message],
        assistant_message: Message,
        response_format: Any = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        run_response: Any = None,
        compress_tool_results: bool = False,
    ) -> ModelResponse:
        """Send an async chat completion request and parse the response."""
        payload = self.build_request(
            messages,
            response_format=response_format,
            tools=tools,
            tool_choice=tool_choice,
            compress_tool_results=compress_tool_results,
        )
        try:
            response = await self.get_async_client().post(
                self.endpoint, json=payload, headers=self._headers(), timeout=self.timeout
            )
        except httpx.HTTPError as exc:
            raise self._transport_error(exc) from exc
        data = self._decode_body(response)
        return self._parse_provider_response(data, headers=response.headers)

    def invoke_stream(
        self,
        messages: list[Message],
        assistant_message: Message,
        response_format: Any = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        run_response: Any = None,
        compress_tool_results: bool = False,
    ) -> Iterator[ModelResponse]:
        """Stream a chat completion and yield parsed response deltas."""
        payload = self.build_request(
            messages,
            response_format=response_format,
            tools=tools,
            tool_choice=tool_choice,
            stream=True,
            compress_tool_results=compress_tool_results,
        )
        state = _StreamState()
        try:
            with self.get_client().stream(
                "POST",
                self.endpoint,
                json=payload,
                headers=self._headers(stream=True),
                timeout=self.timeout,
            ) as response:
                if response.status_code >= 400:
                    response.read()
                    self._raise_for_status(response.status_code, _error_message(response))
                state.headers = response.headers
                for chunk in parse_sse_lines(response.iter_lines()):
                    delta = self._handle_stream_chunk(chunk, state)
                    if delta is not None:
                        yield delta
        except httpx.HTTPError as exc:
            raise self._transport_error(exc) from exc
        final = self._finish_stream(state)
        if final is not None:
            yield final

    async def ainvoke_stream(
        self,
        messages: list[Message],
        assistant_message: Message,
        response_format: Any = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        run_response: Any = None,
        compress_tool_results: bool = False,
    ) -> AsyncIterator[ModelResponse]:
        """Stream an async chat completion and yield parsed response deltas."""
        payload = self.build_request(
            messages,
            response_format=response_format,
            tools=tools,
            tool_choice=tool_choice,
            stream=True,
            compress_tool_results=compress_tool_results,
        )
        state = _StreamState()
        try:
            async with self.get_async_client().stream(
                "POST",
                self.endpoint,
                json=payload,
                headers=self._headers(stream=True),
                timeout=self.timeout,
            ) as response:
                if response.status_code >= 400:
                    await response.aread()
                    self._raise_for_status(response.status_code, _error_message(response))
                state.headers = response.headers
                async for chunk in aparse_sse_lines(response.aiter_lines()):
                    delta = self._handle_stream_chunk(chunk, state)
                    if delta is not None:
                        yield delta
        except httpx.HTTPError as exc:
            raise self._transport_error(exc) from exc
        final = self._finish_stream(state)
        if final is not None:
            yield final

    # ------------------------------------------------------------------ parsing
    def _parse_provider_response(
        self, response: Any, headers: Mapping[str, str] | None = None, **kwargs: Any
    ) -> ModelResponse:
        """Parse a non-streaming chat completion body into a ModelResponse."""
        if not isinstance(response, Mapping):
            self._raise_for_status(0, "response JSON was not an object")
        choices = response.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], Mapping):
            self._raise_for_status(0, "response did not contain choices")
        choice = choices[0]
        message = choice.get("message") if isinstance(choice.get("message"), Mapping) else {}

        model_response = ModelResponse()
        role = message.get("role")
        model_response.role = role if isinstance(role, str) else "assistant"
        content = _text_content(message.get("content"))
        if content is not None:
            model_response.content = content
        reasoning = message.get("reasoning_content") or message.get("reasoning")
        if isinstance(reasoning, str) and reasoning:
            model_response.reasoning_content = reasoning
        raw_calls = message.get("tool_calls")
        if isinstance(raw_calls, list) and raw_calls:
            model_response.tool_calls = [
                _normalise_tool_call(call, i)
                for i, call in enumerate(raw_calls)
                if isinstance(call, Mapping)
            ]
        metrics = usage_to_metrics(response.get("usage"))
        if metrics is not None:
            model_response.response_usage = metrics

        provider_data: dict[str, Any] = {}
        if response.get("id") is not None:
            provider_data["id"] = str(response["id"])
        if response.get("model") is not None:
            provider_data["model"] = str(response["model"])
        if choice.get("finish_reason") is not None:
            provider_data["finish_reason"] = choice.get("finish_reason")
        receipt, digest = self._record(response, headers)
        if receipt is not None:
            provider_data[RECEIPT_PROVIDER_KEY] = {
                "receipt": dict(receipt),
                "receipt_sha256": digest,
            }
        if provider_data:
            model_response.provider_data = provider_data
        return model_response

    def _parse_provider_response_delta(self, response: Any) -> ModelResponse:
        """Parse one streaming chat completion chunk into a ModelResponse delta."""
        model_response = ModelResponse()
        if not isinstance(response, Mapping):
            return model_response
        choices = response.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], Mapping):
            choice = choices[0]
            delta = choice.get("delta") if isinstance(choice.get("delta"), Mapping) else {}
            role = delta.get("role")
            if isinstance(role, str):
                model_response.role = role
            content = _text_content(delta.get("content"))
            if content is not None:
                model_response.content = content
            reasoning = delta.get("reasoning_content") or delta.get("reasoning")
            if isinstance(reasoning, str) and reasoning:
                model_response.reasoning_content = reasoning
            tool_calls = delta.get("tool_calls")
            if isinstance(tool_calls, list) and tool_calls:
                model_response.tool_calls = [dict(c) for c in tool_calls if isinstance(c, Mapping)]
            if choice.get("finish_reason") is not None:
                model_response.provider_data = {"finish_reason": choice.get("finish_reason")}
        metrics = usage_to_metrics(response.get("usage"))
        if metrics is not None:
            model_response.response_usage = metrics
        return model_response

    def parse_tool_calls(self, tool_calls_data: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Merge streamed tool-call deltas collected by Agno into complete tool calls."""
        if any(isinstance(tc, Mapping) and "index" in tc for tc in tool_calls_data):
            return merge_stream_tool_calls(tool_calls_data)
        return [
            _normalise_tool_call(tc, i)
            for i, tc in enumerate(tool_calls_data)
            if isinstance(tc, Mapping)
        ]

    def _handle_stream_chunk(
        self, chunk: Mapping[str, Any], state: _StreamState
    ) -> ModelResponse | None:
        if isinstance(chunk.get("error"), (dict, str)):
            err = chunk["error"]
            message = err.get("message", "request failed") if isinstance(err, dict) else err
            self._raise_for_status(0, str(message))
        if state.response_id is None and chunk.get("id") is not None:
            state.response_id = str(chunk["id"])
        if chunk.get("model") is not None:
            state.model = str(chunk["model"])
        receipt, digest = extract_receipt(chunk, None)
        if receipt is not None:
            state.receipt, state.digest = receipt, digest
        delta = self._parse_provider_response_delta(chunk)
        empty = (
            delta.content is None
            and delta.reasoning_content is None
            and not delta.tool_calls
            and delta.response_usage is None
            and delta.role is None
            and not delta.provider_data
        )
        return None if empty else delta

    def _finish_stream(self, state: _StreamState) -> ModelResponse | None:
        provider_data: dict[str, Any] = {}
        if state.response_id is not None:
            provider_data["id"] = state.response_id
        if state.model is not None:
            provider_data["model"] = state.model
        receipt = state.receipt
        digest = state.digest
        if receipt is None:
            receipt, digest = extract_receipt(None, state.headers)
        if receipt is not None:
            entry = self._ledger.record(
                receipt,
                receipt_sha256=digest,
                response_id=state.response_id,
                model=state.model or self.id,
            )
            provider_data[RECEIPT_PROVIDER_KEY] = {
                "receipt": dict(receipt),
                "receipt_sha256": entry.receipt_sha256,
            }
        if not provider_data:
            return None
        final = ModelResponse()
        final.provider_data = provider_data
        return final
