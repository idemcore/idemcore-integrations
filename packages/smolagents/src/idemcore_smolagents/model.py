"""smolagents Model implementation backed by the Idemcore OpenAI-compatible API."""

from __future__ import annotations

import json
import os
from collections.abc import Generator, Iterable, Mapping
from typing import Any

import httpx
from smolagents.models import (
    ChatMessage,
    ChatMessageStreamDelta,
    ChatMessageToolCall,
    ChatMessageToolCallFunction,
    ChatMessageToolCallStreamDelta,
    MessageRole,
    Model,
    TokenUsage,
    Tool,
)

from .receipts import ReceiptEntry, ReceiptLedger, extract_receipt

DEFAULT_BASE_URL = "https://api.idemcore.net/v1"
DEFAULT_MODEL = "qwen3-30b-a3b-fp8"
SUPPORTED_MODELS: tuple[str, ...] = (
    "qwen3-30b-a3b-fp8",
    "qwen3-coder-30b-a3b-fp8",
    "qwen3-vl-30b-a3b-fp8",
)
IDEMCORE_ENV_KEY = "IDEMCORE_API_KEY"
DETERMINISTIC_TEMPERATURE = 0.0
DEFAULT_TIMEOUT = 120.0


class IdemcoreError(RuntimeError):
    """Base error raised by idemcore-smolagents."""


class IdemcoreConfigError(IdemcoreError):
    """Raised when configuration such as the API key or base URL is invalid."""


class IdemcoreAPIError(IdemcoreError):
    """Raised when the Idemcore HTTP endpoint returns a non-2xx status."""

    def __init__(self, status_code: int, message: str, body: str = "") -> None:
        super().__init__(f"Idemcore API error ({status_code}): {message}")
        self.status_code = status_code
        self.body = body


def _content_to_text(content: Any) -> str | None:
    if content is None or isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "".join(parts)
    return str(content)


def _usage_from(raw: Any) -> TokenUsage | None:
    if not isinstance(raw, Mapping):
        return None
    prompt = int(raw.get("prompt_tokens") or raw.get("input_tokens") or 0)
    completion = int(raw.get("completion_tokens") or raw.get("output_tokens") or 0)
    return TokenUsage(input_tokens=prompt, output_tokens=completion)


def _tool_calls_from(raw_calls: Any) -> list[ChatMessageToolCall] | None:
    if not isinstance(raw_calls, list) or not raw_calls:
        return None
    calls: list[ChatMessageToolCall] = []
    for index, call in enumerate(raw_calls):
        if not isinstance(call, Mapping):
            continue
        function = call.get("function") if isinstance(call.get("function"), Mapping) else {}
        arguments = function.get("arguments", "")
        if not isinstance(arguments, str):
            arguments = json.dumps(arguments)
        calls.append(
            ChatMessageToolCall(
                function=ChatMessageToolCallFunction(
                    name=str(function.get("name") or ""),
                    arguments=arguments,
                ),
                id=str(call.get("id") or f"call_{index}"),
                type=str(call.get("type") or "function"),
            )
        )
    return calls or None


def _stream_tool_calls_from(raw_calls: Any) -> list[ChatMessageToolCallStreamDelta] | None:
    if not isinstance(raw_calls, list) or not raw_calls:
        return None
    deltas: list[ChatMessageToolCallStreamDelta] = []
    for position, call in enumerate(raw_calls):
        if not isinstance(call, Mapping):
            continue
        function = call.get("function") if isinstance(call.get("function"), Mapping) else None
        fn_obj = None
        if function is not None:
            arguments = function.get("arguments")
            if arguments is not None and not isinstance(arguments, str):
                arguments = json.dumps(arguments)
            fn_obj = ChatMessageToolCallFunction(
                name=str(function.get("name") or ""),
                arguments=arguments,
            )
        index = call.get("index")
        deltas.append(
            ChatMessageToolCallStreamDelta(
                index=int(index) if isinstance(index, int) else position,
                id=call.get("id"),
                type=call.get("type"),
                function=fn_obj,
            )
        )
    return deltas or None


def iter_sse_events(lines: Iterable[str]) -> Generator[dict[str, Any]]:
    """Yield parsed JSON objects from OpenAI-style server-sent event lines."""
    data_lines: list[str] = []
    for raw_line in lines:
        line = raw_line.rstrip("\r\n")
        if line == "":
            if data_lines:
                payload = "\n".join(data_lines)
                data_lines = []
                if payload.strip() == "[DONE]":
                    return
                try:
                    event = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                if isinstance(event, dict):
                    yield event
            continue
        if line.startswith(":"):
            continue
        if line.startswith("data:"):
            data_lines.append(line[5:].lstrip())
    if data_lines:
        payload = "\n".join(data_lines)
        if payload.strip() != "[DONE]":
            try:
                event = json.loads(payload)
            except json.JSONDecodeError:
                event = None
            if isinstance(event, dict):
                yield event


class IdemcoreModel(Model):
    """smolagents ``Model`` that calls Idemcore and records signed receipts.

    Works with ``ToolCallingAgent`` and ``CodeAgent``. Every request is sent with
    ``temperature=0.0`` for greedy decoding.
    """

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL,
        *,
        api_key: str | None = None,
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = DEFAULT_TIMEOUT,
        http_client: httpx.Client | None = None,
        flatten_messages_as_text: bool = False,
        custom_role_conversions: dict[str, str] | None = None,
        extra_headers: Mapping[str, str] | None = None,
        **kwargs: Any,
    ) -> None:
        key = api_key or os.environ.get(IDEMCORE_ENV_KEY)
        if not key:
            raise IdemcoreConfigError(
                "An Idemcore API key is required. Pass api_key=... or set IDEMCORE_API_KEY."
            )
        if not base_url:
            raise IdemcoreConfigError("base_url must be a non-empty URL.")
        kwargs.pop("temperature", None)
        super().__init__(
            flatten_messages_as_text=flatten_messages_as_text,
            model_id=model_id,
            **kwargs,
        )
        self._api_key = key
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout
        self._client = http_client
        self._owns_client = http_client is None
        self.custom_role_conversions = custom_role_conversions
        self._extra_headers = dict(extra_headers or {})
        self._ledger = ReceiptLedger()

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

    # ------------------------------------------------------------------ http
    def _get_client(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(timeout=self._timeout)
            self._owns_client = True
        return self._client

    def close(self) -> None:
        """Close the underlying HTTP client if this model created it."""
        if self._client is not None and self._owns_client:
            self._client.close()
            self._client = None

    def _headers(self, *, stream: bool) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream" if stream else "application/json",
            "User-Agent": "idemcore-smolagents/0.1.0",
        }
        headers.update(self._extra_headers)
        return headers

    def _build_payload(
        self,
        messages: list[ChatMessage | dict],
        stop_sequences: list[str] | None,
        response_format: dict[str, str] | None,
        tools_to_call_from: list[Tool] | None,
        kwargs: dict[str, Any],
        *,
        stream: bool,
    ) -> dict[str, Any]:
        call_kwargs = dict(kwargs)
        call_kwargs.pop("temperature", None)
        completion_kwargs = self._prepare_completion_kwargs(
            messages=messages,
            stop_sequences=stop_sequences,
            response_format=response_format,
            tools_to_call_from=tools_to_call_from,
            custom_role_conversions=self.custom_role_conversions,
            convert_images_to_image_urls=True,
            **call_kwargs,
        )
        completion_kwargs.pop("model", None)
        payload: dict[str, Any] = {"model": self.model_id, **completion_kwargs}
        payload["temperature"] = DETERMINISTIC_TEMPERATURE
        payload["stream"] = stream
        return payload

    def _record(
        self,
        payload: Mapping[str, Any] | None,
        headers: Mapping[str, str] | None,
        response_id: str | None,
        model: str | None,
    ) -> ReceiptEntry | None:
        receipt, digest = extract_receipt(payload, headers)
        if receipt is None:
            return None
        return self._ledger.record(
            receipt,
            receipt_sha256=digest,
            response_id=response_id,
            model=model or self.model_id,
        )

    # ------------------------------------------------------------------ generate
    def generate(
        self,
        messages: list[ChatMessage | dict],
        stop_sequences: list[str] | None = None,
        response_format: dict[str, str] | None = None,
        tools_to_call_from: list[Tool] | None = None,
        **kwargs: Any,
    ) -> ChatMessage:
        """Send the messages to Idemcore and return the assistant ``ChatMessage``."""
        payload = self._build_payload(
            messages,
            stop_sequences,
            response_format,
            tools_to_call_from,
            kwargs,
            stream=False,
        )
        url = f"{self._base_url}/chat/completions"
        response = self._get_client().post(
            url, json=payload, headers=self._headers(stream=False), timeout=self._timeout
        )
        if response.status_code >= 400:
            raise IdemcoreAPIError(
                response.status_code,
                response.reason_phrase or "request failed",
                body=response.text,
            )
        try:
            data = response.json()
        except ValueError as exc:
            raise IdemcoreAPIError(response.status_code, "response was not valid JSON") from exc
        if not isinstance(data, dict):
            raise IdemcoreAPIError(response.status_code, "response JSON was not an object")
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise IdemcoreAPIError(response.status_code, "response contained no choices")
        choice = choices[0] if isinstance(choices[0], dict) else {}
        message = choice.get("message") if isinstance(choice.get("message"), dict) else {}

        entry = self._record(
            data,
            response.headers,
            str(data.get("id")) if data.get("id") is not None else None,
            data.get("model") if isinstance(data.get("model"), str) else None,
        )
        raw: dict[str, Any] = {"response": data}
        if entry is not None:
            raw["idemcore_receipt"] = entry.receipt
            raw["receipt_sha256"] = entry.receipt_sha256

        return ChatMessage(
            role=MessageRole.ASSISTANT,
            content=_content_to_text(message.get("content")),
            tool_calls=_tool_calls_from(message.get("tool_calls")),
            raw=raw,
            token_usage=_usage_from(data.get("usage")),
        )

    def generate_stream(
        self,
        messages: list[ChatMessage | dict],
        stop_sequences: list[str] | None = None,
        response_format: dict[str, str] | None = None,
        tools_to_call_from: list[Tool] | None = None,
        **kwargs: Any,
    ) -> Generator[ChatMessageStreamDelta]:
        """Stream ``ChatMessageStreamDelta`` objects from Idemcore server-sent events."""
        payload = self._build_payload(
            messages,
            stop_sequences,
            response_format,
            tools_to_call_from,
            kwargs,
            stream=True,
        )
        url = f"{self._base_url}/chat/completions"
        recorded = False
        with self._get_client().stream(
            "POST",
            url,
            json=payload,
            headers=self._headers(stream=True),
            timeout=self._timeout,
        ) as response:
            if response.status_code >= 400:
                body = response.read().decode("utf-8", errors="replace")
                raise IdemcoreAPIError(
                    response.status_code,
                    response.reason_phrase or "streaming request failed",
                    body=body,
                )
            header_entry = self._record(None, response.headers, None, None)
            recorded = header_entry is not None
            for event in iter_sse_events(response.iter_lines()):
                if isinstance(event.get("error"), (dict, str)):
                    err = event["error"]
                    message = err.get("message", "stream error") if isinstance(err, dict) else err
                    raise IdemcoreAPIError(response.status_code, str(message))
                if not recorded:
                    entry = self._record(
                        event,
                        None,
                        str(event.get("id")) if event.get("id") is not None else None,
                        event.get("model") if isinstance(event.get("model"), str) else None,
                    )
                    recorded = entry is not None
                usage = _usage_from(event.get("usage"))
                if usage is not None:
                    yield ChatMessageStreamDelta(content=None, token_usage=usage)
                choices = event.get("choices")
                if not isinstance(choices, list) or not choices:
                    continue
                choice = choices[0] if isinstance(choices[0], dict) else {}
                delta = choice.get("delta")
                if not isinstance(delta, dict):
                    continue
                content = _content_to_text(delta.get("content"))
                tool_calls = _stream_tool_calls_from(delta.get("tool_calls"))
                if content is None and tool_calls is None:
                    continue
                yield ChatMessageStreamDelta(content=content, tool_calls=tool_calls)

    def __repr__(self) -> str:
        return f"IdemcoreModel(model_id={self.model_id!r}, base_url={self._base_url!r})"
