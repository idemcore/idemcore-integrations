# SPDX-License-Identifier: Apache-2.0
"""DSPy BaseLM implementation for the Idemcore OpenAI-compatible API."""

from __future__ import annotations

import json
import os
from collections.abc import AsyncIterator, Iterator, Mapping, Sequence
from typing import Any, Literal

import dspy
import dspy.lm15 as lm15
import httpx
from dspy.utils.callback import BaseCallback

from .errors import IdemcoreAPIError
from .receipt import ReceiptEntry, ReceiptLedger, extract_receipt_fields
from .sse import aiter_sse_json, iter_sse_json

DEFAULT_API_BASE_URL = "https://api.idemcore.net/v1"
DEFAULT_MODEL = "qwen3-30b-a3b-fp8"
LIVE_MODELS: tuple[str, ...] = (
    "qwen3-30b-a3b-fp8",
    "qwen3-coder-30b-a3b-fp8",
    "qwen3-vl-30b-a3b-fp8",
)
MODEL_CONTEXT_WINDOWS: dict[str, int] = {
    "qwen3-30b-a3b-fp8": 131072,
    "qwen3-coder-30b-a3b-fp8": 131072,
    "qwen3-vl-30b-a3b-fp8": 131072,
}

_FINISH_REASON_MAP: dict[str, lm15.FinishReason] = {
    "stop": "stop",
    "length": "max_tokens",
    "max_tokens": "max_tokens",
    "tool_calls": "tool_use",
    "function_call": "tool_use",
    "tool_use": "tool_use",
    "content_filter": "content_filter",
}


def _validate_temperature(temperature: float | None) -> float:
    if temperature is None:
        return 0.0
    if float(temperature) != 0.0:
        raise ValueError(
            "Idemcore requires temperature=0.0 (greedy decoding); "
            f"received temperature={temperature!r}."
        )
    return 0.0


def _parse_error_body(response: httpx.Response) -> tuple[str, Any]:
    try:
        body: Any = response.json()
    except Exception:
        body = response.text
    if isinstance(body, Mapping):
        err = body.get("error")
        if isinstance(err, Mapping) and isinstance(err.get("message"), str):
            return err["message"], body
        if isinstance(body.get("message"), str):
            return body["message"], body
    return f"Idemcore API returned HTTP {response.status_code}.", body


def _merge_receipt_fields(target: dict[str, Any], incoming: Mapping[str, Any]) -> None:
    for key, value in incoming.items():
        if value is not None:
            target[key] = value


def _parts_to_text(parts: Sequence[Any]) -> str:
    chunks: list[str] = []
    for part in parts:
        if isinstance(part, lm15.TextPart):
            chunks.append(part.text)
        elif hasattr(part, "text") and isinstance(part.text, str):
            chunks.append(part.text)
    return "".join(chunks)


def _request_to_chat_messages(request: lm15.Request) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    if request.system is not None:
        if isinstance(request.system, str):
            if request.system:
                messages.append({"role": "system", "content": request.system})
        else:
            sys_text = _parts_to_text(request.system)
            if sys_text:
                messages.append({"role": "system", "content": sys_text})

    for msg in request.messages:
        role = str(msg.role)
        if role in ("system", "developer"):
            messages.append({"role": "system", "content": _parts_to_text(msg.parts)})
            continue

        if role == "tool":
            for part in msg.parts:
                if isinstance(part, lm15.ToolResultPart):
                    entry: dict[str, Any] = {
                        "role": "tool",
                        "tool_call_id": part.id,
                        "content": _parts_to_text(part.content),
                    }
                    if part.name:
                        entry["name"] = part.name
                    messages.append(entry)
                elif isinstance(part, lm15.TextPart):
                    messages.append({"role": "tool", "content": part.text})
            continue

        if role == "assistant":
            text_chunks: list[str] = []
            tool_calls: list[dict[str, Any]] = []
            for part in msg.parts:
                if isinstance(part, lm15.TextPart):
                    text_chunks.append(part.text)
                elif isinstance(part, lm15.ToolCallPart):
                    tool_calls.append(
                        {
                            "id": part.id,
                            "type": "function",
                            "function": {
                                "name": part.name,
                                "arguments": json.dumps(part.input, separators=(",", ":")),
                            },
                        }
                    )
            assistant_msg: dict[str, Any] = {
                "role": "assistant",
                "content": "".join(text_chunks) if text_chunks else (None if tool_calls else ""),
            }
            if tool_calls:
                assistant_msg["tool_calls"] = tool_calls
            messages.append(assistant_msg)
            continue

        messages.append({"role": "user", "content": _parts_to_text(msg.parts)})

    return messages


def _tools_to_openai(tools: Sequence[Any]) -> list[dict[str, Any]]:
    converted: list[dict[str, Any]] = []
    for tool in tools:
        if isinstance(tool, lm15.FunctionTool):
            fn: dict[str, Any] = {"name": tool.name}
            if tool.description:
                fn["description"] = tool.description
            if tool.parameters is not None:
                fn["parameters"] = dict(tool.parameters)
            converted.append({"type": "function", "function": fn})
    return converted


def _tool_choice_to_openai(choice: Any) -> Any:
    if choice is None:
        return None
    if isinstance(choice, str):
        return choice
    if hasattr(choice, "mode"):
        mode = choice.mode
        if mode == "tool" and getattr(choice, "name", None):
            return {"type": "function", "function": {"name": choice.name}}
        return mode
    return choice


def _build_chat_payload(
    request: lm15.Request,
    *,
    default_model: str,
    default_max_tokens: int | None,
    extra_body: Mapping[str, Any] | None,
    stream: bool,
) -> dict[str, Any]:
    cfg = request.config
    _validate_temperature(cfg.temperature)

    payload: dict[str, Any] = {
        "model": request.model or default_model,
        "messages": _request_to_chat_messages(request),
        "temperature": 0.0,
    }

    max_tokens = cfg.max_tokens if cfg.max_tokens is not None else default_max_tokens
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens
    if cfg.top_p is not None:
        payload["top_p"] = cfg.top_p
    if cfg.stop:
        payload["stop"] = list(cfg.stop)
    if cfg.seed is not None:
        payload["seed"] = cfg.seed
    if cfg.frequency_penalty is not None:
        payload["frequency_penalty"] = cfg.frequency_penalty
    if cfg.presence_penalty is not None:
        payload["presence_penalty"] = cfg.presence_penalty
    if cfg.response_format is not None:
        payload["response_format"] = dict(cfg.response_format)

    openai_tools = _tools_to_openai(request.tools)
    if openai_tools:
        payload["tools"] = openai_tools
    tool_choice = _tool_choice_to_openai(cfg.tool_choice)
    if tool_choice is not None:
        payload["tool_choice"] = tool_choice

    if extra_body:
        for key, value in extra_body.items():
            if key == "temperature":
                _validate_temperature(value)
                continue
            payload[key] = value

    if stream:
        payload["stream"] = True

    return payload


def _usage_from_dict(raw: Any) -> lm15.Usage | None:
    if not isinstance(raw, Mapping):
        return None
    prompt_tokens = raw.get("prompt_tokens")
    completion_tokens = raw.get("completion_tokens")
    if prompt_tokens is None and completion_tokens is None:
        return None
    return lm15.Usage(
        input_tokens=int(prompt_tokens or 0),
        output_tokens=int(completion_tokens or 0),
    )


def _normalize_finish_reason(raw: Any) -> lm15.FinishReason:
    if isinstance(raw, str) and raw in _FINISH_REASON_MAP:
        return _FINISH_REASON_MAP[raw]
    return "stop"


class _IdemcoreBaseEngine:
    """Shared HTTP configuration and receipt extraction for sync and async engines."""

    def __init__(
        self,
        *,
        model: str,
        api_key: str | None,
        base_url: str,
        max_tokens: int | None,
        timeout: float,
        default_headers: Mapping[str, str] | None,
        extra_body: Mapping[str, Any] | None,
        ledger: ReceiptLedger,
    ) -> None:
        self._model = model
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._max_tokens = max_tokens
        self._timeout = timeout
        self._default_headers = dict(default_headers or {})
        self._extra_body = dict(extra_body or {})
        self._ledger = ledger

    def _resolve_api_key(self) -> str:
        key = self._api_key or os.environ.get("IDEMCORE_API_KEY")
        if not key:
            raise IdemcoreAPIError(
                "Missing Idemcore API key. Pass api_key=... or set IDEMCORE_API_KEY."
            )
        return key

    def _headers(self) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self._resolve_api_key()}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        headers.update(self._default_headers)
        return headers

    def _endpoint(self) -> str:
        return f"{self._base_url}/chat/completions"

    def _parse_json_response(
        self,
        response: httpx.Response,
        *,
        fallback_model: str,
    ) -> lm15.Response:
        if response.status_code >= 400:
            msg, err_body = _parse_error_body(response)
            raise IdemcoreAPIError(
                msg,
                status_code=response.status_code,
                response_body=err_body,
            )
        try:
            body = response.json()
        except Exception as exc:
            raise IdemcoreAPIError(
                f"Invalid JSON returned by Idemcore API: {exc}",
                status_code=response.status_code,
                response_body=response.text,
            ) from exc

        if not isinstance(body, Mapping):
            raise IdemcoreAPIError(
                "Expected a JSON object from Idemcore /chat/completions.",
                status_code=response.status_code,
                response_body=body,
            )

        fields = extract_receipt_fields(body, response.headers)
        response_id = str(body.get("id") or "")
        model_name = str(body.get("model") or fallback_model)
        self._ledger.record(model=model_name, response_id=response_id, fields=fields)

        try:
            return lm15.response_from_openai_chat(body, model=model_name)
        except Exception as exc:
            raise IdemcoreAPIError(
                f"Failed to parse Idemcore chat completion payload: {exc}",
                status_code=response.status_code,
                response_body=body,
            ) from exc


class _IdemcoreSyncEngine(_IdemcoreBaseEngine):
    """Sync DSPy Engine + StreamingEngine backed by httpx.Client."""

    def __init__(
        self,
        *,
        http_client: httpx.Client | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._client = http_client
        self._owns_client = http_client is None

    def _get_client(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(timeout=self._timeout)
            self._owns_client = True
        return self._client

    def close(self) -> None:
        if self._owns_client and self._client is not None:
            self._client.close()
            self._client = None

    def complete(self, request: lm15.Request) -> lm15.Response:
        payload = _build_chat_payload(
            request,
            default_model=self._model,
            default_max_tokens=self._max_tokens,
            extra_body=self._extra_body,
            stream=False,
        )
        try:
            response = self._get_client().post(
                self._endpoint(),
                headers=self._headers(),
                json=payload,
            )
        except httpx.HTTPError as exc:
            raise IdemcoreAPIError(f"HTTP error calling Idemcore API: {exc}") from exc
        return self._parse_json_response(response, fallback_model=payload["model"])

    def stream(self, request: lm15.Request) -> Iterator[Any]:
        payload = _build_chat_payload(
            request,
            default_model=self._model,
            default_max_tokens=self._max_tokens,
            extra_body=self._extra_body,
            stream=True,
        )
        headers = self._headers()
        headers["Accept"] = "text/event-stream"

        response_id = ""
        model_name = payload["model"]
        finish_reason: lm15.FinishReason = "stop"
        usage: lm15.Usage | None = None
        receipt_fields: dict[str, Any] = {}
        started = False

        try:
            with self._get_client().stream(
                "POST",
                self._endpoint(),
                headers=headers,
                json=payload,
            ) as response:
                if response.status_code >= 400:
                    response.read()
                    msg, err_body = _parse_error_body(response)
                    raise IdemcoreAPIError(
                        msg,
                        status_code=response.status_code,
                        response_body=err_body,
                    )

                _merge_receipt_fields(receipt_fields, extract_receipt_fields({}, response.headers))

                for chunk in iter_sse_json(response.iter_lines()):
                    if isinstance(chunk.get("id"), str) and chunk["id"]:
                        response_id = chunk["id"]
                    if isinstance(chunk.get("model"), str) and chunk["model"]:
                        model_name = chunk["model"]
                    _merge_receipt_fields(receipt_fields, extract_receipt_fields(chunk, None))

                    if not started:
                        started = True
                        yield lm15.StreamStartEvent(id=response_id, model=model_name)

                    chunk_usage = _usage_from_dict(chunk.get("usage"))
                    if chunk_usage is not None:
                        usage = chunk_usage

                    choices = chunk.get("choices")
                    if isinstance(choices, list) and choices:
                        choice0 = choices[0]
                        if isinstance(choice0, Mapping):
                            if choice0.get("finish_reason") is not None:
                                finish_reason = _normalize_finish_reason(choice0["finish_reason"])
                            delta = choice0.get("delta")
                            if isinstance(delta, Mapping):
                                content = delta.get("content")
                                if isinstance(content, str) and content:
                                    yield lm15.StreamDeltaEvent(
                                        delta=lm15.TextDelta(text=content, part_index=0)
                                    )
                                tool_calls = delta.get("tool_calls")
                                if isinstance(tool_calls, list):
                                    for tc in tool_calls:
                                        if not isinstance(tc, Mapping):
                                            continue
                                        fn = tc.get("function")
                                        fn_map = fn if isinstance(fn, Mapping) else {}
                                        tc_idx = int(tc.get("index", 0))
                                        yield lm15.StreamDeltaEvent(
                                            delta=lm15.ToolCallDelta(
                                                input=str(fn_map.get("arguments") or ""),
                                                part_index=tc_idx + 1,
                                                id=(
                                                    str(tc["id"])
                                                    if isinstance(tc.get("id"), str) and tc["id"]
                                                    else None
                                                ),
                                                name=(
                                                    str(fn_map["name"])
                                                    if isinstance(fn_map.get("name"), str)
                                                    and fn_map["name"]
                                                    else None
                                                ),
                                            )
                                        )
        except httpx.HTTPError as exc:
            raise IdemcoreAPIError(f"HTTP stream error calling Idemcore API: {exc}") from exc

        if not started:
            yield lm15.StreamStartEvent(id=response_id, model=model_name)

        self._ledger.record(
            model=model_name,
            response_id=response_id,
            fields=receipt_fields,
        )
        yield lm15.StreamEndEvent(
            finish_reason=finish_reason,
            usage=usage,
            provider_data=dict(receipt_fields) if receipt_fields else None,
        )


class _IdemcoreAsyncEngine(_IdemcoreBaseEngine):
    """Async DSPy AsyncEngine + AsyncStreamingEngine backed by httpx.AsyncClient."""

    def __init__(
        self,
        *,
        async_http_client: httpx.AsyncClient | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._client = async_http_client
        self._owns_client = async_http_client is None

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self._timeout)
            self._owns_client = True
        return self._client

    async def aclose(self) -> None:
        if self._owns_client and self._client is not None:
            await self._client.aclose()
            self._client = None

    async def complete(self, request: lm15.Request) -> lm15.Response:
        payload = _build_chat_payload(
            request,
            default_model=self._model,
            default_max_tokens=self._max_tokens,
            extra_body=self._extra_body,
            stream=False,
        )
        try:
            response = await self._get_client().post(
                self._endpoint(),
                headers=self._headers(),
                json=payload,
            )
        except httpx.HTTPError as exc:
            raise IdemcoreAPIError(f"HTTP error calling Idemcore API: {exc}") from exc
        return self._parse_json_response(response, fallback_model=payload["model"])

    async def stream(self, request: lm15.Request) -> AsyncIterator[Any]:
        payload = _build_chat_payload(
            request,
            default_model=self._model,
            default_max_tokens=self._max_tokens,
            extra_body=self._extra_body,
            stream=True,
        )
        headers = self._headers()
        headers["Accept"] = "text/event-stream"

        response_id = ""
        model_name = payload["model"]
        finish_reason: lm15.FinishReason = "stop"
        usage: lm15.Usage | None = None
        receipt_fields: dict[str, Any] = {}
        started = False

        try:
            async with self._get_client().stream(
                "POST",
                self._endpoint(),
                headers=headers,
                json=payload,
            ) as response:
                if response.status_code >= 400:
                    await response.aread()
                    msg, err_body = _parse_error_body(response)
                    raise IdemcoreAPIError(
                        msg,
                        status_code=response.status_code,
                        response_body=err_body,
                    )

                _merge_receipt_fields(receipt_fields, extract_receipt_fields({}, response.headers))

                async for chunk in aiter_sse_json(response.aiter_lines()):
                    if isinstance(chunk.get("id"), str) and chunk["id"]:
                        response_id = chunk["id"]
                    if isinstance(chunk.get("model"), str) and chunk["model"]:
                        model_name = chunk["model"]
                    _merge_receipt_fields(receipt_fields, extract_receipt_fields(chunk, None))

                    if not started:
                        started = True
                        yield lm15.StreamStartEvent(id=response_id, model=model_name)

                    chunk_usage = _usage_from_dict(chunk.get("usage"))
                    if chunk_usage is not None:
                        usage = chunk_usage

                    choices = chunk.get("choices")
                    if isinstance(choices, list) and choices:
                        choice0 = choices[0]
                        if isinstance(choice0, Mapping):
                            if choice0.get("finish_reason") is not None:
                                finish_reason = _normalize_finish_reason(choice0["finish_reason"])
                            delta = choice0.get("delta")
                            if isinstance(delta, Mapping):
                                content = delta.get("content")
                                if isinstance(content, str) and content:
                                    yield lm15.StreamDeltaEvent(
                                        delta=lm15.TextDelta(text=content, part_index=0)
                                    )
                                tool_calls = delta.get("tool_calls")
                                if isinstance(tool_calls, list):
                                    for tc in tool_calls:
                                        if not isinstance(tc, Mapping):
                                            continue
                                        fn = tc.get("function")
                                        fn_map = fn if isinstance(fn, Mapping) else {}
                                        tc_idx = int(tc.get("index", 0))
                                        yield lm15.StreamDeltaEvent(
                                            delta=lm15.ToolCallDelta(
                                                input=str(fn_map.get("arguments") or ""),
                                                part_index=tc_idx + 1,
                                                id=(
                                                    str(tc["id"])
                                                    if isinstance(tc.get("id"), str) and tc["id"]
                                                    else None
                                                ),
                                                name=(
                                                    str(fn_map["name"])
                                                    if isinstance(fn_map.get("name"), str)
                                                    and fn_map["name"]
                                                    else None
                                                ),
                                            )
                                        )
        except httpx.HTTPError as exc:
            raise IdemcoreAPIError(f"HTTP stream error calling Idemcore API: {exc}") from exc

        if not started:
            yield lm15.StreamStartEvent(id=response_id, model=model_name)

        self._ledger.record(
            model=model_name,
            response_id=response_id,
            fields=receipt_fields,
        )
        yield lm15.StreamEndEvent(
            finish_reason=finish_reason,
            usage=usage,
            provider_data=dict(receipt_fields) if receipt_fields else None,
        )


def _coerce_forward_request(
    *,
    model: str,
    prompt: str | None,
    messages: Sequence[Mapping[str, Any]] | None,
    temperature: float | None,
    max_tokens: int | None,
    kwargs: Mapping[str, Any],
) -> lm15.Request:
    _validate_temperature(temperature)
    if prompt is None and messages is None:
        raise ValueError("Either prompt or messages must be provided.")
    if messages is not None:
        chat_messages = [dict(m) for m in messages]
    else:
        chat_messages = [{"role": "user", "content": str(prompt)}]

    system_parts: list[str] = []
    lm15_messages: list[lm15.Message] = []
    for msg in chat_messages:
        role = str(msg.get("role", "user"))
        content = msg.get("content")
        text = "" if content is None else str(content)
        if role in ("system", "developer"):
            if text:
                system_parts.append(text)
        elif role == "assistant":
            lm15_messages.append(lm15.Message(role="assistant", parts=(lm15.TextPart(text=text),)))
        else:
            lm15_messages.append(lm15.Message(role="user", parts=(lm15.TextPart(text=text),)))

    cfg_kwargs: dict[str, Any] = {"temperature": 0.0}
    if max_tokens is not None:
        cfg_kwargs["max_tokens"] = max_tokens
    for opt in ("top_p", "seed", "frequency_penalty", "presence_penalty", "response_format"):
        if opt in kwargs and kwargs[opt] is not None:
            cfg_kwargs[opt] = kwargs[opt]
    if "stop" in kwargs and kwargs["stop"] is not None:
        stop_val = kwargs["stop"]
        cfg_kwargs["stop"] = (stop_val,) if isinstance(stop_val, str) else tuple(stop_val)

    return lm15.Request(
        model=model,
        system="\n".join(system_parts) if system_parts else None,
        messages=tuple(lm15_messages),
        config=lm15.Config(**cfg_kwargs),
    )


class IdemcoreLM(dspy.BaseLM):
    """DSPy BaseLM wrapper for the Idemcore OpenAI-compatible API.

    Enforces temperature=0.0 (greedy decoding) and captures signed Idemcore
    receipts for every turn in a thread-safe ReceiptLedger.
    """

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        *,
        api_key: str | None = None,
        base_url: str = DEFAULT_API_BASE_URL,
        model_type: Literal["auto", "chat", "text", "responses"] = "chat",
        temperature: float | None = 0.0,
        max_tokens: int | None = None,
        cache: bool = False,
        callbacks: list[BaseCallback] | None = None,
        num_retries: int = 0,
        timeout: float = 60.0,
        default_headers: Mapping[str, str] | None = None,
        extra_body: Mapping[str, Any] | None = None,
        receipt_ledger: ReceiptLedger | None = None,
        http_client: httpx.Client | None = None,
        async_http_client: httpx.AsyncClient | None = None,
        **kwargs: Any,
    ) -> None:
        temp = _validate_temperature(temperature)
        self._idemcore_base_url = base_url.rstrip("/")
        self._idemcore_timeout = timeout
        self._idemcore_extra_body = dict(extra_body or {})
        self.receipt_ledger = receipt_ledger if receipt_ledger is not None else ReceiptLedger()

        engine_kwargs: dict[str, Any] = {
            "model": model,
            "api_key": api_key,
            "base_url": self._idemcore_base_url,
            "max_tokens": max_tokens,
            "timeout": timeout,
            "default_headers": default_headers,
            "extra_body": self._idemcore_extra_body,
            "ledger": self.receipt_ledger,
        }
        self._sync_engine = _IdemcoreSyncEngine(http_client=http_client, **engine_kwargs)
        self._async_engine = _IdemcoreAsyncEngine(
            async_http_client=async_http_client, **engine_kwargs
        )

        super().__init__(
            model=model,
            model_type=model_type,
            temperature=temp,
            max_tokens=max_tokens,
            cache=cache,
            callbacks=callbacks,
            num_retries=num_retries,
            engine=self._sync_engine,
            async_engine=self._async_engine,
            **kwargs,
        )

    @property
    def last_receipt(self) -> dict[str, Any] | None:
        """Return a shallow copy of the most recently captured receipt, or None."""
        return self.receipt_ledger.last_receipt

    @property
    def last_receipt_entry(self) -> ReceiptEntry | None:
        """Return the most recent ReceiptEntry, or None."""
        return self.receipt_ledger.last_entry

    @property
    def receipts(self) -> list[dict[str, Any]]:
        """Return a list of all captured non-empty receipt dicts in turn order."""
        return self.receipt_ledger.receipts

    @property
    def receipt_entries(self) -> list[ReceiptEntry]:
        """Return all recorded ReceiptEntry records in turn order."""
        return self.receipt_ledger.entries

    def clear_receipts(self) -> None:
        """Clear all recorded receipts from the ledger."""
        self.receipt_ledger.clear()

    def forward(
        self,
        prompt: str | None = None,
        messages: Sequence[Mapping[str, Any]] | None = None,
        **kwargs: Any,
    ) -> lm15.Response:
        """Execute a synchronous chat completion turn and return a dspy.lm15.Response."""
        temperature = kwargs.pop("temperature", 0.0)
        max_tokens = kwargs.pop("max_tokens", self.kwargs.get("max_tokens"))
        req = _coerce_forward_request(
            model=self.model,
            prompt=prompt,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            kwargs=kwargs,
        )
        return self._sync_engine.complete(req)

    async def aforward(
        self,
        prompt: str | None = None,
        messages: Sequence[Mapping[str, Any]] | None = None,
        **kwargs: Any,
    ) -> lm15.Response:
        """Execute an asynchronous chat completion turn and return a dspy.lm15.Response."""
        temperature = kwargs.pop("temperature", 0.0)
        max_tokens = kwargs.pop("max_tokens", self.kwargs.get("max_tokens"))
        req = _coerce_forward_request(
            model=self.model,
            prompt=prompt,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            kwargs=kwargs,
        )
        return await self._async_engine.complete(req)

    def copy(self, **kwargs: Any) -> IdemcoreLM:
        """Return a shallow copy with updated options while enforcing temperature=0.0."""
        if "temperature" in kwargs:
            kwargs["temperature"] = _validate_temperature(kwargs["temperature"])
        return super().copy(**kwargs)

    def dump_state(self) -> dict[str, Any]:
        """Return a sanitized reconstruction state excluding credentials."""
        filtered_kwargs = {k: v for k, v in self.kwargs.items() if k not in ("api_key", "lm_class")}
        return {
            "model": self.model,
            "model_type": self.model_type,
            "base_url": self._idemcore_base_url,
            "cache": self.cache,
            "num_retries": self.num_retries,
            **filtered_kwargs,
        }

    def close(self) -> None:
        """Close owned synchronous HTTP resources."""
        self._sync_engine.close()

    async def aclose(self) -> None:
        """Close owned asynchronous HTTP resources."""
        await self._async_engine.aclose()

    def __enter__(self) -> IdemcoreLM:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    async def __aenter__(self) -> IdemcoreLM:
        return self

    async def __aexit__(self, *_: Any) -> None:
        await self.aclose()
