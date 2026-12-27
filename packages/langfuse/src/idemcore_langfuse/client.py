"""Idemcore chat client that logs generations to a duck-typed Langfuse client."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from ._langfuse import FallbackLangfuseClient, safe_call
from .receipts import (
    ReceiptEntry,
    ReceiptLedger,
    ReceiptVerificationResult,
    extract_receipt,
)
from .recording import record_receipt_on_generation, sanitize_metadata

logger = logging.getLogger(__name__)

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
DEFAULT_MAX_RETRIES = 2
PACKAGE_VERSION = "0.1.1"
TRACE_NAME = "idemcore.chat"

_RETRY_STATUS = frozenset({408, 409, 429, 500, 502, 503, 504})
_RESERVED_BODY_KEYS = frozenset({"temperature", "model", "messages", "stream"})


class IdemcoreError(RuntimeError):
    """Base error raised by idemcore-langfuse."""


class IdemcoreConfigError(IdemcoreError):
    """Raised when configuration such as the API key or model is invalid."""


class IdemcoreAPIError(IdemcoreError):
    """Raised when the Idemcore API returns an error or an unusable response."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class IdemcoreReceiptError(IdemcoreError):
    """Raised in strict mode when a receipt is missing, malformed, or fails verification."""

    def __init__(self, message: str, verification: ReceiptVerificationResult | None = None) -> None:
        super().__init__(message)
        self.verification = verification


@dataclass
class LangfuseChatResult:
    """Result of a chat completion logged to Langfuse."""

    content: str
    model: str
    response_id: str | None
    finish_reason: str | None
    usage: dict[str, Any] | None
    receipt: dict[str, Any] | None
    receipt_sha256: str | None
    verification: ReceiptVerificationResult
    raw: dict[str, Any] = field(repr=False)
    trace: Any = field(default=None, repr=False)
    generation: Any = field(default=None, repr=False)

    @property
    def receipt_verified(self) -> bool:
        """True when the receipt passed offline Ed25519 verification."""
        return bool(self.verification.valid)


def _content_to_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping) and item.get("type", "text") == "text":
                parts.append(str(item.get("text", "")))
        return "".join(parts)
    return str(content)


def _normalize_messages(
    messages: str | Mapping[str, Any] | Sequence[Any],
    system_prompt: str | None = None,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if system_prompt:
        out.append({"role": "system", "content": system_prompt})
    if isinstance(messages, str):
        out.append({"role": "user", "content": messages})
        return out
    if isinstance(messages, Mapping):
        out.append(
            {
                "role": str(messages.get("role") or "user"),
                "content": _content_to_text(messages.get("content")),
            }
        )
        return out
    for message in messages:
        if isinstance(message, str):
            out.append({"role": "user", "content": message})
        elif isinstance(message, Mapping):
            out.append(
                {
                    "role": str(message.get("role") or "user"),
                    "content": message.get("content")
                    if isinstance(message.get("content"), list)
                    else _content_to_text(message.get("content")),
                }
            )
        else:
            role = getattr(message, "role", "user")
            out.append(
                {"role": str(role), "content": _content_to_text(getattr(message, "content", ""))}
            )
    return out


def _normalize_stop(stop: Any) -> list[str] | None:
    if stop is None:
        return None
    if isinstance(stop, str):
        return [stop]
    if isinstance(stop, Sequence):
        values = [str(s) for s in stop]
        return values or None
    return [str(stop)]


def _error_message(response: httpx.Response) -> str:
    try:
        data = response.json()
    except ValueError:
        text = response.text.strip()
        return text[:500] if text else (response.reason_phrase or "request failed")
    if isinstance(data, Mapping):
        err = data.get("error")
        if isinstance(err, Mapping) and err.get("message"):
            return str(err["message"])[:500]
        if isinstance(err, str):
            return err[:500]
    return response.reason_phrase or "request failed"


class IdemcoreLangfuseClient:
    """Idemcore chat client that logs each call as a Langfuse generation.

    Every request goes to ``/v1/chat/completions`` with ``temperature=0.0``
    (greedy decoding), whatever temperature is passed at construction or per
    call. Each generation carries the metadata keys
    ``idemcore_receipt_present``, ``idemcore_receipt_sha256``,
    ``idemcore_receipt_verified``, and ``idemcore_receipt_key_id``, plus a
    numeric ``idemcore_receipt_verified`` score (``1.0`` verified, ``0.0``
    missing, malformed, or tampered). With ``strict_receipts=True`` the failed
    metadata and ``0.0`` score are still recorded and then
    ``IdemcoreReceiptError`` is raised.

    ``langfuse`` may be any duck-typed Langfuse client (``trace()`` returning
    an object with ``generation()``). When omitted, an in-memory
    ``FallbackLangfuseClient`` is used.

    API keys, authorization headers, signatures, public keys, and internal
    compute fields are never written to Langfuse.
    """

    def __init__(
        self,
        model: str | None = None,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        langfuse: Any = None,
        system_prompt: str | None = None,
        max_tokens: int | None = None,
        receipt_log_path: str | os.PathLike[str] | None = None,
        timeout: float = DEFAULT_TIMEOUT,
        max_retries: int = DEFAULT_MAX_RETRIES,
        strict_models: bool = False,
        verify_receipts: bool = True,
        strict_receipts: bool = False,
        public_key: Any = None,
        trace_name: str = TRACE_NAME,
        metadata: Mapping[str, Any] | None = None,
        temperature: float | None = None,
        extra_body: Mapping[str, Any] | None = None,
        http_client: httpx.Client | None = None,
        async_http_client: httpx.AsyncClient | None = None,
        transport: httpx.BaseTransport | None = None,
        async_transport: httpx.AsyncBaseTransport | None = None,
        ledger: ReceiptLedger | None = None,
    ) -> None:
        requested = str(model).strip() if model else DEFAULT_MODEL
        self.strict_models = bool(strict_models)
        if requested not in SUPPORTED_MODELS:
            if self.strict_models:
                raise IdemcoreConfigError(
                    f"Unsupported model {requested!r}. "
                    f"Supported models: {', '.join(SUPPORTED_MODELS)}."
                )
            logger.warning(
                "Model %r is not one of the documented Idemcore hosted models: %s",
                requested,
                ", ".join(SUPPORTED_MODELS),
            )
        self.model = requested
        self._api_key = api_key
        self._base_url = base_url
        self.langfuse = langfuse if langfuse is not None else FallbackLangfuseClient()
        self.trace_name = trace_name
        clean_meta = sanitize_metadata(metadata) if metadata else {}
        self.metadata: dict[str, Any] = clean_meta if isinstance(clean_meta, dict) else {}
        self.system_prompt = system_prompt or None
        if max_tokens is not None and (isinstance(max_tokens, bool) or int(max_tokens) <= 0):
            raise IdemcoreConfigError("max_tokens must be a positive number.")
        self.max_tokens = int(max_tokens) if max_tokens is not None else None
        self.receipt_log_path = (
            Path(os.fspath(receipt_log_path)).expanduser() if receipt_log_path else None
        )
        self.timeout = float(timeout)
        self.max_retries = max(0, int(max_retries))
        self.verify_receipts = bool(verify_receipts)
        self.strict_receipts = bool(strict_receipts)
        self.public_key = public_key
        self._warn_temperature(temperature)
        body = dict(extra_body or {})
        if "temperature" in body:
            self._warn_temperature(body.pop("temperature"))
        for key in list(body):
            if key in _RESERVED_BODY_KEYS:
                body.pop(key)
        self.extra_body = body
        self._transport = transport
        self._async_transport = async_transport
        self._client = http_client
        self._owns_client = http_client is None
        self._async_client = async_http_client
        self._owns_async_client = async_http_client is None
        self._client_lock = threading.Lock()
        self._log_lock = threading.Lock()
        self._ledger = ledger if ledger is not None else ReceiptLedger()
        self._request_counter = 0
        self.last_result: LangfuseChatResult | None = None

    @staticmethod
    def _warn_temperature(temperature: Any) -> None:
        if temperature is None:
            return
        try:
            requested: float | None = float(temperature)
        except (TypeError, ValueError):
            requested = None
        if requested is None or requested != DETERMINISTIC_TEMPERATURE:
            logger.info("Ignoring temperature=%r; idemcore-langfuse always sends 0.0.", temperature)

    # ------------------------------------------------------------------ config
    def _resolve_api_key(self) -> str:
        key = self._api_key or os.environ.get(IDEMCORE_ENV_KEY)
        if not key:
            raise IdemcoreConfigError(
                "An Idemcore API key is required. Pass api_key=... or set IDEMCORE_API_KEY."
            )
        return key

    def _resolve_base_url(self) -> str:
        base = self._base_url or os.environ.get(IDEMCORE_ENV_BASE_URL) or DEFAULT_BASE_URL
        if not isinstance(base, str) or not base.strip():
            raise IdemcoreConfigError("base_url must be a non-empty URL.")
        return base.strip().rstrip("/")

    @property
    def endpoint(self) -> str:
        base = self._resolve_base_url()
        if base.endswith("/chat/completions"):
            return base
        return f"{base}/chat/completions"

    @property
    def temperature(self) -> float:
        return DETERMINISTIC_TEMPERATURE

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._resolve_api_key()}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": f"idemcore-langfuse/{PACKAGE_VERSION}",
        }

    def get_client(self) -> httpx.Client:
        with self._client_lock:
            if self._client is None:
                self._client = httpx.Client(timeout=self.timeout, transport=self._transport)
                self._owns_client = True
            return self._client

    def get_async_client(self) -> httpx.AsyncClient:
        if self._async_client is None:
            self._async_client = httpx.AsyncClient(
                timeout=self.timeout, transport=self._async_transport
            )
            self._owns_async_client = True
        return self._async_client

    def close(self) -> None:
        """Close the synchronous HTTP client created by this client."""
        with self._client_lock:
            if self._client is not None and self._owns_client:
                self._client.close()
                self._client = None

    async def aclose(self) -> None:
        """Close the asynchronous HTTP client created by this client."""
        if self._async_client is not None and self._owns_async_client:
            await self._async_client.aclose()
            self._async_client = None

    def flush(self) -> None:
        """Flush the underlying Langfuse client, when it supports flushing."""
        safe_call(self.langfuse, "flush")

    def __enter__(self) -> IdemcoreLangfuseClient:  # noqa: PYI034
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    async def __aenter__(self) -> IdemcoreLangfuseClient:  # noqa: PYI034
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    # ---------------------------------------------------------------- receipts
    @property
    def ledger(self) -> ReceiptLedger:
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

    def clear_receipts(self) -> None:
        """Remove all receipts recorded by this client."""
        self._ledger.clear_receipts()

    def _next_request_index(self) -> int:
        with self._log_lock:
            index = self._request_counter
            self._request_counter += 1
            return index

    def _append_log(self, line: Mapping[str, Any]) -> None:
        assert self.receipt_log_path is not None
        text = json.dumps(line, ensure_ascii=False, sort_keys=True) + "\n"
        with self._log_lock:
            path = self.receipt_log_path
            if path.parent and not path.parent.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "a", encoding="utf-8") as handle:
                handle.write(text)
                handle.flush()

    # ----------------------------------------------------------------- request
    def build_payload(
        self,
        messages: str | Mapping[str, Any] | Sequence[Any],
        *,
        model: str | None = None,
        stop: Any = None,
        max_tokens: int | None = None,
        temperature: Any = None,
        extra_body: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Build the JSON body for /chat/completions with temperature=0.0."""
        if temperature is not None:
            self._warn_temperature(temperature)
        payload: dict[str, Any] = dict(self.extra_body)
        if extra_body:
            payload.update(extra_body)
            if "temperature" in extra_body:
                self._warn_temperature(extra_body.get("temperature"))
        for key in list(payload):
            if key in _RESERVED_BODY_KEYS:
                payload.pop(key)
        payload.update(
            {
                "model": str(model).strip() if model else self.model,
                "messages": _normalize_messages(messages, self.system_prompt),
                "stream": False,
            }
        )
        limit = max_tokens if max_tokens is not None else self.max_tokens
        if limit is not None:
            payload["max_tokens"] = int(limit)
        stops = _normalize_stop(stop)
        if stops:
            payload["stop"] = stops
        # Greedy decoding is enforced whatever temperature was requested.
        payload["temperature"] = DETERMINISTIC_TEMPERATURE
        return payload

    def _parse(
        self, response: httpx.Response
    ) -> tuple[dict[str, Any], dict[str, Any] | None, str | None]:
        if response.status_code >= 400:
            raise IdemcoreAPIError(
                f"Idemcore API error {response.status_code}: {_error_message(response)}",
                status_code=response.status_code,
            )
        try:
            data = response.json()
        except ValueError as exc:
            raise IdemcoreAPIError(
                "Idemcore API returned a non-JSON response.", status_code=response.status_code
            ) from exc
        if not isinstance(data, Mapping):
            raise IdemcoreAPIError(
                "Idemcore API returned an unexpected response body.",
                status_code=response.status_code,
            )
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise IdemcoreAPIError(
                "Idemcore API response has no choices.", status_code=response.status_code
            )
        receipt, digest = extract_receipt(data, response.headers)
        return dict(data), receipt, digest

    @staticmethod
    def _retry_delay(attempt: int) -> float:
        return min(2.0**attempt * 0.5, 8.0)

    # ---------------------------------------------------------------- langfuse
    def _start_observation(
        self,
        payload: Mapping[str, Any],
        trace: Any,
        generation: Any,
        name: str | None,
        metadata: Mapping[str, Any] | None,
    ) -> tuple[Any, Any, bool]:
        """Return ``(trace, generation, owns_trace)`` for this call."""
        model = str(payload.get("model") or self.model)
        params: dict[str, Any] = {"temperature": DETERMINISTIC_TEMPERATURE}
        if payload.get("max_tokens") is not None:
            params["max_tokens"] = payload["max_tokens"]
        base_meta = dict(self.metadata)
        if metadata:
            clean = sanitize_metadata(metadata)
            if isinstance(clean, dict):
                base_meta.update(clean)
        gen_kwargs: dict[str, Any] = {
            "name": name or self.trace_name,
            "model": model,
            "model_parameters": params,
            "input": sanitize_metadata(payload.get("messages")),
        }
        if base_meta:
            gen_kwargs["metadata"] = base_meta
        owns_trace = False
        if generation is not None:
            return trace, generation, False
        if trace is None:
            trace = safe_call(
                self.langfuse,
                "trace",
                name=name or self.trace_name,
                input=gen_kwargs["input"],
                **({"metadata": base_meta} if base_meta else {}),
            )
            if trace is None:
                trace = safe_call(self.langfuse, "trace", name=name or self.trace_name)
            owns_trace = trace is not None
        if trace is not None:
            generation = safe_call(trace, "generation", **gen_kwargs)
        if generation is None:
            generation = safe_call(self.langfuse, "generation", **gen_kwargs)
        return trace, generation, owns_trace

    def _end_observation(
        self,
        trace: Any,
        generation: Any,
        owns_trace: bool,
        *,
        output: Any = None,
        error: BaseException | None = None,
    ) -> None:
        fields: dict[str, Any] = {}
        if output is not None:
            fields["output"] = sanitize_metadata(output)
        if error is not None:
            fields["level"] = "ERROR"
            fields["status_message"] = (
                f"Idemcore API error {error.status_code}"
                if isinstance(error, IdemcoreAPIError) and error.status_code is not None
                else type(error).__qualname__
            )
            if isinstance(error, IdemcoreReceiptError):
                fields["status_message"] = "receipt_verification_failed"
        if generation is not None:
            if callable(getattr(generation, "end", None)):
                safe_call(generation, "end", **fields)
            elif fields:
                safe_call(generation, "update", **fields)
        if owns_trace and trace is not None and output is not None:
            safe_call(trace, "update", output=sanitize_metadata(output))

    def _finish(
        self,
        trace: Any,
        generation: Any,
        data: dict[str, Any],
        receipt: dict[str, Any] | None,
        digest: str | None,
        request_index: int,
    ) -> LangfuseChatResult:
        response_id = str(data["id"]) if data.get("id") is not None else None
        model = str(data.get("model") or self.model)
        if receipt is not None:
            entry = self._ledger.record(
                receipt, receipt_sha256=digest, response_id=response_id, model=model
            )
            digest = entry.receipt_sha256
        choices = data.get("choices") or [{}]
        choice = choices[0] if isinstance(choices[0], Mapping) else {}
        message = choice.get("message")
        text = _content_to_text(message.get("content")) if isinstance(message, Mapping) else ""
        finish = choice.get("finish_reason")
        usage = data.get("usage")
        usage_dict = dict(usage) if isinstance(usage, Mapping) else None

        if generation is not None:
            gen_update: dict[str, Any] = {"output": text, "model": model}
            if usage_dict is not None:
                gen_update["usage"] = {
                    "input": usage_dict.get("prompt_tokens"),
                    "output": usage_dict.get("completion_tokens"),
                    "total": usage_dict.get("total_tokens"),
                    "unit": "TOKENS",
                }
            safe_call(generation, "update", **gen_update)

        verification = record_receipt_on_generation(
            generation if generation is not None else trace,
            receipt,
            receipt_sha256=digest if receipt is not None else None,
            public_key=self.public_key,
            verify=self.verify_receipts or self.strict_receipts,
            langfuse=self.langfuse,
            trace=trace,
        )
        if self.receipt_log_path is not None:
            self._append_log(
                {
                    "request_index": request_index,
                    "response_id": response_id,
                    "model": model,
                    "receipt": receipt,
                    "receipt_sha256": digest if receipt is not None else None,
                    "receipt_verified": verification.valid
                    if (self.verify_receipts or self.strict_receipts)
                    else None,
                }
            )
        result = LangfuseChatResult(
            content=text,
            model=model,
            response_id=response_id,
            finish_reason=str(finish) if finish is not None else None,
            usage=usage_dict,
            receipt=receipt,
            receipt_sha256=digest if receipt is not None else None,
            verification=verification,
            raw=data,
            trace=trace,
            generation=generation,
        )
        self.last_result = result
        if self.strict_receipts and not verification.valid:
            raise IdemcoreReceiptError(
                f"Idemcore receipt verification failed: {verification.reason}", verification
            )
        return result

    # -------------------------------------------------------------------- chat
    def chat(
        self,
        messages: str | Mapping[str, Any] | Sequence[Any],
        *,
        model: str | None = None,
        stop: Any = None,
        max_tokens: int | None = None,
        temperature: Any = None,
        extra_body: Mapping[str, Any] | None = None,
        trace: Any = None,
        generation: Any = None,
        name: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> LangfuseChatResult:
        """Send a chat completion synchronously and log it to Langfuse.

        Pass an existing Langfuse ``trace`` to attach the generation to it, or an
        existing ``generation`` to record on that generation directly.
        """
        payload = self.build_payload(
            messages,
            model=model,
            stop=stop,
            max_tokens=max_tokens,
            temperature=temperature,
            extra_body=extra_body,
        )
        headers = self._headers()
        client = self.get_client()
        request_index = self._next_request_index()
        trace, generation, owns = self._start_observation(
            payload, trace, generation, name, metadata
        )
        try:
            attempt = 0
            while True:
                try:
                    response = client.post(self.endpoint, json=payload, headers=headers)
                except httpx.HTTPError as exc:
                    if attempt < self.max_retries:
                        time.sleep(self._retry_delay(attempt))
                        attempt += 1
                        continue
                    raise IdemcoreAPIError(f"Idemcore API request failed: {exc}") from exc
                if response.status_code in _RETRY_STATUS and attempt < self.max_retries:
                    time.sleep(self._retry_delay(attempt))
                    attempt += 1
                    continue
                break
            data, receipt, digest = self._parse(response)
            result = self._finish(trace, generation, data, receipt, digest, request_index)
        except BaseException as exc:
            self._end_observation(trace, generation, owns, error=exc)
            raise
        self._end_observation(trace, generation, owns, output=result.content)
        return result

    async def achat(
        self,
        messages: str | Mapping[str, Any] | Sequence[Any],
        *,
        model: str | None = None,
        stop: Any = None,
        max_tokens: int | None = None,
        temperature: Any = None,
        extra_body: Mapping[str, Any] | None = None,
        trace: Any = None,
        generation: Any = None,
        name: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> LangfuseChatResult:
        """Send a chat completion asynchronously and log it to Langfuse."""
        payload = self.build_payload(
            messages,
            model=model,
            stop=stop,
            max_tokens=max_tokens,
            temperature=temperature,
            extra_body=extra_body,
        )
        headers = self._headers()
        client = self.get_async_client()
        request_index = self._next_request_index()
        trace, generation, owns = self._start_observation(
            payload, trace, generation, name, metadata
        )
        try:
            attempt = 0
            while True:
                try:
                    response = await client.post(self.endpoint, json=payload, headers=headers)
                except httpx.HTTPError as exc:
                    if attempt < self.max_retries:
                        await asyncio.sleep(self._retry_delay(attempt))
                        attempt += 1
                        continue
                    raise IdemcoreAPIError(f"Idemcore API request failed: {exc}") from exc
                if response.status_code in _RETRY_STATUS and attempt < self.max_retries:
                    await asyncio.sleep(self._retry_delay(attempt))
                    attempt += 1
                    continue
                break
            data, receipt, digest = self._parse(response)
            result = self._finish(trace, generation, data, receipt, digest, request_index)
        except BaseException as exc:
            self._end_observation(trace, generation, owns, error=exc)
            raise
        self._end_observation(trace, generation, owns, output=result.content)
        return result


__all__ = [
    "DEFAULT_BASE_URL",
    "DEFAULT_MODEL",
    "DETERMINISTIC_TEMPERATURE",
    "IDEMCORE_ENV_BASE_URL",
    "IDEMCORE_ENV_KEY",
    "SUPPORTED_MODELS",
    "TRACE_NAME",
    "IdemcoreAPIError",
    "IdemcoreConfigError",
    "IdemcoreError",
    "IdemcoreLangfuseClient",
    "IdemcoreReceiptError",
    "LangfuseChatResult",
]
