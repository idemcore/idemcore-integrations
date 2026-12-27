"""Idemcore chat client that emits OpenInference LLM spans and receipt attributes for Arize Phoenix."""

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
from urllib.parse import urlsplit

import httpx

from ._otel import FallbackPhoenixTracer, get_tracer
from .receipts import ReceiptEntry, ReceiptLedger, ReceiptVerificationResult, extract_receipt
from .tracing import (
    PhoenixRecordResult,
    record_receipt_on_phoenix_span,
    set_error,
    set_request_attributes,
)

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

_RETRY_STATUS = frozenset({408, 409, 429, 500, 502, 503, 504})
_RESERVED_BODY_KEYS = frozenset({"temperature", "model", "messages", "stream"})


class IdemcoreError(RuntimeError):
    """Base error raised by idemcore-phoenix."""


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
class PhoenixChatResult:
    """Result of a chat completion traced for Arize Phoenix."""

    content: str
    model: str
    response_id: str | None
    finish_reason: str | None
    usage: dict[str, Any] | None
    receipt: dict[str, Any] | None
    receipt_sha256: str | None
    verification: ReceiptVerificationResult
    raw: dict[str, Any] = field(repr=False)
    span: Any = field(default=None, repr=False)
    score_value: float | None = None
    annotation: dict[str, Any] = field(default_factory=dict)
    record: PhoenixRecordResult | None = field(default=None, repr=False)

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


class IdemcorePhoenixClient:
    """Idemcore chat client that wraps each call in an OpenInference LLM span.

    Every request goes to /v1/chat/completions with temperature=0.0 (greedy
    decoding), whatever temperature is passed at construction or per call.
    Each span carries OpenInference LLM attributes
    (openinference.span.kind=LLM, llm.provider=idemcore, llm.model_name,
    llm.invocation_parameters, token counts, input.value and output.value)
    plus Idemcore receipt attributes (idemcore.receipt.present,
    idemcore.receipt.sha256, idemcore.receipt.verified,
    idemcore.receipt.key_id) and the evaluation score
    idemcore_receipt_verified (1.0 or 0.0). A missing, malformed, or tampered
    receipt adds an idemcore.receipt.verification_failed span event; with
    strict_receipts=True the span is marked as an error and
    IdemcoreReceiptError is raised after the failure is recorded.

    Works with any OpenTelemetry Tracer (including the tracer provider
    registered by phoenix.otel.register) and with the built-in
    FallbackPhoenixTracer. API keys and authorization headers are never
    recorded on spans.
    """

    def __init__(
        self,
        model: str | None = None,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        system_prompt: str | None = None,
        max_tokens: int | None = None,
        receipt_log_path: str | os.PathLike[str] | None = None,
        timeout: float = DEFAULT_TIMEOUT,
        max_retries: int = DEFAULT_MAX_RETRIES,
        strict_models: bool = False,
        verify_receipts: bool = True,
        strict_receipts: bool = False,
        public_key: Any = None,
        tracer: Any = None,
        tracer_provider: Any = None,
        annotation_sink: Any = None,
        emit_receipt_payload: bool = False,
        record_content: bool = True,
        record_score: bool = True,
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
        self.tracer = get_tracer(tracer, tracer_provider=tracer_provider)
        if annotation_sink is None and isinstance(self.tracer, FallbackPhoenixTracer):
            annotation_sink = self.tracer
        self.annotation_sink = annotation_sink
        self.emit_receipt_payload = bool(emit_receipt_payload)
        self.record_content = bool(record_content)
        self.record_score = bool(record_score)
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
        self.last_result: PhoenixChatResult | None = None

    @staticmethod
    def _warn_temperature(temperature: Any) -> None:
        if temperature is None:
            return
        try:
            requested: float | None = float(temperature)
        except (TypeError, ValueError):
            requested = None
        if requested is None or requested != DETERMINISTIC_TEMPERATURE:
            logger.info("Ignoring temperature=%r; idemcore-phoenix always sends 0.0.", temperature)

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
    def server_address(self) -> str | None:
        return urlsplit(self.endpoint).hostname

    @property
    def temperature(self) -> float:
        return DETERMINISTIC_TEMPERATURE

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._resolve_api_key()}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": f"idemcore-phoenix/{PACKAGE_VERSION}",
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

    def __enter__(self) -> IdemcorePhoenixClient:  # noqa: PYI034
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    async def __aenter__(self) -> IdemcorePhoenixClient:  # noqa: PYI034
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

    def _finish(
        self,
        span: Any,
        data: dict[str, Any],
        receipt: dict[str, Any] | None,
        digest: str | None,
        request_index: int,
        payload: Mapping[str, Any] | None = None,
    ) -> PhoenixChatResult:
        response_id = str(data["id"]) if data.get("id") is not None else None
        model = str(data.get("model") or self.model)
        if receipt is not None:
            entry = self._ledger.record(
                receipt, receipt_sha256=digest, response_id=response_id, model=model
            )
            digest = entry.receipt_sha256
        record: PhoenixRecordResult | None = None
        strict_error: IdemcoreReceiptError | None = None
        try:
            record = record_receipt_on_phoenix_span(
                span,
                receipt,
                receipt_sha256=digest if receipt is not None else None,
                public_key=self.public_key,
                verify=self.verify_receipts or self.strict_receipts,
                strict=self.strict_receipts,
                response=data,
                record_content=self.record_content,
                record_score=self.record_score,
                emit_receipt_payload=self.emit_receipt_payload,
                annotation_sink=self.annotation_sink,
                response_id=response_id,
            )
            verification = record.verification
        except IdemcoreReceiptError as exc:
            # Strict mode: the failure is already recorded on the span; finish
            # bookkeeping (ledger, JSONL log) before re-raising.
            strict_error = exc
            verification = exc.verification or ReceiptVerificationResult(
                valid=False, reason="verification_failed"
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
        choices = data.get("choices") or [{}]
        choice = choices[0] if isinstance(choices[0], Mapping) else {}
        message = choice.get("message")
        text = _content_to_text(message.get("content")) if isinstance(message, Mapping) else ""
        finish = choice.get("finish_reason")
        usage = data.get("usage")
        result = PhoenixChatResult(
            content=text,
            model=model,
            response_id=response_id,
            finish_reason=str(finish) if finish is not None else None,
            usage=dict(usage) if isinstance(usage, Mapping) else None,
            receipt=receipt,
            receipt_sha256=digest if receipt is not None else None,
            verification=verification,
            raw=data,
            span=span,
            score_value=record.score
            if record is not None
            else (1.0 if verification.valid else 0.0),
            annotation=dict(record.annotation) if record is not None else {},
            record=record,
        )
        self.last_result = result
        if strict_error is not None:
            raise strict_error
        if self.strict_receipts and not verification.valid:
            raise IdemcoreReceiptError(
                f"Idemcore receipt verification failed: {verification.reason}", verification
            )
        return result

    def _start_span(self, payload: Mapping[str, Any]) -> Any:
        model = str(payload.get("model") or self.model)
        cm = self.tracer.start_as_current_span(
            f"chat {model}", record_exception=False, set_status_on_exception=False
        )
        span = cm.__enter__()
        set_request_attributes(
            span,
            payload,
            model=model,
            record_content=self.record_content,
        )
        return cm, span

    @staticmethod
    def _end_span(cm: Any, span: Any, exc: BaseException | None) -> None:
        if exc is not None:
            recorder = getattr(span, "record_exception", None)
            if callable(recorder):
                recorder(exc)
            error_type = (
                str(exc.status_code)
                if isinstance(exc, IdemcoreAPIError) and exc.status_code is not None
                else type(exc).__qualname__
            )
            if not isinstance(exc, IdemcoreReceiptError):
                set_error(span, error_type, str(exc))
        cm.__exit__(None, None, None)

    def chat(
        self,
        messages: str | Mapping[str, Any] | Sequence[Any],
        *,
        model: str | None = None,
        stop: Any = None,
        max_tokens: int | None = None,
        temperature: Any = None,
        extra_body: Mapping[str, Any] | None = None,
    ) -> PhoenixChatResult:
        """Send a traced chat completion synchronously."""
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
        cm, span = self._start_span(payload)
        error: BaseException | None = None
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
            return self._finish(span, data, receipt, digest, request_index, payload)
        except BaseException as exc:
            error = exc
            raise
        finally:
            self._end_span(cm, span, error)

    async def achat(
        self,
        messages: str | Mapping[str, Any] | Sequence[Any],
        *,
        model: str | None = None,
        stop: Any = None,
        max_tokens: int | None = None,
        temperature: Any = None,
        extra_body: Mapping[str, Any] | None = None,
    ) -> PhoenixChatResult:
        """Send a traced chat completion asynchronously."""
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
        cm, span = self._start_span(payload)
        error: BaseException | None = None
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
            return self._finish(span, data, receipt, digest, request_index, payload)
        except BaseException as exc:
            error = exc
            raise
        finally:
            self._end_span(cm, span, error)


def instrument_idemcore(
    client: IdemcorePhoenixClient | None = None,
    *,
    tracer: Any = None,
    tracer_provider: Any = None,
    **kwargs: Any,
) -> IdemcorePhoenixClient:
    """Return a traced Idemcore client bound to ``tracer`` or ``tracer_provider``.

    Pass an existing ``IdemcorePhoenixClient`` to rebind its tracer; otherwise a
    new client is created from ``kwargs`` (the same options as
    ``IdemcorePhoenixClient``).
    """
    if client is None:
        return IdemcorePhoenixClient(tracer=tracer, tracer_provider=tracer_provider, **kwargs)
    if kwargs:
        raise IdemcoreConfigError(
            "instrument_idemcore() does not accept client options when a client is given."
        )
    client.tracer = get_tracer(tracer, tracer_provider=tracer_provider)
    return client


__all__ = [
    "DEFAULT_BASE_URL",
    "DEFAULT_MODEL",
    "DETERMINISTIC_TEMPERATURE",
    "IDEMCORE_ENV_BASE_URL",
    "IDEMCORE_ENV_KEY",
    "SUPPORTED_MODELS",
    "IdemcoreAPIError",
    "IdemcoreConfigError",
    "IdemcoreError",
    "IdemcorePhoenixClient",
    "IdemcoreReceiptError",
    "PhoenixChatResult",
    "instrument_idemcore",
]
