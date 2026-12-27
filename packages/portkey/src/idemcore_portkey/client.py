"""Idemcore chat clients with Portkey AI Gateway routing and receipt verification."""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import os
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Self

from ._http import (
    HttpResponse,
    TransportError,
    coerce_response,
    encode_json,
    urllib_transport,
)
from ._portkey import (
    DEFAULT_PORTKEY_GATEWAY_URL,
    AsyncPortkeyFeedbackClient,
    FallbackPortkeyLogger,
    PortkeyFeedbackClient,
    new_trace_id,
)
from .receipts import (
    ReceiptLedger,
    ReceiptVerificationResult,
    compute_receipt_sha256,
    extract_receipt,
)
from .recording import (
    PortkeyRecordResult,
    arecord_receipt_in_portkey,
    build_record,
    deliver_record,
    metadata_header_value,
    sanitize_metadata,
    secrets_scrubber,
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
PORTKEY_ENV_KEY = "PORTKEY_API_KEY"
DETERMINISTIC_TEMPERATURE = 0.0
DEFAULT_TIMEOUT = 120.0
DEFAULT_MAX_RETRIES = 2
PACKAGE_VERSION = "0.1.0"

MODE_DIRECT = "direct"
MODE_PROXY = "proxy"
SUPPORTED_MODES: tuple[str, ...] = (MODE_DIRECT, MODE_PROXY)

HEADER_PORTKEY_API_KEY = "x-portkey-api-key"
HEADER_PORTKEY_PROVIDER = "x-portkey-provider"
HEADER_PORTKEY_CUSTOM_HOST = "x-portkey-custom-host"
HEADER_PORTKEY_TRACE_ID = "x-portkey-trace-id"
HEADER_PORTKEY_METADATA = "x-portkey-metadata"
HEADER_PORTKEY_CONFIG = "x-portkey-config"
PORTKEY_PROVIDER_CUSTOM = "custom"

_RETRY_STATUS = frozenset({408, 409, 429, 500, 502, 503, 504})
_RESERVED_BODY_KEYS = frozenset({"temperature", "model", "messages", "stream"})


class IdemcoreError(RuntimeError):
    """Base error raised by idemcore-portkey."""


class IdemcoreConfigError(IdemcoreError):
    """Raised when configuration such as the API key, model, or temperature is invalid."""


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
class PortkeyChatResult:
    """Result of a chat completion recorded in Portkey."""

    content: str
    model: str
    response_id: str | None
    finish_reason: str | None
    usage: dict[str, Any] | None
    receipt: dict[str, Any] | None
    receipt_sha256: str | None
    verification: ReceiptVerificationResult
    raw: dict[str, Any] = field(repr=False)
    metadata: dict[str, Any] = field(default_factory=dict)
    portkey_metadata: dict[str, Any] = field(default_factory=dict)
    feedback: dict[str, Any] = field(default_factory=dict)
    score_value: int | None = None
    payload_path: str | None = None
    log_id: str | None = None
    trace_id: str | None = None
    mode: str = MODE_DIRECT
    recorded: bool = False

    @property
    def properties(self) -> dict[str, Any]:
        """Alias of portkey_metadata."""
        return self.portkey_metadata

    @property
    def attachment_path(self) -> str | None:
        """Alias of payload_path for the optional receipts/<sha256>.json payload."""
        return self.payload_path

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
                    "content": _content_to_text(message.get("content")),
                }
            )
        else:
            raise IdemcoreConfigError(f"Unsupported message entry: {type(message).__name__}")
    if not out:
        raise IdemcoreConfigError("At least one message is required.")
    return out


class _BasePortkeyClient:
    """Shared configuration and request building for the sync and async clients."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        portkey_api_key: str | None = None,
        model: str = DEFAULT_MODEL,
        base_url: str | None = None,
        mode: str | None = None,
        use_proxy: bool = False,
        portkey_gateway_url: str | None = None,
        portkey_config: str | Mapping[str, Any] | None = None,
        trace_id: str | None = None,
        portkey_logger: Any = None,
        metadata: Mapping[str, Any] | None = None,
        public_key: Any = None,
        verify_receipts: bool = True,
        strict_receipts: bool = False,
        attach_receipts: bool = False,
        log_inputs: bool = True,
        log_outputs: bool = True,
        receipt_log_path: str | Path | None = None,
        ledger: ReceiptLedger | None = None,
        timeout: float = DEFAULT_TIMEOUT,
        max_retries: int = DEFAULT_MAX_RETRIES,
        transport: Any = None,
        system_prompt: str | None = None,
    ) -> None:
        resolved_key = api_key if api_key is not None else os.environ.get(IDEMCORE_ENV_KEY, "")
        if not resolved_key or not resolved_key.strip():
            raise IdemcoreConfigError(
                f"Idemcore API key is required. Pass api_key=... or set {IDEMCORE_ENV_KEY}."
            )
        self._api_key = resolved_key.strip()
        resolved_pk = (
            portkey_api_key if portkey_api_key is not None else os.environ.get(PORTKEY_ENV_KEY, "")
        )
        self._portkey_api_key = (resolved_pk or "").strip()

        if model not in SUPPORTED_MODELS:
            supported = ", ".join(SUPPORTED_MODELS)
            raise IdemcoreConfigError(
                f"Unsupported model {model!r}. Supported models: {supported}."
            )
        self.model = model

        resolved_base = (
            base_url
            if base_url is not None
            else os.environ.get(IDEMCORE_ENV_BASE_URL, DEFAULT_BASE_URL)
        )
        self.base_url = resolved_base.rstrip("/")

        if mode is None:
            mode = MODE_PROXY if (use_proxy or portkey_gateway_url) else MODE_DIRECT
        mode = str(mode).strip().lower()
        if mode not in SUPPORTED_MODES:
            raise IdemcoreConfigError(
                f"Unsupported mode {mode!r}. Supported modes: {', '.join(SUPPORTED_MODES)}."
            )
        self.mode = mode
        self.portkey_gateway_url = (portkey_gateway_url or DEFAULT_PORTKEY_GATEWAY_URL).rstrip("/")
        self.portkey_config = portkey_config
        self.trace_id = trace_id

        if self.mode == MODE_PROXY:
            if not self._portkey_api_key:
                raise IdemcoreConfigError(
                    f"Portkey API key is required in proxy mode. Pass portkey_api_key=... "
                    f"or set {PORTKEY_ENV_KEY}."
                )
            self.endpoint = f"{self.portkey_gateway_url}/chat/completions"
        else:
            self.endpoint = f"{self.base_url}/chat/completions"

        self.timeout = float(timeout)
        self.transport = transport
        self._explicit_logger = portkey_logger is not None
        if portkey_logger is not None:
            self.portkey_logger: Any = portkey_logger
        elif self.mode == MODE_DIRECT and self._portkey_api_key:
            self.portkey_logger = self._make_feedback_client()
        else:
            self.portkey_logger = FallbackPortkeyLogger()

        cleaned = (
            sanitize_metadata(dict(metadata), scrub=secrets_scrubber(self._secrets()))
            if metadata
            else {}
        )
        self._default_metadata: dict[str, Any] = cleaned if isinstance(cleaned, dict) else {}

        self.public_key = public_key
        self.verify_receipts = bool(verify_receipts)
        self.strict_receipts = bool(strict_receipts)
        self.attach_receipts = bool(attach_receipts)
        self.log_inputs = bool(log_inputs)
        self.log_outputs = bool(log_outputs)
        self.receipt_log_path = Path(receipt_log_path) if receipt_log_path is not None else None
        self._ledger = ledger if ledger is not None else ReceiptLedger()
        self.max_retries = max(0, int(max_retries))
        self.system_prompt = system_prompt
        self._log_lock = threading.Lock()
        self._record_lock = threading.RLock()

    def _make_feedback_client(self) -> PortkeyFeedbackClient:
        return PortkeyFeedbackClient(
            self._portkey_api_key,
            gateway_url=self.portkey_gateway_url,
            transport=self.transport,
            timeout=self.timeout,
        )

    # ------------------------------------------------------------- ledger
    @property
    def ledger(self) -> ReceiptLedger:
        return self._ledger

    @property
    def last_receipt(self) -> dict[str, Any] | None:
        return self._ledger.last_receipt

    @property
    def receipts(self) -> list[dict[str, Any]]:
        return self._ledger.receipts

    def clear_receipts(self) -> None:
        self._ledger.clear_receipts()

    # ------------------------------------------------------------ headers
    def _secrets(self) -> list[str]:
        """Return the configured API keys so they can be scrubbed from recorded data."""
        return [s for s in (self._api_key, self._portkey_api_key) if s]

    def build_proxy_headers(
        self,
        metadata: Mapping[str, Any] | None = None,
        *,
        trace_id: str | None = None,
        portkey_config: str | Mapping[str, Any] | None = None,
    ) -> dict[str, str]:
        """Build the Portkey gateway headers for proxy mode."""
        merged: dict[str, Any] = dict(self._default_metadata)
        if metadata:
            merged.update(metadata)
        merged["idemcore.temperature"] = DETERMINISTIC_TEMPERATURE
        headers = {
            HEADER_PORTKEY_API_KEY: self._portkey_api_key,
            HEADER_PORTKEY_PROVIDER: PORTKEY_PROVIDER_CUSTOM,
            HEADER_PORTKEY_CUSTOM_HOST: self.base_url,
            HEADER_PORTKEY_TRACE_ID: trace_id or new_trace_id(),
            HEADER_PORTKEY_METADATA: metadata_header_value(merged, secrets=self._secrets()),
        }
        config = portkey_config if portkey_config is not None else self.portkey_config
        if config is not None:
            if isinstance(config, Mapping):
                cleaned = sanitize_metadata(dict(config), scrub=secrets_scrubber(self._secrets()))
                text = json.dumps(cleaned, sort_keys=True, separators=(",", ":"))
            else:
                text = str(config)
                for secret in self._secrets():
                    text = text.replace(secret, "[redacted]")
            headers[HEADER_PORTKEY_CONFIG] = text
        return headers

    def _headers(
        self,
        metadata: Mapping[str, Any] | None = None,
        *,
        trace_id: str | None = None,
        portkey_config: str | Mapping[str, Any] | None = None,
    ) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "User-Agent": f"idemcore-portkey/{PACKAGE_VERSION}",
        }
        if self.mode == MODE_PROXY:
            headers.update(
                self.build_proxy_headers(metadata, trace_id=trace_id, portkey_config=portkey_config)
            )
        return headers

    @staticmethod
    def _retry_delay(attempt: int) -> float:
        return float(min(0.25 * (2**attempt), 2.0))

    def build_payload(
        self,
        messages: str | Mapping[str, Any] | Sequence[Any],
        *,
        model: str | None = None,
        stop: str | Sequence[str] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        extra_body: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Build a deterministic chat completion payload with temperature=0.0 enforced."""
        chosen_model = model if model is not None else self.model
        if chosen_model not in SUPPORTED_MODELS:
            supported = ", ".join(SUPPORTED_MODELS)
            raise IdemcoreConfigError(
                f"Unsupported model {chosen_model!r}. Supported models: {supported}."
            )

        if temperature is not None and float(temperature) != DETERMINISTIC_TEMPERATURE:
            raise IdemcoreConfigError(
                "Idemcore requires deterministic decoding with temperature=0.0."
            )

        payload: dict[str, Any] = {
            "model": chosen_model,
            "messages": _normalize_messages(messages, self.system_prompt),
            "temperature": DETERMINISTIC_TEMPERATURE,
            "stream": False,
        }
        if stop is not None:
            payload["stop"] = list(stop) if not isinstance(stop, str) else stop
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if extra_body:
            for key, value in extra_body.items():
                if key in _RESERVED_BODY_KEYS:
                    if key == "temperature" and float(value) != DETERMINISTIC_TEMPERATURE:
                        raise IdemcoreConfigError(
                            "Idemcore requires deterministic decoding with temperature=0.0."
                        )
                    continue
                payload[key] = value
        return payload

    def _parse(
        self, response: HttpResponse
    ) -> tuple[dict[str, Any], dict[str, Any] | None, str | None, str | None]:
        if response.status_code >= 400:
            detail = response.text[:400].strip()
            for secret in self._secrets():
                detail = detail.replace(secret, "[redacted]")
            raise IdemcoreAPIError(
                f"Idemcore API error ({response.status_code}): {detail}",
                status_code=response.status_code,
            )
        try:
            data = response.json()
        except ValueError as exc:
            raise IdemcoreAPIError(f"Idemcore API returned invalid JSON: {exc}") from exc
        if not isinstance(data, dict):
            raise IdemcoreAPIError("Idemcore API returned a non-object JSON payload.")
        receipt, digest = extract_receipt(data, dict(response.headers))
        trace = response.header(HEADER_PORTKEY_TRACE_ID)
        return data, receipt, digest, (trace.strip() if trace and trace.strip() else None)

    def _append_receipt_log(
        self,
        receipt: Mapping[str, Any],
        *,
        digest: str | None,
        response_id: str | None,
        model: str | None,
    ) -> None:
        if self.receipt_log_path is None:
            return
        record = {
            "receipt": dict(receipt),
            "receipt_sha256": digest or compute_receipt_sha256(receipt),
            "response_id": response_id,
            "model": model,
        }
        line = json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        with self._log_lock:
            self.receipt_log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.receipt_log_path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")

    def _prepare_record(
        self,
        data: dict[str, Any],
        receipt: dict[str, Any] | None,
        digest: str | None,
        *,
        requested_model: str,
        call_metadata: Mapping[str, Any] | None,
    ) -> dict[str, Any]:
        choices = data.get("choices") or []
        top_choice = choices[0] if isinstance(choices, list) and choices else {}
        message = top_choice.get("message") if isinstance(top_choice, Mapping) else {}
        content = _content_to_text(message.get("content") if isinstance(message, Mapping) else None)
        finish_reason = top_choice.get("finish_reason") if isinstance(top_choice, Mapping) else None
        response_id = data.get("id") if isinstance(data.get("id"), str) else None
        model = str(data.get("model") or requested_model)
        usage = dict(data["usage"]) if isinstance(data.get("usage"), Mapping) else None

        if receipt is not None:
            entry = self._ledger.record(
                receipt,
                receipt_sha256=digest,
                response_id=response_id,
                model=model,
            )
            digest = entry.receipt_sha256
            self._append_receipt_log(receipt, digest=digest, response_id=response_id, model=model)

        merged: dict[str, Any] = dict(self._default_metadata)
        if call_metadata:
            merged.update(call_metadata)
        merged["idemcore.temperature"] = DETERMINISTIC_TEMPERATURE
        merged["idemcore.mode"] = self.mode
        return {
            "content": content,
            "finish_reason": finish_reason,
            "response_id": response_id,
            "model": model,
            "usage": usage,
            "digest": digest,
            "extra": merged,
        }

    def _build(
        self,
        receipt: dict[str, Any] | None,
        info: dict[str, Any],
        *,
        trace_id: str | None,
        messages_in: Any,
    ) -> PortkeyRecordResult:
        return build_record(
            receipt,
            receipt_sha256=info["digest"],
            public_key=self.public_key,
            verify=self.verify_receipts,
            inputs=messages_in if self.log_inputs else None,
            outputs=info["content"] if self.log_outputs else None,
            model=info["model"],
            response_id=info["response_id"],
            trace_id=trace_id,
            attach_receipt=self.attach_receipts,
            extra_metadata=info["extra"],
            secrets=self._secrets(),
        )

    def _result(
        self,
        data: dict[str, Any],
        receipt: dict[str, Any] | None,
        trace_id: str | None,
        info: dict[str, Any],
        rec: PortkeyRecordResult,
    ) -> PortkeyChatResult:
        if self.strict_receipts and not rec.verification.valid:
            raise IdemcoreReceiptError(
                f"Idemcore receipt verification failed: {rec.verification.reason}",
                verification=rec.verification,
            )
        return PortkeyChatResult(
            content=info["content"],
            model=info["model"],
            response_id=info["response_id"],
            finish_reason=info["finish_reason"],
            usage=info["usage"],
            receipt=receipt,
            receipt_sha256=info["digest"],
            verification=rec.verification,
            raw=data,
            metadata=rec.metadata,
            portkey_metadata=rec.portkey_metadata,
            feedback=rec.feedback,
            score_value=rec.score_value,
            payload_path=rec.payload_path,
            log_id=rec.log_id,
            trace_id=trace_id,
            mode=self.mode,
            recorded=rec.recorded,
        )

    def _record_kwargs(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        kwargs.setdefault("public_key", self.public_key)
        kwargs.setdefault("attach_receipt", self.attach_receipts)
        kwargs.setdefault("secrets", self._secrets())
        return kwargs

    def __repr__(self) -> str:
        return f"{type(self).__name__}(model={self.model!r}, mode={self.mode!r})"


class IdemcorePortkeyClient(_BasePortkeyClient):
    """Synchronous Idemcore chat client with Portkey gateway routing and receipts.

    Modes:
    - "direct" (default): requests go straight to the Idemcore API and the
      receipt metadata and feedback are written after the call through
      record_receipt_in_portkey (manual feedback and log recording).
    - "proxy": requests go through the Portkey gateway with x-portkey-api-key,
      x-portkey-provider: custom, x-portkey-custom-host, x-portkey-trace-id,
      x-portkey-metadata, and optional x-portkey-config headers. A post-call
      record correlated by the trace id is written when a logging target is set.

    HTTP uses the Python standard library (urllib.request) or an injected
    transport callable with the signature
    (method, url, headers, body, timeout) -> HttpResponse or (status, headers, body).
    """

    def _send(self, url: str, headers: Mapping[str, str], body: bytes) -> HttpResponse:
        send = self.transport or urllib_transport
        attempt = 0
        while True:
            try:
                response = coerce_response(send("POST", url, headers, body, self.timeout))
            except (TransportError, OSError) as exc:
                if attempt < self.max_retries:
                    time.sleep(self._retry_delay(attempt))
                    attempt += 1
                    continue
                raise IdemcoreAPIError(
                    f"Idemcore API request failed: {type(exc).__name__}"
                ) from exc
            if response.status_code in _RETRY_STATUS and attempt < self.max_retries:
                time.sleep(self._retry_delay(attempt))
                attempt += 1
                continue
            return response

    def chat(
        self,
        messages: str | Mapping[str, Any] | Sequence[Any],
        *,
        model: str | None = None,
        stop: str | Sequence[str] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        extra_body: Mapping[str, Any] | None = None,
        metadata: Mapping[str, Any] | None = None,
        trace_id: str | None = None,
        portkey_config: str | Mapping[str, Any] | None = None,
    ) -> PortkeyChatResult:
        """Send a synchronous chat completion request and record it in Portkey."""
        payload = self.build_payload(
            messages,
            model=model,
            stop=stop,
            max_tokens=max_tokens,
            temperature=temperature,
            extra_body=extra_body,
        )
        headers = self._headers(
            metadata,
            trace_id=trace_id if trace_id is not None else self.trace_id,
            portkey_config=portkey_config,
        )
        response = self._send(self.endpoint, headers, encode_json(payload))
        data, receipt, digest, response_trace = self._parse(response)
        chosen_trace = response_trace or headers.get(HEADER_PORTKEY_TRACE_ID) or trace_id
        info = self._prepare_record(
            data, receipt, digest, requested_model=payload["model"], call_metadata=metadata
        )
        with self._record_lock:
            rec = self._build(receipt, info, trace_id=chosen_trace, messages_in=payload["messages"])
            deliver_record(rec, self.portkey_logger)
        return self._result(data, receipt, chosen_trace, info, rec)

    def record_receipt(
        self,
        receipt: Mapping[str, Any] | None,
        *,
        trace_id: str | None = None,
        target: Any = None,
        **kwargs: Any,
    ) -> PortkeyRecordResult:
        """Record a receipt post-call on the configured (or given) Portkey target."""
        from .recording import record_receipt_in_portkey

        chosen = target if target is not None else self.portkey_logger
        return record_receipt_in_portkey(
            chosen,
            receipt,
            trace_id=trace_id,
            strict_receipts=kwargs.pop("strict_receipts", self.strict_receipts),
            **self._record_kwargs(kwargs),
        )

    def close(self) -> None:
        """No persistent connections are held; provided for API symmetry."""

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class AsyncIdemcorePortkeyClient(_BasePortkeyClient):
    """Asynchronous Idemcore chat client with Portkey gateway routing and receipts.

    chat() and achat() are equivalent. Requests run the standard-library
    transport in asyncio.to_thread unless an async transport callable is
    injected with the signature (method, url, headers, body, timeout).
    """

    def __init__(self, *, async_transport: Any = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.async_transport = async_transport
        if isinstance(self.portkey_logger, PortkeyFeedbackClient) and not self._explicit_logger:
            self.portkey_logger = AsyncPortkeyFeedbackClient(
                self._portkey_api_key,
                gateway_url=self.portkey_gateway_url,
                transport=self.transport,
                async_transport=async_transport,
                timeout=self.timeout,
            )

    async def _send(self, url: str, headers: Mapping[str, str], body: bytes) -> HttpResponse:
        attempt = 0
        while True:
            try:
                if self.async_transport is not None:
                    result = self.async_transport("POST", url, headers, body, self.timeout)
                    if inspect.isawaitable(result):
                        result = await result
                    response = coerce_response(result)
                else:
                    send = self.transport or urllib_transport
                    response = coerce_response(
                        await asyncio.to_thread(send, "POST", url, headers, body, self.timeout)
                    )
            except (TransportError, OSError) as exc:
                if attempt < self.max_retries:
                    await asyncio.sleep(self._retry_delay(attempt))
                    attempt += 1
                    continue
                raise IdemcoreAPIError(
                    f"Idemcore API request failed: {type(exc).__name__}"
                ) from exc
            if response.status_code in _RETRY_STATUS and attempt < self.max_retries:
                await asyncio.sleep(self._retry_delay(attempt))
                attempt += 1
                continue
            return response

    async def chat(
        self,
        messages: str | Mapping[str, Any] | Sequence[Any],
        *,
        model: str | None = None,
        stop: str | Sequence[str] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        extra_body: Mapping[str, Any] | None = None,
        metadata: Mapping[str, Any] | None = None,
        trace_id: str | None = None,
        portkey_config: str | Mapping[str, Any] | None = None,
    ) -> PortkeyChatResult:
        """Send an asynchronous chat completion request and record it in Portkey."""
        payload = self.build_payload(
            messages,
            model=model,
            stop=stop,
            max_tokens=max_tokens,
            temperature=temperature,
            extra_body=extra_body,
        )
        headers = self._headers(
            metadata,
            trace_id=trace_id if trace_id is not None else self.trace_id,
            portkey_config=portkey_config,
        )
        response = await self._send(self.endpoint, headers, encode_json(payload))
        data, receipt, digest, response_trace = self._parse(response)
        chosen_trace = response_trace or headers.get(HEADER_PORTKEY_TRACE_ID) or trace_id
        info = await asyncio.to_thread(
            self._prepare_record,
            data,
            receipt,
            digest,
            requested_model=payload["model"],
            call_metadata=metadata,
        )
        rec = await asyncio.to_thread(
            self._build, receipt, info, trace_id=chosen_trace, messages_in=payload["messages"]
        )
        if isinstance(self.portkey_logger, PortkeyFeedbackClient):
            rec.target = self.portkey_logger
            rec.target_kind = "http"
            rec.recorded = bool(await self.portkey_logger.alog(rec.entry))
            rec.payload_written = rec.recorded and rec.payload_path is not None
        else:
            deliver_record(rec, self.portkey_logger)
        return self._result(data, receipt, chosen_trace, info, rec)

    achat = chat

    async def record_receipt(
        self,
        receipt: Mapping[str, Any] | None,
        *,
        trace_id: str | None = None,
        target: Any = None,
        **kwargs: Any,
    ) -> PortkeyRecordResult:
        """Record a receipt post-call on the configured (or given) Portkey target."""
        chosen = target if target is not None else self.portkey_logger
        return await arecord_receipt_in_portkey(
            chosen,
            receipt,
            trace_id=trace_id,
            strict_receipts=kwargs.pop("strict_receipts", self.strict_receipts),
            **self._record_kwargs(kwargs),
        )

    async def aclose(self) -> None:
        """No persistent connections are held; provided for API symmetry."""

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()


__all__ = [
    "DEFAULT_BASE_URL",
    "DEFAULT_MODEL",
    "DEFAULT_PORTKEY_GATEWAY_URL",
    "DETERMINISTIC_TEMPERATURE",
    "IDEMCORE_ENV_BASE_URL",
    "IDEMCORE_ENV_KEY",
    "MODE_DIRECT",
    "MODE_PROXY",
    "PORTKEY_ENV_KEY",
    "SUPPORTED_MODELS",
    "SUPPORTED_MODES",
    "AsyncIdemcorePortkeyClient",
    "IdemcoreAPIError",
    "IdemcoreConfigError",
    "IdemcoreError",
    "IdemcorePortkeyClient",
    "IdemcoreReceiptError",
    "PortkeyChatResult",
]
