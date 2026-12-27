"""Idemcore Mirascope-style clients with signed receipt verification.

HTTP uses the Python standard library (urllib.request); async calls run the
same transport in asyncio.to_thread unless an async transport is injected.
"""

from __future__ import annotations

import asyncio
import copy
import dataclasses
import inspect
import json
import os
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Generic, Self, TypeVar

from ._http import (
    HttpResponse,
    TransportError,
    coerce_response,
    encode_json,
    urllib_transport,
)
from .receipts import (
    ReceiptLedger,
    ReceiptVerificationResult,
    compute_receipt_sha256,
    extract_receipt,
    verify_receipt,
)
from .redaction import (
    canonical_payload_path,
    payload_receipt,
    receipt_metadata,
    sanitize_metadata,
    secrets_scrubber,
)
from .structured import IdemcoreStructuredOutputError, parse_structured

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
PACKAGE_VERSION = "0.1.0"

_RETRY_STATUS = frozenset({408, 409, 429, 500, 502, 503, 504})
_RESERVED_BODY_KEYS = frozenset({"temperature", "model", "messages", "stream"})

T = TypeVar("T")


class IdemcoreError(RuntimeError):
    """Base error raised by idemcore-mirascope."""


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
class ChatResult:
    """Result of one Idemcore chat completion with its receipt proof."""

    content: str
    model: str
    response_id: str | None
    finish_reason: str | None
    usage: dict[str, Any] | None
    receipt: dict[str, Any] | None = field(repr=False)
    receipt_sha256: str | None
    verification: ReceiptVerificationResult
    raw: dict[str, Any] = field(repr=False)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def verified(self) -> bool:
        """True when the receipt passed offline Ed25519 verification."""
        return bool(self.verification.valid)

    @property
    def receipt_verified(self) -> bool:
        return bool(self.verification.valid)

    @property
    def key_id(self) -> str | None:
        return self.verification.key_id


@dataclass
class IdemcoreCallResponse(Generic[T]):
    """Response of a Mirascope-style Idemcore call with structured output and receipt proof.

    Attributes:
        content: raw assistant text.
        parsed: structured output (dataclass, model, dict, or decoded JSON), if any.
        receipt: signed receipt as returned by Idemcore (kept for offline verification).
        verification: offline verification result.
        receipt_sha256: canonical SHA-256 digest of the receipt.
        raw_response: decoded API response body.
        metadata: redacted idemcore.receipt.* fields.
        redacted_receipt: optional mapping of "receipts/<sha256>.json" to the redacted
            canonical receipt, with the raw signature, embedded public key,
            credentials, and internal fields removed.
    """

    content: str
    parsed: T | None
    receipt: dict[str, Any] | None = field(repr=False)
    verification: ReceiptVerificationResult
    receipt_sha256: str | None
    raw_response: dict[str, Any] = field(repr=False)
    model: str = ""
    response_id: str | None = None
    finish_reason: str | None = None
    usage: dict[str, Any] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    redacted_receipt: dict[str, Any] | None = field(default=None, repr=False)
    response_model: Any = field(default=None, repr=False)

    @property
    def verified(self) -> bool:
        """True when the receipt passed offline Ed25519 verification."""
        return bool(self.verification.valid)

    @property
    def receipt_verified(self) -> bool:
        return bool(self.verification.valid)

    @property
    def key_id(self) -> str | None:
        return self.verification.key_id

    def __str__(self) -> str:
        return self.content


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


def _message_dict(message: Any) -> dict[str, Any]:
    if isinstance(message, str):
        return {"role": "user", "content": message}
    if isinstance(message, Mapping):
        return {
            "role": str(message.get("role") or "user"),
            "content": _content_to_text(message.get("content")),
        }
    role = getattr(message, "role", None)
    if role is not None and hasattr(message, "content"):
        return {"role": str(role), "content": _content_to_text(message.content)}
    raise IdemcoreConfigError(f"Unsupported message entry: {type(message).__name__}")


def normalize_messages(messages: Any, system_prompt: str | None = None) -> list[dict[str, Any]]:
    """Normalize a prompt string, message list, or Messages-like object to chat messages."""
    out: list[dict[str, Any]] = []
    if system_prompt:
        out.append({"role": "system", "content": system_prompt})
    source = messages
    if source is None:
        raise IdemcoreConfigError("A prompt or messages argument is required.")
    if isinstance(source, str):
        out.append({"role": "user", "content": source})
        return out
    if isinstance(source, Mapping):
        out.append(_message_dict(source))
        return out
    nested = getattr(source, "messages", None)
    if nested is not None and not isinstance(source, (list, tuple)):
        source = nested
    elif getattr(source, "role", None) is not None and not isinstance(source, (list, tuple)):
        out.append(_message_dict(source))
        return out
    if not isinstance(source, Sequence):
        try:
            source = list(source)
        except TypeError as exc:
            raise IdemcoreConfigError(
                f"Unsupported prompt type: {type(messages).__name__}"
            ) from exc
    for message in source:
        out.append(_message_dict(message))
    if not out or (len(out) == 1 and out[0]["role"] == "system"):
        raise IdemcoreConfigError("At least one message is required.")
    return out


def _json_default(value: Any) -> Any:
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return dataclasses.asdict(value)
    dump = getattr(value, "model_dump", None)
    if callable(dump):
        return dump()
    return str(value)


class _BaseMirascopeClient:
    """Shared configuration, request building, and receipt handling."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str = DEFAULT_MODEL,
        base_url: str | None = None,
        public_key: Any = None,
        verify_receipts: bool = True,
        strict_receipts: bool = False,
        attach_redacted_receipt: bool = False,
        receipt_log_path: str | Path | None = None,
        ledger: ReceiptLedger | None = None,
        timeout: float = DEFAULT_TIMEOUT,
        max_retries: int = DEFAULT_MAX_RETRIES,
        transport: Any = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        resolved_key = api_key if api_key is not None else os.environ.get(IDEMCORE_ENV_KEY, "")
        if not resolved_key or not resolved_key.strip():
            raise IdemcoreConfigError(
                f"Idemcore API key is required. Pass api_key=... or set {IDEMCORE_ENV_KEY}."
            )
        self._api_key = resolved_key.strip()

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
        self.endpoint = f"{self.base_url}/chat/completions"

        self.timeout = float(timeout)
        self.transport = transport
        self.public_key = public_key
        self.verify_receipts = bool(verify_receipts)
        self.strict_receipts = bool(strict_receipts)
        self.attach_redacted_receipt = bool(attach_redacted_receipt)
        self.receipt_log_path = Path(receipt_log_path) if receipt_log_path is not None else None
        self._ledger = ledger if ledger is not None else ReceiptLedger()
        self.max_retries = max(0, int(max_retries))
        self._log_lock = threading.Lock()
        self._last_result: ChatResult | None = None
        self._last_response: IdemcoreCallResponse[Any] | None = None
        cleaned = (
            sanitize_metadata(dict(metadata), scrub=secrets_scrubber(self._secrets()))
            if metadata
            else {}
        )
        self._default_metadata: dict[str, Any] = cleaned if isinstance(cleaned, dict) else {}

    # ------------------------------------------------------------- state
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

    @property
    def last_result(self) -> ChatResult | None:
        """ChatResult of the most recent completion, if any."""
        return self._last_result

    @property
    def last_response(self) -> IdemcoreCallResponse[Any] | None:
        """IdemcoreCallResponse of the most recent call, if any."""
        return self._last_response

    def _secrets(self) -> list[str]:
        return [self._api_key] if self._api_key else []

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "User-Agent": f"idemcore-mirascope/{PACKAGE_VERSION}",
        }

    @staticmethod
    def _retry_delay(attempt: int) -> float:
        return float(min(0.25 * (2**attempt), 2.0))

    def __repr__(self) -> str:
        return f"{type(self).__name__}(model={self.model!r})"

    def build_payload(
        self,
        messages: Any = None,
        *,
        prompt: Any = None,
        model: str | None = None,
        stop: str | Sequence[str] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        system_prompt: str | None = None,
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
        source = messages if messages is not None else prompt
        payload: dict[str, Any] = {
            "model": chosen_model,
            "messages": normalize_messages(source, system_prompt),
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
    ) -> tuple[dict[str, Any], dict[str, Any] | None, str | None]:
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
        return data, receipt, digest

    def _log_safe_receipt(self, receipt: Mapping[str, Any]) -> dict[str, Any]:
        """Return the receipt copy written to the ledger and JSONL log.

        The Idemcore API key and authorization values are scrubbed if they were
        ever echoed into a receipt. The signature and public key stay so the
        stored receipt can still be verified offline.
        """
        snapshot = copy.deepcopy(dict(receipt))
        scrub = secrets_scrubber(self._secrets())
        if scrub is None:
            return snapshot

        def walk(value: Any) -> Any:
            if isinstance(value, dict):
                return {
                    k: ("[redacted]" if str(k).lower() == "authorization" else walk(v))
                    for k, v in value.items()
                }
            if isinstance(value, list):
                return [walk(v) for v in value]
            if isinstance(value, str):
                return scrub.sub("[redacted]", value)
            return value

        cleaned = walk(snapshot)
        return cleaned if isinstance(cleaned, dict) else snapshot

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
        line = json.dumps(
            record, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=_json_default
        )
        with self._log_lock:
            self.receipt_log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.receipt_log_path.open("a", encoding="utf-8") as handle:
                handle.write(line + chr(10))

    def _finish(
        self,
        data: dict[str, Any],
        receipt: dict[str, Any] | None,
        digest: str | None,
        *,
        requested_model: str,
    ) -> ChatResult:
        choices = data.get("choices") or []
        top_choice = choices[0] if isinstance(choices, list) and choices else {}
        message = top_choice.get("message") if isinstance(top_choice, Mapping) else {}
        content = _content_to_text(message.get("content") if isinstance(message, Mapping) else None)
        finish_reason = top_choice.get("finish_reason") if isinstance(top_choice, Mapping) else None
        response_id = data.get("id") if isinstance(data.get("id"), str) else None
        model = str(data.get("model") or requested_model)
        usage = dict(data["usage"]) if isinstance(data.get("usage"), Mapping) else None

        if receipt is not None:
            stored = self._log_safe_receipt(receipt)
            entry = self._ledger.record(
                stored, receipt_sha256=digest, response_id=response_id, model=model
            )
            digest = entry.receipt_sha256
            self._append_receipt_log(stored, digest=digest, response_id=response_id, model=model)

        verification = verify_receipt(
            receipt, public_key=self.public_key, expected_sha256=digest if receipt else None
        )
        if not self.verify_receipts and receipt is not None:
            verification = ReceiptVerificationResult(
                valid=False,
                reason="verification_skipped",
                receipt_sha256=verification.receipt_sha256,
                key_id=verification.key_id,
            )
        scrub = secrets_scrubber(self._secrets())
        metadata = dict(self._default_metadata)
        metadata.update(receipt_metadata(receipt, verification, receipt_sha256=digest))
        metadata["idemcore.temperature"] = DETERMINISTIC_TEMPERATURE
        cleaned = sanitize_metadata(metadata, scrub=scrub)
        result = ChatResult(
            content=content,
            model=model,
            response_id=response_id,
            finish_reason=finish_reason,
            usage=usage,
            receipt=copy.deepcopy(receipt) if receipt is not None else None,
            receipt_sha256=digest if receipt is not None else None,
            verification=verification,
            raw=data,
            metadata=cleaned if isinstance(cleaned, dict) else metadata,
        )
        self._last_result = result
        if self.strict_receipts and not verification.valid:
            error = IdemcoreReceiptError(
                f"Idemcore receipt verification failed: {verification.reason}",
                verification=verification,
            )
            error.chat_result = result  # type: ignore[attr-defined]
            raise error
        return result

    def _to_call_response(
        self,
        result: ChatResult,
        *,
        response_model: Any = None,
        attach_redacted_receipt: bool | None = None,
    ) -> IdemcoreCallResponse[Any]:
        attach = (
            self.attach_redacted_receipt
            if attach_redacted_receipt is None
            else bool(attach_redacted_receipt)
        )
        parsed: Any = None
        parse_error: IdemcoreStructuredOutputError | None = None
        try:
            parsed = parse_structured(result.content, response_model)
        except IdemcoreStructuredOutputError as exc:
            parse_error = exc

        redacted: dict[str, Any] | None = None
        if attach and result.receipt is not None:
            path = canonical_payload_path(result.receipt_sha256)
            if path is not None:
                cleaned = sanitize_metadata(
                    payload_receipt(result.receipt), scrub=secrets_scrubber(self._secrets())
                )
                redacted = {path: cleaned if isinstance(cleaned, dict) else {}}

        response = IdemcoreCallResponse(
            content=result.content,
            parsed=parsed,
            receipt=result.receipt,
            verification=result.verification,
            receipt_sha256=result.receipt_sha256,
            raw_response=result.raw,
            model=result.model,
            response_id=result.response_id,
            finish_reason=result.finish_reason,
            usage=result.usage,
            metadata=dict(result.metadata),
            redacted_receipt=redacted,
            response_model=response_model,
        )
        self._last_response = response
        if parse_error is not None:
            parse_error.response = response  # type: ignore[attr-defined]
            raise parse_error
        return response


class IdemcoreMirascopeClient(_BaseMirascopeClient):
    """Synchronous Mirascope-style client backed by Idemcore with signed receipts."""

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

    def chat_result(
        self,
        messages: Any = None,
        *,
        prompt: Any = None,
        system_prompt: str | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        """Send a chat completion and return the full ChatResult with receipt proof."""
        payload = self.build_payload(messages, prompt=prompt, system_prompt=system_prompt, **kwargs)
        response = self._send(self.endpoint, self._headers(), encode_json(payload))
        data, receipt, digest = self._parse(response)
        return self._finish(data, receipt, digest, requested_model=payload["model"])

    chat = chat_result

    def call(
        self,
        messages: Any = None,
        *,
        prompt: Any = None,
        response_model: Any = None,
        system_prompt: str | None = None,
        attach_redacted_receipt: bool | None = None,
        **kwargs: Any,
    ) -> IdemcoreCallResponse[Any]:
        """Send a chat completion and return an IdemcoreCallResponse with parsed output."""
        result = self.chat_result(messages, prompt=prompt, system_prompt=system_prompt, **kwargs)
        return self._to_call_response(
            result,
            response_model=response_model,
            attach_redacted_receipt=attach_redacted_receipt,
        )

    def close(self) -> None:
        """No persistent connections are held; provided for API symmetry."""

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class AsyncIdemcoreMirascopeClient(_BaseMirascopeClient):
    """Asynchronous Mirascope-style client backed by Idemcore with signed receipts.

    Requests run the standard-library transport in asyncio.to_thread unless an
    async transport callable is injected.
    """

    def __init__(self, *, async_transport: Any = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.async_transport = async_transport

    async def _send(self, url: str, headers: Mapping[str, str], body: bytes) -> HttpResponse:
        attempt = 0
        while True:
            try:
                if self.async_transport is not None:
                    raw = self.async_transport("POST", url, headers, body, self.timeout)
                    if inspect.isawaitable(raw):
                        raw = await raw
                    response = coerce_response(raw)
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

    async def achat_result(
        self,
        messages: Any = None,
        *,
        prompt: Any = None,
        system_prompt: str | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        """Send an async chat completion and return the full ChatResult."""
        payload = self.build_payload(messages, prompt=prompt, system_prompt=system_prompt, **kwargs)
        response = await self._send(self.endpoint, self._headers(), encode_json(payload))
        data, receipt, digest = self._parse(response)
        return self._finish(data, receipt, digest, requested_model=payload["model"])

    achat = achat_result
    chat_result = achat_result
    chat = achat_result

    async def call(
        self,
        messages: Any = None,
        *,
        prompt: Any = None,
        response_model: Any = None,
        system_prompt: str | None = None,
        attach_redacted_receipt: bool | None = None,
        **kwargs: Any,
    ) -> IdemcoreCallResponse[Any]:
        """Send an async chat completion and return an IdemcoreCallResponse."""
        result = await self.achat_result(
            messages, prompt=prompt, system_prompt=system_prompt, **kwargs
        )
        return self._to_call_response(
            result,
            response_model=response_model,
            attach_redacted_receipt=attach_redacted_receipt,
        )

    acall = call

    async def aclose(self) -> None:
        """No persistent connections are held; provided for API symmetry."""

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()


def create_idemcore_mirascope_client(**kwargs: Any) -> IdemcoreMirascopeClient:
    """Create a synchronous IdemcoreMirascopeClient."""
    return IdemcoreMirascopeClient(**kwargs)


def create_async_idemcore_mirascope_client(**kwargs: Any) -> AsyncIdemcoreMirascopeClient:
    """Create an asynchronous AsyncIdemcoreMirascopeClient."""
    return AsyncIdemcoreMirascopeClient(**kwargs)
