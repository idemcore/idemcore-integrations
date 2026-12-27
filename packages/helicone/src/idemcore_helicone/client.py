"""Idemcore chat client with Helicone gateway / logging and receipt verification."""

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

from ._helicone import (
    DEFAULT_HELICONE_LOG_URL,
    FallbackHeliconeLogger,
    HeliconeLogClient,
)
from .receipts import (
    ReceiptEntry,
    ReceiptLedger,
    ReceiptVerificationResult,
    compute_receipt_sha256,
    extract_receipt,
)
from .recording import (
    HeliconeRecordResult,
    property_header_value,
    property_headers,
    record_receipt_in_helicone,
    sanitize_metadata,
    secrets_scrubber,
)

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://api.idemcore.net/v1"
DEFAULT_HELICONE_PROXY_URL = "https://gateway.helicone.ai/v1"
DEFAULT_MODEL = "qwen3-30b-a3b-fp8"
SUPPORTED_MODELS: tuple[str, ...] = (
    "qwen3-30b-a3b-fp8",
    "qwen3-coder-30b-a3b-fp8",
    "qwen3-vl-30b-a3b-fp8",
)
IDEMCORE_ENV_KEY = "IDEMCORE_API_KEY"
IDEMCORE_ENV_BASE_URL = "IDEMCORE_BASE_URL"
HELICONE_ENV_KEY = "HELICONE_API_KEY"
DETERMINISTIC_TEMPERATURE = 0.0
DEFAULT_TIMEOUT = 120.0
DEFAULT_MAX_RETRIES = 2
PACKAGE_VERSION = "0.1.0"

MODE_DIRECT = "direct"
MODE_PROXY = "proxy"
SUPPORTED_MODES: tuple[str, ...] = (MODE_DIRECT, MODE_PROXY)

HEADER_HELICONE_AUTH = "Helicone-Auth"
HEADER_HELICONE_TARGET_URL = "Helicone-Target-Url"
HEADER_HELICONE_USER_ID = "Helicone-User-Id"
HEADER_HELICONE_SESSION_ID = "Helicone-Session-Id"
HEADER_HELICONE_ID = "helicone-id"

_RETRY_STATUS = frozenset({408, 409, 429, 500, 502, 503, 504})
_RESERVED_BODY_KEYS = frozenset({"temperature", "model", "messages", "stream"})


class IdemcoreError(RuntimeError):
    """Base error raised by idemcore-helicone."""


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
class HeliconeChatResult:
    """Result of a chat completion logged to Helicone."""

    content: str
    model: str
    response_id: str | None
    finish_reason: str | None
    usage: dict[str, Any] | None
    receipt: dict[str, Any] | None
    receipt_sha256: str | None
    verification: ReceiptVerificationResult
    raw: dict[str, Any] = field(repr=False)
    properties: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    scores: dict[str, float] = field(default_factory=dict)
    score_value: float | None = None
    payload_path: str | None = None
    log_id: str | None = None
    helicone_id: str | None = None
    mode: str = MODE_DIRECT
    logged: bool = False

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


class IdemcoreHeliconeClient:
    """Sync and async Idemcore chat client with Helicone logging and receipt verification.

    Modes:
    - "direct" (default): requests go straight to the Idemcore API and the
      receipt properties and score are written after the call through
      record_receipt_in_helicone (manual / async logging).
    - "proxy": requests go through the Helicone gateway with Helicone-Auth,
      Helicone-Target-Url, Helicone-Property-* and optional Helicone-User-Id /
      Helicone-Session-Id headers. A post-call log entry correlated by the
      Helicone-Id response header is written when a logging target is set.
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        helicone_api_key: str | None = None,
        model: str = DEFAULT_MODEL,
        base_url: str | None = None,
        mode: str | None = None,
        use_proxy: bool = False,
        helicone_proxy_url: str | None = None,
        helicone_log_url: str | None = None,
        helicone_logger: Any = None,
        properties: Mapping[str, Any] | None = None,
        user_id: str | None = None,
        session_id: str | None = None,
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
        http_client: httpx.Client | None = None,
        async_http_client: httpx.AsyncClient | None = None,
        system_prompt: str | None = None,
    ) -> None:
        resolved_key = api_key if api_key is not None else os.environ.get(IDEMCORE_ENV_KEY, "")
        if not resolved_key or not resolved_key.strip():
            raise IdemcoreConfigError(
                f"Idemcore API key is required. Pass api_key=... or set {IDEMCORE_ENV_KEY}."
            )
        self._api_key = resolved_key.strip()
        resolved_hk = (
            helicone_api_key
            if helicone_api_key is not None
            else os.environ.get(HELICONE_ENV_KEY, "")
        )
        self._helicone_api_key = (resolved_hk or "").strip()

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
            mode = MODE_PROXY if (use_proxy or helicone_proxy_url) else MODE_DIRECT
        mode = str(mode).strip().lower()
        if mode not in SUPPORTED_MODES:
            raise IdemcoreConfigError(
                f"Unsupported mode {mode!r}. Supported modes: {', '.join(SUPPORTED_MODES)}."
            )
        self.mode = mode
        self.helicone_proxy_url = (helicone_proxy_url or DEFAULT_HELICONE_PROXY_URL).rstrip("/")
        self.helicone_log_url = helicone_log_url

        if self.mode == MODE_PROXY:
            if not self._helicone_api_key:
                raise IdemcoreConfigError(
                    f"Helicone API key is required in proxy mode. Pass helicone_api_key=... "
                    f"or set {HELICONE_ENV_KEY}."
                )
            self.endpoint = f"{self.helicone_proxy_url}/chat/completions"
        else:
            self.endpoint = f"{self.base_url}/chat/completions"

        self._explicit_logger = helicone_logger is not None
        if helicone_logger is not None:
            self.helicone_logger: Any = helicone_logger
        elif helicone_log_url is not None or (self.mode == MODE_DIRECT and self._helicone_api_key):
            self.helicone_logger = HeliconeLogClient(
                self._helicone_api_key,
                log_url=helicone_log_url or DEFAULT_HELICONE_LOG_URL,
            )
        else:
            self.helicone_logger = FallbackHeliconeLogger()

        cleaned = (
            sanitize_metadata(dict(properties), scrub=secrets_scrubber(self._secrets()))
            if properties
            else {}
        )
        self._default_properties: dict[str, Any] = cleaned if isinstance(cleaned, dict) else {}
        self.user_id = user_id
        self.session_id = session_id

        self.public_key = public_key
        self.verify_receipts = bool(verify_receipts)
        self.strict_receipts = bool(strict_receipts)
        self.attach_receipts = bool(attach_receipts)
        self.log_inputs = bool(log_inputs)
        self.log_outputs = bool(log_outputs)
        self.receipt_log_path = Path(receipt_log_path) if receipt_log_path is not None else None
        self._ledger = ledger if ledger is not None else ReceiptLedger()
        self.timeout = float(timeout)
        self.max_retries = max(0, int(max_retries))
        self.system_prompt = system_prompt

        self._http_client = http_client
        self._owns_http_client = http_client is None
        self._async_http_client = async_http_client
        self._owns_async_http_client = async_http_client is None

        self._record_lock = threading.Lock()
        self._log_lock = threading.Lock()

    # ------------------------------------------------------------- lifecycle
    def get_sync_client(self) -> httpx.Client:
        if self._http_client is None:
            self._http_client = httpx.Client(timeout=self.timeout)
            self._owns_http_client = True
        return self._http_client

    def get_async_client(self) -> httpx.AsyncClient:
        if self._async_http_client is None:
            self._async_http_client = httpx.AsyncClient(timeout=self.timeout)
            self._owns_async_http_client = True
        return self._async_http_client

    def close(self) -> None:
        """Close the owned synchronous HTTP client."""
        if self._http_client is not None and self._owns_http_client:
            self._http_client.close()
            self._http_client = None

    async def aclose(self) -> None:
        """Close the owned asynchronous HTTP client."""
        if self._async_http_client is not None and self._owns_async_http_client:
            await self._async_http_client.aclose()
            self._async_http_client = None

    def __enter__(self) -> IdemcoreHeliconeClient:  # noqa: PYI034
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    async def __aenter__(self) -> IdemcoreHeliconeClient:  # noqa: PYI034
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    def __repr__(self) -> str:
        return f"IdemcoreHeliconeClient(model={self.model!r}, mode={self.mode!r})"

    # -------------------------------------------------------------- ledger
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

    @property
    def receipt_entries(self) -> list[ReceiptEntry]:
        return self._ledger.receipt_entries

    def clear_receipts(self) -> None:
        self._ledger.clear_receipts()

    # ------------------------------------------------------------- request
    def build_proxy_headers(
        self,
        properties: Mapping[str, Any] | None = None,
        *,
        user_id: str | None = None,
        session_id: str | None = None,
    ) -> dict[str, str]:
        """Build the Helicone proxy headers (without returning secrets elsewhere)."""
        headers = {
            HEADER_HELICONE_AUTH: f"Bearer {self._helicone_api_key}",
            HEADER_HELICONE_TARGET_URL: self.base_url,
        }
        merged: dict[str, Any] = dict(self._default_properties)
        if properties:
            merged.update(properties)
        secrets = self._secrets()
        headers.update(property_headers(merged, secrets=secrets))
        uid = user_id if user_id is not None else self.user_id
        sid = session_id if session_id is not None else self.session_id
        if uid:
            headers[HEADER_HELICONE_USER_ID] = property_header_value(uid, secrets=secrets)
        if sid:
            headers[HEADER_HELICONE_SESSION_ID] = property_header_value(sid, secrets=secrets)
        return headers

    def _secrets(self) -> list[str]:
        """Return the configured API keys so they can be scrubbed from logged data."""
        return [s for s in (self._api_key, self._helicone_api_key) if s]

    def _headers(
        self,
        properties: Mapping[str, Any] | None = None,
        *,
        user_id: str | None = None,
        session_id: str | None = None,
    ) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "User-Agent": f"idemcore-helicone/{PACKAGE_VERSION}",
        }
        if self.mode == MODE_PROXY:
            headers.update(
                self.build_proxy_headers(properties, user_id=user_id, session_id=session_id)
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
        self, response: httpx.Response
    ) -> tuple[dict[str, Any], dict[str, Any] | None, str | None, str | None]:
        if response.status_code >= 400:
            detail = response.text[:400].strip()
            for secret in (self._api_key, self._helicone_api_key):
                if secret:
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
        helicone_id = response.headers.get(HEADER_HELICONE_ID)
        return data, receipt, digest, (helicone_id.strip() if helicone_id else None)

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
        call_properties: Mapping[str, Any] | None,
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

        merged: dict[str, Any] = dict(self._default_properties)
        if call_properties:
            merged.update(call_properties)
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

    def _record(
        self,
        receipt: dict[str, Any] | None,
        info: dict[str, Any],
        *,
        helicone_id: str | None,
        messages_in: Any,
        target: Any,
    ) -> HeliconeRecordResult:
        with self._record_lock:
            return record_receipt_in_helicone(
                target,
                receipt,
                receipt_sha256=info["digest"],
                public_key=self.public_key,
                verify=self.verify_receipts,
                inputs=messages_in if self.log_inputs else None,
                outputs=info["content"] if self.log_outputs else None,
                model=info["model"],
                response_id=info["response_id"],
                helicone_id=helicone_id,
                attach_receipt=self.attach_receipts,
                extra_metadata=info["extra"],
                secrets=self._secrets(),
            )

    def _result(
        self,
        data: dict[str, Any],
        receipt: dict[str, Any] | None,
        helicone_id: str | None,
        info: dict[str, Any],
        rec: HeliconeRecordResult,
    ) -> HeliconeChatResult:
        if self.strict_receipts and not rec.verification.valid:
            raise IdemcoreReceiptError(
                f"Idemcore receipt verification failed: {rec.verification.reason}",
                verification=rec.verification,
            )
        return HeliconeChatResult(
            content=info["content"],
            model=info["model"],
            response_id=info["response_id"],
            finish_reason=info["finish_reason"],
            usage=info["usage"],
            receipt=receipt,
            receipt_sha256=info["digest"],
            verification=rec.verification,
            raw=data,
            properties=rec.properties,
            metadata=rec.metadata,
            scores=rec.scores,
            score_value=rec.score_value,
            payload_path=rec.payload_path,
            log_id=rec.log_id,
            helicone_id=helicone_id,
            mode=self.mode,
            logged=rec.recorded,
        )

    # -------------------------------------------------------------- chat
    def chat(
        self,
        messages: str | Mapping[str, Any] | Sequence[Any],
        *,
        model: str | None = None,
        stop: str | Sequence[str] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        extra_body: Mapping[str, Any] | None = None,
        properties: Mapping[str, Any] | None = None,
        user_id: str | None = None,
        session_id: str | None = None,
    ) -> HeliconeChatResult:
        """Send a synchronous chat completion request and log it to Helicone."""
        payload = self.build_payload(
            messages,
            model=model,
            stop=stop,
            max_tokens=max_tokens,
            temperature=temperature,
            extra_body=extra_body,
        )
        headers = self._headers(properties, user_id=user_id, session_id=session_id)
        client = self.get_sync_client()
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

        data, receipt, digest, helicone_id = self._parse(response)
        info = self._prepare_record(
            data, receipt, digest, requested_model=payload["model"], call_properties=properties
        )
        rec = self._record(
            receipt,
            info,
            helicone_id=helicone_id,
            messages_in=payload["messages"],
            target=self.helicone_logger,
        )
        return self._result(data, receipt, helicone_id, info, rec)

    async def achat(
        self,
        messages: str | Mapping[str, Any] | Sequence[Any],
        *,
        model: str | None = None,
        stop: str | Sequence[str] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        extra_body: Mapping[str, Any] | None = None,
        properties: Mapping[str, Any] | None = None,
        user_id: str | None = None,
        session_id: str | None = None,
    ) -> HeliconeChatResult:
        """Send an asynchronous chat completion request and log it to Helicone."""
        payload = self.build_payload(
            messages,
            model=model,
            stop=stop,
            max_tokens=max_tokens,
            temperature=temperature,
            extra_body=extra_body,
        )
        headers = self._headers(properties, user_id=user_id, session_id=session_id)
        client = self.get_async_client()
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

        data, receipt, digest, helicone_id = self._parse(response)
        info = self._prepare_record(
            data, receipt, digest, requested_model=payload["model"], call_properties=properties
        )
        target = self.helicone_logger
        if isinstance(target, HeliconeLogClient):
            # Record through the async HTTP path so the event loop is not blocked.
            rec = self._record(
                receipt,
                info,
                helicone_id=helicone_id,
                messages_in=payload["messages"],
                target=None,
            )
            with self._record_lock:
                rec.recorded = await target.alog(rec.entry)
            rec.target = target
            rec.target_kind = "http"
            rec.payload_written = rec.recorded and rec.payload_path is not None
        else:
            rec = self._record(
                receipt,
                info,
                helicone_id=helicone_id,
                messages_in=payload["messages"],
                target=target,
            )
        return self._result(data, receipt, helicone_id, info, rec)

    def record_receipt(
        self,
        receipt: Mapping[str, Any] | None,
        *,
        helicone_id: str | None = None,
        target: Any = None,
        **kwargs: Any,
    ) -> HeliconeRecordResult:
        """Record a receipt post-call on the configured (or given) Helicone logging target."""
        chosen = target if target is not None else self.helicone_logger
        if chosen is None:
            chosen = FallbackHeliconeLogger()
        return record_receipt_in_helicone(
            chosen,
            receipt,
            public_key=kwargs.pop("public_key", self.public_key),
            helicone_id=helicone_id,
            attach_receipt=kwargs.pop("attach_receipt", self.attach_receipts),
            strict_receipts=kwargs.pop("strict_receipts", self.strict_receipts),
            secrets=kwargs.pop("secrets", self._secrets()),
            **kwargs,
        )


__all__ = [
    "DEFAULT_BASE_URL",
    "DEFAULT_HELICONE_PROXY_URL",
    "DEFAULT_MODEL",
    "DETERMINISTIC_TEMPERATURE",
    "HELICONE_ENV_KEY",
    "IDEMCORE_ENV_BASE_URL",
    "IDEMCORE_ENV_KEY",
    "MODE_DIRECT",
    "MODE_PROXY",
    "SUPPORTED_MODELS",
    "SUPPORTED_MODES",
    "HeliconeChatResult",
    "IdemcoreAPIError",
    "IdemcoreConfigError",
    "IdemcoreError",
    "IdemcoreHeliconeClient",
    "IdemcoreReceiptError",
]
