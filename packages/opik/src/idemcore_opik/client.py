"""Idemcore chat client that logs calls and signed receipts to Opik."""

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

from ._opik import FallbackOpikClient
from .receipts import (
    ReceiptEntry,
    ReceiptLedger,
    ReceiptVerificationResult,
    compute_receipt_sha256,
    extract_receipt,
)
from .recording import (
    DEFAULT_SPAN_TYPE,
    DEFAULT_TRACE_NAME,
    OpikRecordResult,
    record_receipt_in_opik,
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
PACKAGE_VERSION = "0.1.0"

_RETRY_STATUS = frozenset({408, 409, 429, 500, 502, 503, 504})
_RESERVED_BODY_KEYS = frozenset({"temperature", "model", "messages", "stream"})


class IdemcoreError(RuntimeError):
    """Base error raised by idemcore-opik."""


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
class OpikChatResult:
    """Result of a chat completion logged to Opik."""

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
    score_value: float | None = None
    attachment_path: str | None = None
    trace_id: str | None = None
    span_id: str | None = None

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


class IdemcoreOpikClient:
    """Sync and async Idemcore chat client with Opik logging and receipt verification."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str = DEFAULT_MODEL,
        base_url: str | None = None,
        opik_client: Any = None,
        trace: Any = None,
        span: Any = None,
        public_key: Any = None,
        verify_receipts: bool = True,
        strict_receipts: bool = False,
        trace_name: str = DEFAULT_TRACE_NAME,
        span_name: str = DEFAULT_TRACE_NAME,
        span_type: str = DEFAULT_SPAN_TYPE,
        create_span: bool = True,
        project_name: str | None = None,
        record_feedback: bool = True,
        end_observation: bool = True,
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

        targets = [t for t in (span, trace, opik_client) if t is not None]
        self.opik_target: Any = targets[0] if targets else FallbackOpikClient()

        self.public_key = public_key
        self.verify_receipts = bool(verify_receipts)
        self.strict_receipts = bool(strict_receipts)
        self.trace_name = trace_name
        self.span_name = span_name
        self.span_type = span_type
        self.create_span = bool(create_span)
        self.project_name = project_name
        self.record_feedback = bool(record_feedback)
        self.end_observation = bool(end_observation)
        self.attach_receipts = bool(attach_receipts)
        self.log_inputs = bool(log_inputs)
        self.log_outputs = bool(log_outputs)
        self.receipt_log_path = Path(receipt_log_path) if receipt_log_path is not None else None
        self._ledger = ledger if ledger is not None else ReceiptLedger()
        self.timeout = float(timeout)
        self.max_retries = max(0, int(max_retries))
        self.system_prompt = system_prompt
        self._default_metadata: dict[str, Any] = dict(metadata) if metadata else {}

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

    def __enter__(self) -> IdemcoreOpikClient:  # noqa: PYI034
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    async def __aenter__(self) -> IdemcoreOpikClient:  # noqa: PYI034
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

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
    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "User-Agent": f"idemcore-opik/{PACKAGE_VERSION}",
        }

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
    ) -> tuple[dict[str, Any], dict[str, Any] | None, str | None]:
        if response.status_code >= 400:
            detail = response.text[:400].strip()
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

    def _finish(
        self,
        data: dict[str, Any],
        receipt: dict[str, Any] | None,
        digest: str | None,
        *,
        requested_model: str,
        call_metadata: Mapping[str, Any] | None,
        messages_in: Any = None,
    ) -> OpikChatResult:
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

        merged_meta: dict[str, Any] = dict(self._default_metadata)
        if call_metadata:
            merged_meta.update(call_metadata)

        extra = dict(merged_meta)
        extra["idemcore.temperature"] = DETERMINISTIC_TEMPERATURE
        with self._record_lock:
            rec: OpikRecordResult = record_receipt_in_opik(
                self.opik_target,
                receipt,
                receipt_sha256=digest,
                public_key=self.public_key,
                verify=self.verify_receipts,
                inputs=messages_in if self.log_inputs else None,
                outputs=content if self.log_outputs else None,
                model=model,
                response_id=response_id,
                trace_name=self.trace_name,
                span_name=self.span_name,
                span_type=self.span_type,
                create_span=self.create_span,
                project_name=self.project_name,
                record_feedback=self.record_feedback,
                end_observation=self.end_observation,
                attach_receipt=self.attach_receipts,
                extra_metadata=extra,
            )

        if self.strict_receipts and not rec.verification.valid:
            raise IdemcoreReceiptError(
                f"Idemcore receipt verification failed: {rec.verification.reason}",
                verification=rec.verification,
            )

        return OpikChatResult(
            content=content,
            model=model,
            response_id=response_id,
            finish_reason=finish_reason,
            usage=usage,
            receipt=receipt,
            receipt_sha256=digest,
            verification=rec.verification,
            raw=data,
            metadata=rec.metadata,
            score_value=rec.score_value,
            attachment_path=rec.attachment_path,
            trace_id=rec.trace_id,
            span_id=rec.span_id,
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
        metadata: Mapping[str, Any] | None = None,
    ) -> OpikChatResult:
        """Send a synchronous chat completion request and record it in Opik."""
        payload = self.build_payload(
            messages,
            model=model,
            stop=stop,
            max_tokens=max_tokens,
            temperature=temperature,
            extra_body=extra_body,
        )
        headers = self._headers()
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

        data, receipt, digest = self._parse(response)
        return self._finish(
            data,
            receipt,
            digest,
            requested_model=payload["model"],
            call_metadata=metadata,
            messages_in=payload["messages"],
        )

    async def achat(
        self,
        messages: str | Mapping[str, Any] | Sequence[Any],
        *,
        model: str | None = None,
        stop: str | Sequence[str] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        extra_body: Mapping[str, Any] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> OpikChatResult:
        """Send an asynchronous chat completion request and record it in Opik."""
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
        return self._finish(
            data,
            receipt,
            digest,
            requested_model=payload["model"],
            call_metadata=metadata,
            messages_in=payload["messages"],
        )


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
    "IdemcoreOpikClient",
    "IdemcoreReceiptError",
    "OpikChatResult",
]
