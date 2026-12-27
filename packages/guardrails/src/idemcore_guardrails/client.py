"""Idemcore chat clients and Guardrails AI adapters with signed receipt verification."""

from __future__ import annotations

import asyncio
import copy
import inspect
import json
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
from .receipts import (
    ReceiptLedger,
    ReceiptVerificationResult,
    compute_receipt_sha256,
    extract_receipt,
    verify_receipt,
)
from .recording import (
    GuardAuditLog,
    attach_audit_metadata,
    build_audit_entry,
    canonical_payload_path,
    payload_receipt,
    sanitize_metadata,
    secrets_scrubber,
)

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
_ADAPTER_DROP_KWARGS = frozenset(
    {"temperature", "model", "messages", "prompt", "instructions", "msg_history", "stream"}
)


class IdemcoreError(RuntimeError):
    """Base error raised by idemcore-guardrails."""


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
    def receipt_verified(self) -> bool:
        """True when the receipt passed offline Ed25519 verification."""
        return bool(self.verification.valid)

    @property
    def verified(self) -> bool:
        return bool(self.verification.valid)

    @property
    def key_id(self) -> str | None:
        return self.verification.key_id


@dataclass
class VerifiedGuardResult:
    """Validated guard output together with the verified receipt proof.

    receipts holds one proof per LLM call made by the guard (reask attempts
    add more). receipt is the proof of the last call.
    """

    validated_output: Any
    raw_llm_output: Any = None
    guard_outcome: Any = field(default=None, repr=False)
    validation_passed: bool | None = None
    receipt: dict[str, Any] | None = field(default=None, repr=False)
    verification: ReceiptVerificationResult | None = None
    receipts: list[dict[str, Any]] = field(default_factory=list, repr=False)
    verifications: list[ReceiptVerificationResult] = field(default_factory=list)
    receipt_sha256: str | None = None
    verified: bool = False
    key_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    audit_entries: list[dict[str, Any]] = field(default_factory=list)
    payload_path: str | None = None
    payload: dict[str, Any] | None = None

    @property
    def output(self) -> Any:
        """Alias of validated_output."""
        return self.validated_output

    @property
    def all_verified(self) -> bool:
        """True when every recorded call carried a receipt that verified."""
        return bool(self.verifications) and all(v.valid for v in self.verifications)

    @property
    def attachment_path(self) -> str | None:
        """Alias of payload_path for the optional receipts/<sha256>.json payload."""
        return self.payload_path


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


def guardrails_messages(
    messages: Any = None,
    prompt: Any = None,
    instructions: Any = None,
    msg_history: Any = None,
) -> list[dict[str, Any]]:
    """Convert Guardrails custom-LLM arguments into chat messages.

    Messages-based calls (messages given) are used as-is. Prompt-based calls
    build messages from instructions (system), msg_history, and prompt (user).
    """
    if messages:
        if isinstance(messages, (str, Mapping)):
            return _normalize_messages(messages)
        return _normalize_messages(list(messages))
    out: list[dict[str, Any]] = []
    if instructions:
        out.append({"role": "system", "content": _content_to_text(instructions)})
    if msg_history:
        for item in msg_history:
            if isinstance(item, Mapping):
                out.append(
                    {
                        "role": str(item.get("role") or "user"),
                        "content": _content_to_text(item.get("content")),
                    }
                )
    if prompt is not None and prompt != "":
        out.append({"role": "user", "content": _content_to_text(prompt)})
    if not out:
        raise IdemcoreConfigError("Guardrails call supplied neither messages nor a prompt.")
    return out


class _BaseGuardrailsClient:
    """Shared configuration and request building for the sync and async clients."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str = DEFAULT_MODEL,
        base_url: str | None = None,
        audit_log: Any = None,
        metadata: Mapping[str, Any] | None = None,
        public_key: Any = None,
        verify_receipts: bool = True,
        strict_receipts: bool = False,
        attach_receipts: bool = False,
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
        self.audit_log: Any = audit_log if audit_log is not None else GuardAuditLog()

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
        self.receipt_log_path = Path(receipt_log_path) if receipt_log_path is not None else None
        self._ledger = ledger if ledger is not None else ReceiptLedger()
        self.max_retries = max(0, int(max_retries))
        self.system_prompt = system_prompt
        self._log_lock = threading.Lock()
        self._audit_lock = threading.RLock()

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

    def _secrets(self) -> list[str]:
        """Return the configured API key so it can be scrubbed from recorded data."""
        return [self._api_key] if self._api_key else []

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "User-Agent": f"idemcore-guardrails/{PACKAGE_VERSION}",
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
            entry = self._ledger.record(
                receipt,
                receipt_sha256=digest,
                response_id=response_id,
                model=model,
            )
            digest = entry.receipt_sha256
            self._append_receipt_log(receipt, digest=digest, response_id=response_id, model=model)

        verification = verify_receipt(receipt, public_key=self.public_key, expected_sha256=digest)
        if not self.verify_receipts and receipt is not None:
            verification = ReceiptVerificationResult(
                valid=False,
                reason="verification_skipped",
                receipt_sha256=verification.receipt_sha256,
                key_id=verification.key_id,
            )
        metadata = dict(self._default_metadata)
        metadata["idemcore.temperature"] = DETERMINISTIC_TEMPERATURE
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
            metadata=metadata,
        )
        if self.strict_receipts and not verification.valid:
            self._audit_failure(result)
            error = IdemcoreReceiptError(
                f"Idemcore receipt verification failed: {verification.reason}",
                verification=verification,
            )
            error.chat_result = result  # type: ignore[attr-defined]
            raise error
        return result

    def _audit_failure(self, result: ChatResult) -> None:
        entry = build_audit_entry(
            result.receipt,
            result.verification,
            receipt_sha256=result.receipt_sha256,
            verify=True,
            attach_receipt=self.attach_receipts,
            model=result.model,
            response_id=result.response_id,
            secrets=self._secrets(),
            extra_metadata=result.metadata,
        )
        with self._audit_lock:
            attach_audit_metadata(self.audit_log, entry)

    def __repr__(self) -> str:
        return f"{type(self).__name__}(model={self.model!r})"

    # -------------------------------------------------------- guard runs
    def _guard_kwargs(
        self,
        *,
        prompt: str | None,
        messages: Any,
        num_reasks: int | None,
        metadata: Mapping[str, Any] | None,
        extra: dict[str, Any],
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = dict(extra)
        if prompt is not None:
            kwargs["prompt"] = prompt
        if messages is not None:
            kwargs["messages"] = messages
        if num_reasks is not None:
            kwargs["num_reasks"] = num_reasks
        if metadata is not None:
            kwargs["metadata"] = dict(metadata)
        return kwargs

    def _attach_call_audits(self, calls: list[ChatResult], guard: Any, audit_log: Any) -> None:
        """Attach redacted audit entries for the given calls to audit logs and guard."""
        with self._audit_lock:
            for index, call in enumerate(calls, start=1):
                entry = build_audit_entry(
                    call.receipt,
                    call.verification,
                    receipt_sha256=call.receipt_sha256,
                    verify=True,
                    attach_receipt=self.attach_receipts,
                    model=call.model,
                    response_id=call.response_id,
                    attempt=index,
                    secrets=self._secrets(),
                    extra_metadata=call.metadata,
                )
                if audit_log is not None and audit_log is not self.audit_log:
                    attach_audit_metadata(audit_log, entry)
                if guard is not None:
                    attach_audit_metadata(guard, entry)

    def _build_guard_result(
        self,
        outcome: Any,
        calls: list[ChatResult],
        guard: Any,
        audit_log: Any,
    ) -> VerifiedGuardResult:
        entries: list[dict[str, Any]] = []
        for index, call in enumerate(calls, start=1):
            entry = build_audit_entry(
                call.receipt,
                call.verification,
                receipt_sha256=call.receipt_sha256,
                verify=True,
                attach_receipt=self.attach_receipts,
                model=call.model,
                response_id=call.response_id,
                attempt=index,
                secrets=self._secrets(),
                extra_metadata=call.metadata,
            )
            entries.append(entry)
        with self._audit_lock:
            for entry in entries:
                attach_audit_metadata(self.audit_log, entry)
                if audit_log is not None and audit_log is not self.audit_log:
                    attach_audit_metadata(audit_log, entry)
                if guard is not None:
                    attach_audit_metadata(guard, entry)

        last = calls[-1] if calls else None
        verified = bool(calls) and all(c.verification.valid for c in calls)
        result = VerifiedGuardResult(
            validated_output=getattr(outcome, "validated_output", outcome),
            raw_llm_output=getattr(outcome, "raw_llm_output", None),
            guard_outcome=outcome,
            validation_passed=getattr(outcome, "validation_passed", None),
            receipt=last.receipt if last else None,
            verification=last.verification if last else None,
            receipts=[c.receipt for c in calls if c.receipt is not None],
            verifications=[c.verification for c in calls],
            receipt_sha256=last.receipt_sha256 if last else None,
            verified=verified,
            key_id=last.verification.key_id if last else None,
            metadata=dict(entries[-1]["metadata"]) if entries else {},
            audit_entries=entries,
        )
        if self.attach_receipts and last is not None and last.receipt is not None:
            result.payload_path = canonical_payload_path(last.receipt_sha256)
            if result.payload_path is not None:
                result.payload = payload_receipt(last.receipt)

        failed = [c for c in calls if not c.verification.valid]
        if self.strict_receipts and (not calls or failed):
            reason = failed[0].verification.reason if failed else "missing_receipt"
            verification = failed[0].verification if failed else None
            raise IdemcoreReceiptError(
                f"Idemcore receipt verification failed: {reason}",
                verification=verification,
            )
        return result


class IdemcoreGuardrailsClient(_BaseGuardrailsClient):
    """Synchronous Idemcore client with Guardrails AI adapters and receipt checks.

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
    ) -> ChatResult:
        """Send a synchronous chat completion request and verify its receipt."""
        payload = self.build_payload(
            messages,
            model=model,
            stop=stop,
            max_tokens=max_tokens,
            temperature=temperature,
            extra_body=extra_body,
        )
        response = self._send(self.endpoint, self._headers(), encode_json(payload))
        data, receipt, digest = self._parse(response)
        return self._finish(data, receipt, digest, requested_model=payload["model"])

    def llm_adapter(self, **kwargs: Any) -> GuardrailsLLM:
        """Return a sync Guardrails custom LLM callable bound to this client."""
        return GuardrailsLLM(self, **kwargs)

    make_llm = llm_adapter

    def run_guard(
        self,
        guard: Any,
        *,
        prompt: str | None = None,
        messages: Any = None,
        num_reasks: int | None = None,
        metadata: Mapping[str, Any] | None = None,
        audit_log: Any = None,
        llm_kwargs: Mapping[str, Any] | None = None,
        **guard_kwargs: Any,
    ) -> VerifiedGuardResult:
        """Run a Guardrails-style guard with this client as its LLM and verify receipts.

        Calls guard(llm_api=<adapter>, prompt=..., messages=...). Every LLM call
        made by the guard records its receipt in the ledger. Redacted receipt
        metadata is attached to the guard history and audit log. With
        strict_receipts=True, raises IdemcoreReceiptError when any call's
        receipt is missing or fails verification (after the audit is written).
        """
        adapter = GuardrailsLLM(self, **dict(llm_kwargs or {}))
        kwargs = self._guard_kwargs(
            prompt=prompt,
            messages=messages,
            num_reasks=num_reasks,
            metadata=metadata,
            extra=guard_kwargs,
        )
        kwargs["llm_api"] = adapter
        try:
            outcome = guard(**kwargs)
        except IdemcoreReceiptError:
            self._attach_call_audits(adapter.calls, guard, audit_log)
            raise
        if inspect.isawaitable(outcome):
            if inspect.iscoroutine(outcome):
                outcome.close()
            raise IdemcoreConfigError(
                "guard returned an awaitable; use AsyncIdemcoreGuardrailsClient."
            )
        return self._build_guard_result(outcome, adapter.calls, guard, audit_log)

    validate = run_guard

    def close(self) -> None:
        """No persistent connections are held; provided for API symmetry."""

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class AsyncIdemcoreGuardrailsClient(_BaseGuardrailsClient):
    """Asynchronous Idemcore client with Guardrails AI adapters and receipt checks.

    chat() and achat() are equivalent. Requests run the standard-library
    transport in asyncio.to_thread unless an async transport callable is
    injected with the signature (method, url, headers, body, timeout).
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

    async def chat(
        self,
        messages: str | Mapping[str, Any] | Sequence[Any],
        *,
        model: str | None = None,
        stop: str | Sequence[str] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        extra_body: Mapping[str, Any] | None = None,
    ) -> ChatResult:
        """Send an asynchronous chat completion request and verify its receipt."""
        payload = self.build_payload(
            messages,
            model=model,
            stop=stop,
            max_tokens=max_tokens,
            temperature=temperature,
            extra_body=extra_body,
        )
        response = await self._send(self.endpoint, self._headers(), encode_json(payload))
        data, receipt, digest = self._parse(response)
        return self._finish(data, receipt, digest, requested_model=payload["model"])

    achat = chat

    def llm_adapter(self, **kwargs: Any) -> AsyncGuardrailsLLM:
        """Return an async Guardrails custom LLM callable bound to this client."""
        return AsyncGuardrailsLLM(self, **kwargs)

    make_llm = llm_adapter

    async def run_guard(
        self,
        guard: Any,
        *,
        prompt: str | None = None,
        messages: Any = None,
        num_reasks: int | None = None,
        metadata: Mapping[str, Any] | None = None,
        audit_log: Any = None,
        llm_kwargs: Mapping[str, Any] | None = None,
        **guard_kwargs: Any,
    ) -> VerifiedGuardResult:
        """Run a guard asynchronously and verify the receipts of its LLM calls.

        The guard may be async (for example a Guardrails AsyncGuard) or sync.
        """
        adapter = AsyncGuardrailsLLM(self, **dict(llm_kwargs or {}))
        kwargs = self._guard_kwargs(
            prompt=prompt,
            messages=messages,
            num_reasks=num_reasks,
            metadata=metadata,
            extra=guard_kwargs,
        )
        kwargs["llm_api"] = adapter
        try:
            outcome = await self._invoke_guard(guard, kwargs)
        except IdemcoreReceiptError:
            self._attach_call_audits(adapter.calls, guard, audit_log)
            raise
        return self._build_guard_result(outcome, adapter.calls, guard, audit_log)

    async def _invoke_guard(self, guard: Any, kwargs: dict[str, Any]) -> Any:
        if inspect.iscoroutinefunction(guard) or inspect.iscoroutinefunction(type(guard).__call__):
            outcome = await guard(**kwargs)
        else:
            outcome = await asyncio.to_thread(guard, **kwargs)
        if inspect.isawaitable(outcome):
            outcome = await outcome
        return outcome

    validate = run_guard

    async def aclose(self) -> None:
        """No persistent connections are held; provided for API symmetry."""

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()


class _AdapterBase:
    def __init__(
        self,
        client: Any,
        *,
        model: str | None = None,
        max_tokens: int | None = None,
        extra_body: Mapping[str, Any] | None = None,
    ) -> None:
        self.client = client
        self.model = model
        self.max_tokens = max_tokens
        self.extra_body = dict(extra_body) if extra_body else None
        self.calls: list[ChatResult] = []
        self._lock = threading.Lock()

    @property
    def last_call(self) -> ChatResult | None:
        with self._lock:
            return self.calls[-1] if self.calls else None

    @property
    def last_receipt(self) -> dict[str, Any] | None:
        call = self.last_call
        return call.receipt if call is not None else None

    @property
    def receipts(self) -> list[dict[str, Any]]:
        with self._lock:
            return [c.receipt for c in self.calls if c.receipt is not None]

    def reset(self) -> None:
        with self._lock:
            self.calls.clear()

    def _prepare(
        self,
        messages: Any,
        prompt: Any,
        instructions: Any,
        msg_history: Any,
        kwargs: dict[str, Any],
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        chat_messages = guardrails_messages(messages, prompt, instructions, msg_history)
        # Guardrails may pass temperature; deterministic decoding overrides it to 0.0.
        kwargs.pop("temperature", None)
        extra = dict(self.extra_body or {})
        extra.pop("temperature", None)
        passthrough = {k: v for k, v in kwargs.items() if k not in _ADAPTER_DROP_KWARGS}
        model = kwargs.get("model") if isinstance(kwargs.get("model"), str) else self.model
        options: dict[str, Any] = {"model": model}
        max_tokens = passthrough.pop("max_tokens", self.max_tokens)
        if max_tokens is not None:
            options["max_tokens"] = max_tokens
        stop = passthrough.pop("stop", None)
        if stop is not None:
            options["stop"] = stop
        extra.update(passthrough)
        if extra:
            options["extra_body"] = extra
        return chat_messages, options

    def _record(self, result: ChatResult) -> str:
        with self._lock:
            self.calls.append(result)
        return result.content

    def __repr__(self) -> str:
        return f"{type(self).__name__}(model={self.model or self.client.model!r})"


class GuardrailsLLM(_AdapterBase):
    """Sync callable LLM adapter for Guardrails Guard(...)(llm_api=...).

    Signature: (messages=None, prompt=None, instructions=None, msg_history=None,
    **kwargs) -> str. Supports prompt-based and messages-based Guardrails calls,
    overrides any temperature to 0.0, and records each call in the client's
    ReceiptLedger.
    """

    def __call__(
        self,
        messages: Any = None,
        prompt: Any = None,
        instructions: Any = None,
        msg_history: Any = None,
        *args: Any,
        **kwargs: Any,
    ) -> str:
        if messages is None and prompt is None and args:
            prompt = args[0]
        chat_messages, options = self._prepare(
            messages, prompt, instructions, msg_history, dict(kwargs)
        )
        try:
            result = self.client.chat(chat_messages, **options)
        except IdemcoreReceiptError as exc:
            failed = getattr(exc, "chat_result", None)
            if failed is not None:
                self._record(failed)
            raise
        return self._record(result)


class AsyncGuardrailsLLM(_AdapterBase):
    """Async callable LLM adapter for Guardrails async guards.

    Awaiting the adapter sends the request. Calling it without awaiting returns
    a coroutine, as Guardrails async flows expect.
    """

    async def __call__(
        self,
        messages: Any = None,
        prompt: Any = None,
        instructions: Any = None,
        msg_history: Any = None,
        *args: Any,
        **kwargs: Any,
    ) -> str:
        if messages is None and prompt is None and args:
            prompt = args[0]
        chat_messages, options = self._prepare(
            messages, prompt, instructions, msg_history, dict(kwargs)
        )
        try:
            result = await self.client.chat(chat_messages, **options)
        except IdemcoreReceiptError as exc:
            failed = getattr(exc, "chat_result", None)
            if failed is not None:
                self._record(failed)
            raise
        return self._record(result)


def make_guardrails_llm(
    client: IdemcoreGuardrailsClient | None = None,
    **kwargs: Any,
) -> GuardrailsLLM:
    """Create a sync Guardrails custom LLM callable backed by Idemcore.

    Pass an existing IdemcoreGuardrailsClient, or client keyword arguments
    (api_key, model, strict_receipts, ...) to build one.
    """
    adapter_keys = {"model", "max_tokens", "extra_body"}
    adapter_kwargs = {k: kwargs.pop(k) for k in list(kwargs) if k in adapter_keys}
    if client is None:
        client = IdemcoreGuardrailsClient(**kwargs)
    elif kwargs:
        raise IdemcoreConfigError("Pass either client=... or client keyword arguments, not both.")
    if not isinstance(client, IdemcoreGuardrailsClient):
        raise IdemcoreConfigError("make_guardrails_llm requires an IdemcoreGuardrailsClient.")
    return GuardrailsLLM(client, **adapter_kwargs)


def make_async_guardrails_llm(
    client: AsyncIdemcoreGuardrailsClient | None = None,
    **kwargs: Any,
) -> AsyncGuardrailsLLM:
    """Create an async Guardrails custom LLM callable backed by Idemcore."""
    adapter_keys = {"model", "max_tokens", "extra_body"}
    adapter_kwargs = {k: kwargs.pop(k) for k in list(kwargs) if k in adapter_keys}
    if client is None:
        client = AsyncIdemcoreGuardrailsClient(**kwargs)
    elif kwargs:
        raise IdemcoreConfigError("Pass either client=... or client keyword arguments, not both.")
    if not isinstance(client, AsyncIdemcoreGuardrailsClient):
        raise IdemcoreConfigError(
            "make_async_guardrails_llm requires an AsyncIdemcoreGuardrailsClient."
        )
    return AsyncGuardrailsLLM(client, **adapter_kwargs)


__all__ = [
    "DEFAULT_BASE_URL",
    "DEFAULT_MODEL",
    "DETERMINISTIC_TEMPERATURE",
    "IDEMCORE_ENV_BASE_URL",
    "IDEMCORE_ENV_KEY",
    "SUPPORTED_MODELS",
    "AsyncGuardrailsLLM",
    "AsyncIdemcoreGuardrailsClient",
    "ChatResult",
    "GuardrailsLLM",
    "IdemcoreAPIError",
    "IdemcoreConfigError",
    "IdemcoreError",
    "IdemcoreGuardrailsClient",
    "IdemcoreReceiptError",
    "VerifiedGuardResult",
    "guardrails_messages",
    "make_async_guardrails_llm",
    "make_guardrails_llm",
]
