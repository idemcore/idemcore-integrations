"""Receipt metadata, redaction, and guard history / audit log recording for Guardrails."""

from __future__ import annotations

import asyncio
import copy
import inspect
import json
import re
import threading
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from .receipts import (
    ReceiptVerificationResult,
    canonical_receipt_bytes,
    compute_receipt_sha256,
)

KEY_RECEIPT_PRESENT = "idemcore.receipt.present"
KEY_RECEIPT_SHA256 = "idemcore.receipt.sha256"
KEY_RECEIPT_VERIFIED = "idemcore.receipt.verified"
KEY_RECEIPT_KEY_ID = "idemcore.receipt.key_id"
KEY_RECEIPT_REASON = "idemcore.receipt.reason"
SCORE_RECEIPT_VERIFIED = "idemcore_receipt_verified"
PAYLOAD_DIR = "receipts"

RECEIPT_METADATA_KEYS: tuple[str, ...] = (
    KEY_RECEIPT_PRESENT,
    KEY_RECEIPT_SHA256,
    KEY_RECEIPT_VERIFIED,
    KEY_RECEIPT_KEY_ID,
    KEY_RECEIPT_REASON,
)

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

_SENSITIVE_KEY = re.compile(
    r"(api[_-]?key|authorization|auth[_-]?token|secret|password|passwd|"
    r"private[_-]?key|bearer|credential|access[_-]?token|token|"
    r"compute|internal|hardware|device|backend[_-]?id|node[_-]?id|host[_-]?id)",
    re.IGNORECASE,
)
_SIGNATURE_OR_KEY = re.compile(r"(signature|^sig$|public[_-]?key)", re.IGNORECASE)
_SENSITIVE_VALUE = re.compile(
    r"(bearer\s+\S+|\b(?:ick|ictk|idsa|idt|idc_live)_[A-Za-z0-9_-]{12,}\b"
    r"|\bsk-[A-Za-z0-9_-]{12,}\b)",
    re.IGNORECASE,
)
REDACTED = "[redacted]"
_MAX_DEPTH = 16


def _combine_scrubbers(*scrubbers: Any) -> Any:
    parts = [s.pattern for s in scrubbers if s is not None]
    if not parts:
        return None
    return re.compile("|".join(f"(?:{p})" for p in parts))


def secrets_scrubber(secrets: Any) -> Any:
    """Build a scrubber that replaces exact secret strings (API keys) with [redacted]."""
    vals = sorted(
        {str(s).strip() for s in (secrets or []) if isinstance(s, str) and len(s.strip()) >= 4},
        key=len,
        reverse=True,
    )
    if not vals:
        return None
    return re.compile("|".join(re.escape(v) for v in vals))


def sanitize_metadata(
    value: Any,
    _depth: int = 0,
    *,
    drop_signature: bool = True,
    scrub: Any = None,
) -> Any:
    """Recursively strip sensitive keys, raw secrets, and internal compute fields."""
    if _depth > _MAX_DEPTH:
        return REDACTED
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for key, item in value.items():
            name = str(key)
            if _SENSITIVE_KEY.search(name):
                continue
            if drop_signature and _SIGNATURE_OR_KEY.search(name):
                continue
            out[name] = sanitize_metadata(
                item, _depth + 1, drop_signature=drop_signature, scrub=scrub
            )
        return out
    if isinstance(value, (list, tuple)):
        return [
            sanitize_metadata(item, _depth + 1, drop_signature=drop_signature, scrub=scrub)
            for item in value
        ]
    if isinstance(value, str):
        return _sanitize_str(value, scrub)
    if value is None or isinstance(value, (bool, int, float)):
        return value
    return _sanitize_str(str(value), scrub)


def _receipt_secrets(receipt: Any) -> set[str]:
    """Collect the raw signature and embedded public key strings of a receipt."""
    out: set[str] = set()
    if isinstance(receipt, Mapping):
        for key in ("signature", "sig", "public_key"):
            value = receipt.get(key)
            if isinstance(value, str) and len(value.strip()) >= 8:
                out.add(value.strip())
    return out


def _secret_scrubber(receipt: Any) -> Any:
    secrets = _receipt_secrets(receipt)
    if not secrets:
        return None
    return re.compile("|".join(re.escape(s) for s in sorted(secrets, key=len, reverse=True)))


def _sanitize_str(value: str, scrub: Any = None) -> str:
    out = _SENSITIVE_VALUE.sub(REDACTED, value)
    if scrub is not None:
        out = scrub.sub(REDACTED, out)
    return out


def canonical_payload_path(digest: str | None) -> str | None:
    """Return receipts/<sha256>.json when digest is a valid 64-hex SHA-256."""
    if not isinstance(digest, str):
        return None
    normalized = digest.strip().lower()
    if not _SHA256_RE.match(normalized):
        return None
    return f"{PAYLOAD_DIR}/{normalized}.json"


def payload_receipt(receipt: Mapping[str, Any]) -> dict[str, Any]:
    """Return the redacted canonical receipt content for the optional payload.

    The payload stores the canonical signed payload fields without the raw
    signature, embedded public key, credentials, or internal compute fields.
    The name receipts/<sha256>.json carries the canonical SHA-256 digest of the
    receipt. The raw signature stays in the in-memory ReceiptLedger and optional
    JSONL receipt log for offline verification.
    """
    payload = json.loads(canonical_receipt_bytes(receipt).decode("utf-8"))
    cleaned = sanitize_metadata(payload, drop_signature=True, scrub=_secret_scrubber(receipt))
    return cleaned if isinstance(cleaned, dict) else {}


redacted_receipt = payload_receipt


def receipt_metadata(
    receipt: Mapping[str, Any] | None,
    verification: ReceiptVerificationResult,
    *,
    receipt_sha256: str | None = None,
    verify: bool = True,
) -> dict[str, Any]:
    """Build Idemcore receipt property fields for guard history and audit log metadata."""
    present = isinstance(receipt, Mapping) and bool(receipt)
    digest = receipt_sha256 or verification.receipt_sha256
    if digest is None and present:
        digest = compute_receipt_sha256(receipt)  # type: ignore[arg-type]

    scrub = _secret_scrubber(receipt)
    meta: dict[str, Any] = {
        KEY_RECEIPT_PRESENT: present,
        KEY_RECEIPT_SHA256: _sanitize_str(str(digest), scrub) if present and digest else "",
        KEY_RECEIPT_VERIFIED: bool(verification.valid) if verify else False,
        KEY_RECEIPT_KEY_ID: (
            _sanitize_str(str(verification.key_id), scrub)
            if present and verification.key_id
            else ""
        ),
    }
    if verify and not verification.valid:
        meta[KEY_RECEIPT_REASON] = _sanitize_str(str(verification.reason), scrub)
    return meta


def build_audit_entry(
    receipt: Mapping[str, Any] | None,
    verification: ReceiptVerificationResult,
    *,
    receipt_sha256: str | None = None,
    verify: bool = True,
    attach_receipt: bool = False,
    model: str | None = None,
    response_id: str | None = None,
    attempt: int | None = None,
    secrets: Any = None,
    extra_metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a redacted audit entry describing one receipt verification."""
    scrub = _combine_scrubbers(_secret_scrubber(receipt), secrets_scrubber(secrets))
    meta = receipt_metadata(receipt, verification, receipt_sha256=receipt_sha256, verify=verify)
    meta = sanitize_metadata(meta, scrub=scrub)
    if extra_metadata:
        cleaned = sanitize_metadata(dict(extra_metadata), scrub=scrub)
        if isinstance(cleaned, dict):
            meta = {**cleaned, **meta}
    entry: dict[str, Any] = {"metadata": meta}
    if model is not None:
        entry["model"] = _sanitize_str(str(model), scrub)
    if response_id is not None:
        entry["response_id"] = _sanitize_str(str(response_id), scrub)
    if attempt is not None:
        entry["attempt"] = int(attempt)
    if attach_receipt and isinstance(receipt, Mapping) and receipt:
        digest = meta.get(KEY_RECEIPT_SHA256) or compute_receipt_sha256(receipt)
        path = canonical_payload_path(str(digest))
        if path is not None:
            entry["payloads"] = {path: payload_receipt(receipt)}
    return entry


def _try_call(obj: Any, name: str, *args: Any, **kwargs: Any) -> bool:
    method = getattr(obj, name, None)
    if not callable(method):
        return False
    try:
        method(*args, **kwargs)
        return True
    except Exception:  # noqa: BLE001 - duck-typed third-party objects may raise
        return False


def attach_audit_metadata(target: Any, entry: Mapping[str, Any]) -> list[str]:
    """Attach a redacted audit entry to a duck-typed guard history or audit log.

    Supported targets:
    - GuardAuditLog, FallbackGuard, or any object with add_audit(), add_entry(),
      log(), or record().
    - A Guardrails Guard or Call: its history stack, or the object itself,
      receives the metadata through update_metadata() or a metadata dict.
    - A plain dict (updated with the metadata; entries are appended under
      "idemcore.audit") or a plain list (the entry is appended).
    Returns the names of the places written.
    """
    if target is None:
        return []
    written: list[str] = []
    metadata = dict(entry.get("metadata", {}))
    payloads = dict(entry.get("payloads", {}))
    if isinstance(target, dict):
        target.update(metadata)
        audit = target.setdefault("idemcore.audit", [])
        if isinstance(audit, list):
            audit.append(dict(entry))
        return ["dict"]
    if isinstance(target, list):
        target.append(dict(entry))
        return ["list"]
    for name in ("add_audit", "add_entry", "log", "record"):
        if _try_call(target, name, dict(entry)):
            return [name]
    candidates: list[tuple[str, Any]] = []
    history = getattr(target, "history", None)
    if history is not None and history is not target:
        candidates.append(("history", history))
    candidates.append(("target", target))
    for label, obj in candidates:
        if _try_call(obj, "update_metadata", dict(metadata)):
            written.append(f"{label}.update_metadata")
            break
        current = getattr(obj, "metadata", None)
        if isinstance(current, dict):
            current.update(metadata)
            written.append(f"{label}.metadata")
            break
        if current is None and hasattr(obj, "metadata"):
            try:
                obj.metadata = dict(metadata)
                written.append(f"{label}.metadata")
                break
            except Exception:  # noqa: BLE001, S110 - read-only attribute
                pass
    if payloads:
        for _label, obj in candidates:
            store = getattr(obj, "idemcore_receipts", None)
            if isinstance(store, dict):
                store.update(payloads)
                written.append("payloads")
                break
    return written


class GuardAuditLog:
    """In-memory audit log of redacted Idemcore receipt metadata for guard runs."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: list[dict[str, Any]] = []

    def add_audit(self, entry: Mapping[str, Any]) -> None:
        with self._lock:
            self._entries.append(copy.deepcopy(dict(entry)))

    log = add_audit
    record = add_audit
    add_entry = add_audit

    @property
    def entries(self) -> list[dict[str, Any]]:
        with self._lock:
            return copy.deepcopy(self._entries)

    @property
    def metadata(self) -> dict[str, Any]:
        """Metadata of the most recent audit entry (empty dict when none)."""
        with self._lock:
            if not self._entries:
                return {}
            return copy.deepcopy(dict(self._entries[-1].get("metadata", {})))

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)


class _FallbackCall:
    """One recorded call inside FallbackGuard.history."""

    def __init__(self) -> None:
        self.metadata: dict[str, Any] = {}
        self.raw_llm_output: str | None = None
        self.validated_output: Any = None


class FallbackGuardHistory:
    """Minimal stand-in for the Guardrails call history stack."""

    def __init__(self) -> None:
        self._calls: list[_FallbackCall] = []

    @property
    def last(self) -> _FallbackCall | None:
        return self._calls[-1] if self._calls else None

    def push(self) -> _FallbackCall:
        call = _FallbackCall()
        self._calls.append(call)
        return call

    def update_metadata(self, metadata: Mapping[str, Any]) -> None:
        if not self._calls:
            self.push()
        self._calls[-1].metadata.update(dict(metadata))

    def __len__(self) -> int:
        return len(self._calls)

    def __iter__(self) -> Any:
        return iter(list(self._calls))


@dataclass
class FallbackValidationOutcome:
    """Minimal stand-in for a Guardrails validation outcome."""

    validated_output: Any
    raw_llm_output: str | None = None
    validation_passed: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)


class FallbackGuard:
    """In-memory Guard-like object for offline tests without guardrails-ai.

    Calling it with llm_api=... invokes the callable the way Guardrails does
    (llm_api(messages=..., prompt=..., msg_history=...)), optionally runs a
    validator on the raw output, and returns a FallbackValidationOutcome.
    When the validator returns a string starting with "REASK:" the guard calls
    the LLM again with that prompt, up to max_reasks times.
    """

    def __init__(self, validator: Any = None, *, max_reasks: int = 0) -> None:
        self.validator = validator
        self.max_reasks = max(0, int(max_reasks))
        self.history = FallbackGuardHistory()
        self.metadata: dict[str, Any] = {}
        self.calls = 0

    def _validate(self, raw: str) -> tuple[Any, bool]:
        if self.validator is None:
            return raw, True
        outcome = self.validator(raw)
        if isinstance(outcome, tuple) and len(outcome) == 2:
            return outcome
        return outcome, True

    def __call__(
        self,
        llm_api: Any = None,
        prompt: str | None = None,
        messages: Any = None,
        num_reasks: int | None = None,
        metadata: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> FallbackValidationOutcome:
        if llm_api is None:
            raise ValueError("llm_api is required")
        self.calls += 1
        call = self.history.push()
        if metadata:
            call.metadata.update(dict(metadata))
        limit = self.max_reasks if num_reasks is None else max(0, int(num_reasks))
        current_prompt = prompt
        raw = ""
        validated: Any = None
        passed = False
        for _ in range(limit + 1):
            raw = llm_api(messages=messages, prompt=current_prompt, **kwargs)
            if inspect.isawaitable(raw):
                raw = _run_awaitable(raw)
            raw = raw if isinstance(raw, str) else str(raw)
            validated, passed = self._validate(raw)
            if isinstance(validated, str) and validated.startswith("REASK:"):
                current_prompt = validated[len("REASK:") :]
                messages = None
                passed = False
                continue
            break
        call.raw_llm_output = raw
        call.validated_output = validated
        return FallbackValidationOutcome(
            validated_output=validated,
            raw_llm_output=raw,
            validation_passed=bool(passed),
            metadata=dict(call.metadata),
        )


def _run_awaitable(awaitable: Any) -> Any:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(awaitable)
    raise RuntimeError(
        "FallbackGuard cannot await an async LLM callable inside a running event loop; "
        "use a sync callable."
    )


__all__ = [
    "KEY_RECEIPT_KEY_ID",
    "KEY_RECEIPT_PRESENT",
    "KEY_RECEIPT_REASON",
    "KEY_RECEIPT_SHA256",
    "KEY_RECEIPT_VERIFIED",
    "RECEIPT_METADATA_KEYS",
    "FallbackGuard",
    "FallbackGuardHistory",
    "FallbackValidationOutcome",
    "GuardAuditLog",
    "attach_audit_metadata",
    "build_audit_entry",
    "canonical_payload_path",
    "payload_receipt",
    "receipt_metadata",
    "redacted_receipt",
    "sanitize_metadata",
    "secrets_scrubber",
]
