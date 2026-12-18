"""Record Idemcore signed-receipt metadata, feedback, and payloads in Portkey."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from ._portkey import FallbackPortkeyLogger, PortkeyFeedbackClient, plain, safe_call
from .receipts import (
    ReceiptVerificationResult,
    canonical_receipt_bytes,
    compute_receipt_sha256,
    verify_receipt,
)

KEY_RECEIPT_PRESENT = "idemcore.receipt.present"
KEY_RECEIPT_SHA256 = "idemcore.receipt.sha256"
KEY_RECEIPT_VERIFIED = "idemcore.receipt.verified"
KEY_RECEIPT_KEY_ID = "idemcore.receipt.key_id"
KEY_RECEIPT_REASON = "idemcore.receipt.reason"
SCORE_RECEIPT_VERIFIED = "idemcore_receipt_verified"
FEEDBACK_WEIGHT = 1.0
HEADER_PORTKEY_METADATA = "x-portkey-metadata"
PAYLOAD_DIR = "receipts"
PAYLOAD_CONTENT_TYPE = "application/json"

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
    r"private[_-]?key|bearer|credential|access[_-]?token|portkey[_-]?api[_-]?key|token|"
    r"compute|internal|hardware|device|backend[_-]?id|node[_-]?id|host[_-]?id)",
    re.IGNORECASE,
)
_SIGNATURE_OR_KEY = re.compile(r"(signature|^sig$|public[_-]?key)", re.IGNORECASE)
_SENSITIVE_VALUE = re.compile(
    r"(bearer\s+\S+|\b(?:ick|ictk|idsa|idt|idc_live|portkey)_[A-Za-z0-9_-]{12,}\b"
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
    """Build Idemcore receipt property fields for Portkey metadata."""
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


_HEADER_VALUE_BAD = re.compile(r"[\r\n\x00-\x1f\x7f]")


def metadata_header_value(metadata: Mapping[str, Any] | None, *, secrets: Any = None) -> str:
    """Return the sanitized JSON string for the x-portkey-metadata header."""
    cleaned = sanitize_metadata(
        dict(metadata or {}), drop_signature=True, scrub=secrets_scrubber(secrets)
    )
    if not isinstance(cleaned, dict):
        cleaned = {}
    text = json.dumps(plain(cleaned), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    text = _HEADER_VALUE_BAD.sub(" ", text)
    return text.encode("latin-1", errors="replace").decode("latin-1")


def build_feedback(
    metadata: Mapping[str, Any],
    value: int,
    *,
    trace_id: str | None = None,
    weight: float = FEEDBACK_WEIGHT,
) -> dict[str, Any]:
    """Build a weighted feedback record compatible with Portkey /v1/feedback."""
    body: dict[str, Any] = {}
    if trace_id:
        body["trace_id"] = str(trace_id)
    body["value"] = int(value)
    body["weight"] = float(weight)
    body["metadata"] = dict(metadata)
    return body


@dataclass
class PortkeyRecordResult:
    """Outcome of recording an Idemcore receipt in Portkey."""

    verification: ReceiptVerificationResult
    metadata: dict[str, Any] = field(default_factory=dict)
    portkey_metadata: dict[str, Any] = field(default_factory=dict)
    feedback: dict[str, Any] = field(default_factory=dict)
    score_value: int | None = None
    entry: dict[str, Any] = field(default_factory=dict)
    log_id: str | None = None
    trace_id: str | None = None
    target: Any = None
    target_kind: str | None = None
    payload_path: str | None = None
    recorded: bool = False
    payload_written: bool = False
    reason_text: str | None = None

    @property
    def properties(self) -> dict[str, Any]:
        """Alias of portkey_metadata (metadata plus the feedback score field)."""
        return self.portkey_metadata

    @property
    def valid(self) -> bool:
        return bool(self.verification.valid)

    @property
    def reason(self) -> str:
        return self.verification.reason

    @property
    def receipt_sha256(self) -> str | None:
        return self.verification.receipt_sha256

    @property
    def key_id(self) -> str | None:
        return self.verification.key_id

    @property
    def attachment_path(self) -> str | None:
        return self.payload_path


def classify_target(target: Any) -> str | None:
    """Classify a Portkey logging target.

    Returns 'http' (PortkeyFeedbackClient), 'dict', 'list', 'logger' (object with
    log/record/add_feedback/feedback), 'properties' (object exposing metadata or
    properties dicts), 'callable', or None.
    """
    if target is None:
        return None
    if isinstance(target, PortkeyFeedbackClient):
        return "http"
    if isinstance(target, dict):
        return "dict"
    if isinstance(target, list):
        return "list"
    for name in ("log", "record", "add_feedback", "feedback"):
        if callable(getattr(target, name, None)):
            return "logger"
    if isinstance(getattr(target, "metadata", None), dict) or isinstance(
        getattr(target, "properties", None), dict
    ):
        return "properties"
    if callable(target):
        return "callable"
    return None


def _log_to_logger(target: Any, entry: dict[str, Any]) -> tuple[bool, Any]:
    for name in ("log", "record", "add_feedback", "feedback"):
        if callable(getattr(target, name, None)):
            called, result = safe_call(target, name, dict(entry))
            if called:
                return True, result
            called, result = safe_call(target, name, entry=dict(entry))
            if called:
                return True, result
    return False, None


def _merge_metadata_obj(target: Any, values: Mapping[str, Any]) -> bool:
    wrote = False
    for name in ("metadata", "properties"):
        current = getattr(target, name, None)
        if isinstance(current, dict):
            try:
                current.update(values)
                wrote = True
            except Exception:  # noqa: BLE001, S110 - read-only duck-typed mapping
                pass
    return wrote


def build_record(
    receipt: Mapping[str, Any] | None,
    *,
    receipt_sha256: str | None = None,
    public_key: Any = None,
    verification: ReceiptVerificationResult | None = None,
    verify: bool = True,
    inputs: Any = None,
    outputs: Any = None,
    model: str | None = None,
    response_id: str | None = None,
    trace_id: str | None = None,
    attach_receipt: bool = False,
    extra_metadata: Mapping[str, Any] | None = None,
    secrets: Any = None,
) -> PortkeyRecordResult:
    """Verify a receipt offline and build the Portkey metadata, feedback, and entry."""
    if verification is None:
        if verify:
            verification = verify_receipt(
                receipt, public_key=public_key, expected_sha256=receipt_sha256
            )
        else:
            verification = ReceiptVerificationResult(
                valid=False,
                reason="verification_disabled",
                receipt_sha256=receipt_sha256,
                key_id=(
                    str(receipt.get("key_id"))
                    if isinstance(receipt, Mapping) and receipt.get("key_id")
                    else None
                ),
            )

    meta = receipt_metadata(receipt, verification, receipt_sha256=receipt_sha256, verify=verify)
    key_scrub = secrets_scrubber(secrets)
    scrub_all = _combine_scrubbers(_secret_scrubber(receipt), key_scrub)
    extra = sanitize_metadata(dict(extra_metadata), scrub=scrub_all) if extra_metadata else {}
    portkey_metadata: dict[str, Any] = {}
    if isinstance(extra, dict):
        portkey_metadata.update(extra)
    portkey_metadata.update(meta)

    score_value: int | None = None
    reason_text: str | None = None
    if verify:
        score_value = 1 if verification.valid else 0
        if not verification.valid:
            reason_text = _sanitize_str(str(verification.reason), _secret_scrubber(receipt))
    if score_value is not None:
        portkey_metadata[SCORE_RECEIPT_VERIFIED] = score_value

    present = isinstance(receipt, Mapping) and bool(receipt)
    digest = meta.get(KEY_RECEIPT_SHA256) or None
    payload_path = canonical_payload_path(digest) if (attach_receipt and present) else None
    payload_content = payload_receipt(receipt) if (payload_path and present) else None  # type: ignore[arg-type]

    clean_trace = _sanitize_str(str(trace_id), scrub_all) if trace_id else None
    feedback = build_feedback(
        portkey_metadata, score_value if score_value is not None else 0, trace_id=clean_trace
    )

    if key_scrub is not None:
        meta = sanitize_metadata(meta, drop_signature=False, scrub=key_scrub)
        if reason_text:
            reason_text = _sanitize_str(reason_text, key_scrub)

    entry: dict[str, Any] = {"metadata": dict(portkey_metadata), "feedback": plain(feedback)}
    if clean_trace:
        entry["trace_id"] = clean_trace
    if response_id:
        entry["response_id"] = _sanitize_str(str(response_id), scrub_all)
    if model:
        entry["model"] = str(model)
    if reason_text:
        entry["feedback_reason"] = reason_text
    if inputs is not None:
        entry["request"] = sanitize_metadata(plain(inputs), scrub=scrub_all)
    if outputs is not None:
        entry["response"] = sanitize_metadata(plain(outputs), scrub=scrub_all)
    if payload_path is not None and payload_content is not None:
        entry["payloads"] = {payload_path: sanitize_metadata(payload_content, scrub=key_scrub)}

    return PortkeyRecordResult(
        verification=verification,
        metadata=meta,
        portkey_metadata=portkey_metadata,
        feedback=feedback,
        score_value=score_value,
        entry=entry,
        trace_id=clean_trace,
        payload_path=payload_path,
        reason_text=reason_text,
    )


def deliver_record(result: PortkeyRecordResult, target: Any) -> PortkeyRecordResult:
    """Write a built record to a synchronous logging target."""
    entry = result.entry
    payload_path = result.payload_path
    kind = classify_target(target)
    result.target = target
    result.target_kind = kind
    if kind == "http":
        result.recorded = bool(target.log(entry))
        result.payload_written = result.recorded and payload_path is not None
    elif kind == "logger":
        called, log_id = _log_to_logger(target, entry)
        result.recorded = called
        result.log_id = str(log_id) if isinstance(log_id, str) else None
        result.payload_written = called and payload_path is not None
    elif kind == "callable":
        try:
            target(dict(entry))
            result.recorded = True
            result.payload_written = payload_path is not None
        except Exception:  # noqa: BLE001 - duck-typed target
            result.recorded = False
    elif kind == "dict":
        rows = target.setdefault("logs", [])
        if isinstance(rows, list):
            rows.append(plain(entry))
            result.recorded = True
            result.payload_written = payload_path is not None
        meta = target.setdefault("metadata", {})
        if isinstance(meta, dict):
            meta.update(entry["metadata"])
    elif kind == "list":
        target.append(plain(entry))
        result.recorded = True
        result.payload_written = payload_path is not None
    elif kind == "properties":
        values = dict(entry["metadata"])
        if payload_path is not None and "payloads" in entry:
            values[payload_path] = dict(entry["payloads"][payload_path])
        result.recorded = _merge_metadata_obj(target, values)
        result.payload_written = result.recorded and payload_path is not None
    return result


def enforce_strict(result: PortkeyRecordResult, strict_receipts: bool) -> None:
    """Raise IdemcoreReceiptError after recording when strict mode fails."""
    if strict_receipts and not result.verification.valid:
        from .client import IdemcoreReceiptError

        raise IdemcoreReceiptError(
            f"Idemcore receipt verification failed: {result.verification.reason}",
            verification=result.verification,
        )


def record_receipt_in_portkey(
    target: Any,
    receipt: Mapping[str, Any] | None,
    *,
    strict_receipts: bool = False,
    **kwargs: Any,
) -> PortkeyRecordResult:
    """Verify an Idemcore receipt offline and record it on a Portkey target.

    Records idemcore.receipt.present, idemcore.receipt.sha256,
    idemcore.receipt.verified, idemcore.receipt.key_id (plus
    idemcore.receipt.reason on failure) in Portkey metadata, the weighted
    feedback idemcore_receipt_verified (value 1 or 0, weight 1.0), and
    optionally the redacted canonical receipt payload receipts/<sha256>.json.

    Targets: FallbackPortkeyLogger or any duck-typed logger with log(),
    record(), add_feedback(), or feedback(); a PortkeyFeedbackClient (HTTP
    POST /v1/feedback); a dict or list collector; an object exposing metadata
    or properties dicts. When target is None, nothing is written.

    With strict_receipts=True the failed metadata and 0 feedback value are
    recorded before IdemcoreReceiptError is raised (fail-closed).
    """
    result = build_record(receipt, **kwargs)
    deliver_record(result, target)
    enforce_strict(result, strict_receipts)
    return result


async def arecord_receipt_in_portkey(
    target: Any,
    receipt: Mapping[str, Any] | None,
    *,
    strict_receipts: bool = False,
    **kwargs: Any,
) -> PortkeyRecordResult:
    """Async variant of record_receipt_in_portkey.

    HTTP PortkeyFeedbackClient targets are posted with their async path; other
    targets are written synchronously.
    """
    import asyncio

    result = await asyncio.to_thread(build_record, receipt, **kwargs)
    if isinstance(target, PortkeyFeedbackClient):
        result.target = target
        result.target_kind = "http"
        result.recorded = bool(await target.alog(result.entry))
        result.payload_written = result.recorded and result.payload_path is not None
    else:
        deliver_record(result, target)
    enforce_strict(result, strict_receipts)
    return result


__all__ = [
    "FEEDBACK_WEIGHT",
    "HEADER_PORTKEY_METADATA",
    "KEY_RECEIPT_KEY_ID",
    "KEY_RECEIPT_PRESENT",
    "KEY_RECEIPT_REASON",
    "KEY_RECEIPT_SHA256",
    "KEY_RECEIPT_VERIFIED",
    "PAYLOAD_CONTENT_TYPE",
    "PAYLOAD_DIR",
    "RECEIPT_METADATA_KEYS",
    "REDACTED",
    "SCORE_RECEIPT_VERIFIED",
    "FallbackPortkeyLogger",
    "PortkeyRecordResult",
    "arecord_receipt_in_portkey",
    "build_feedback",
    "build_record",
    "canonical_payload_path",
    "classify_target",
    "deliver_record",
    "metadata_header_value",
    "payload_receipt",
    "receipt_metadata",
    "record_receipt_in_portkey",
    "redacted_receipt",
    "sanitize_metadata",
    "secrets_scrubber",
]
