"""Receipt metadata, redaction, and TruLens record / feedback recording for the Idemcore TruLens integration."""

from __future__ import annotations

import copy
import json
import re
import threading
from collections.abc import Mapping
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


def build_feedback_entry(
    receipt: Mapping[str, Any] | None,
    verification: ReceiptVerificationResult,
    *,
    receipt_sha256: str | None = None,
    verify: bool = True,
    attach_receipt: bool = False,
    model: str | None = None,
    response_id: str | None = None,
    feedback_name: str | None = None,
    secrets: Any = None,
    extra_metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a redacted feedback entry describing one receipt verification.

    The entry holds redacted metadata, the feedback score
    idemcore_receipt_verified (1.0 verified, 0.0 otherwise), and optionally the
    redacted canonical receipt payload under receipts/<sha256>.json.
    """
    scrub = _combine_scrubbers(_secret_scrubber(receipt), secrets_scrubber(secrets))
    meta = receipt_metadata(receipt, verification, receipt_sha256=receipt_sha256, verify=verify)
    meta = sanitize_metadata(meta, scrub=scrub)
    if extra_metadata:
        cleaned = sanitize_metadata(dict(extra_metadata), scrub=scrub)
        if isinstance(cleaned, dict):
            meta = {**cleaned, **meta}
    entry: dict[str, Any] = {
        "metadata": meta,
        "feedback": {SCORE_RECEIPT_VERIFIED: 1.0 if meta.get(KEY_RECEIPT_VERIFIED) else 0.0},
    }
    if feedback_name is not None:
        entry["feedback_name"] = _sanitize_str(str(feedback_name), scrub)
    if model is not None:
        entry["model"] = _sanitize_str(str(model), scrub)
    if response_id is not None:
        entry["response_id"] = _sanitize_str(str(response_id), scrub)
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


def _write_metadata_attr(obj: Any, metadata: Mapping[str, Any]) -> str | None:
    for name in ("update_metadata", "add_metadata", "set_metadata"):
        if _try_call(obj, name, dict(metadata)):
            return name
    for name in ("metadata", "meta", "attributes"):
        current = getattr(obj, name, None)
        if isinstance(current, dict):
            current.update(metadata)
            return name
        if current is None and hasattr(obj, name):
            try:
                setattr(obj, name, dict(metadata))
                return name
            except Exception:  # noqa: BLE001, S110 - read-only attribute
                pass
    return None


def _write_feedback(obj: Any, score: float, details: Mapping[str, Any]) -> str | None:
    for name in ("add_feedback", "log_feedback", "record_feedback"):
        method = getattr(obj, name, None)
        if not callable(method):
            continue
        for args in (
            (SCORE_RECEIPT_VERIFIED, score, dict(details)),
            (SCORE_RECEIPT_VERIFIED, score),
        ):
            try:
                method(*args)
                return name
            except TypeError:
                continue
            except Exception:  # noqa: BLE001
                break
    current = getattr(obj, "feedback", None)
    if isinstance(current, dict):
        current[SCORE_RECEIPT_VERIFIED] = score
        return "feedback"
    if isinstance(current, list):
        current.append({"name": SCORE_RECEIPT_VERIFIED, "result": score, "meta": dict(details)})
        return "feedback"
    return None


def attach_trulens_entry(target: Any, entry: Mapping[str, Any]) -> list[str]:
    """Attach a redacted feedback entry to a duck-typed TruLens record or recorder.

    Supported targets:
    - FallbackTruLensRecorder or any object with record(), add_record(),
      add_feedback(), log_feedback(), record_feedback(), or log().
    - A TruLens-style record, call, or feedback result: metadata is written
      through update_metadata() / add_metadata() or a metadata / meta /
      attributes dict, and the feedback score through add_feedback() or a
      feedback dict or list.
    - A plain dict (metadata merged, feedback score added, entries appended
      under "idemcore.feedback") or a plain list (the entry is appended).
    Returns the names of the places written.
    """
    if target is None:
        return []
    written: list[str] = []
    metadata = dict(entry.get("metadata", {}))
    feedback = dict(entry.get("feedback", {}))
    score = float(feedback.get(SCORE_RECEIPT_VERIFIED, 0.0))
    payloads = dict(entry.get("payloads", {}))
    if isinstance(target, dict):
        target.update(metadata)
        target.update(feedback)
        items = target.setdefault("idemcore.feedback", [])
        if isinstance(items, list):
            items.append(copy.deepcopy(dict(entry)))
        if payloads:
            store = target.setdefault("idemcore.receipts", {})
            if isinstance(store, dict):
                store.update(payloads)
        return ["dict"]
    if isinstance(target, list):
        target.append(copy.deepcopy(dict(entry)))
        return ["list"]
    if isinstance(target, FallbackTruLensRecorder):
        target.record(dict(entry))
        return ["record"]
    for name in ("add_record", "add_entry"):
        if _try_call(target, name, copy.deepcopy(dict(entry))):
            return [name]
    meta_place = _write_metadata_attr(target, metadata)
    if meta_place is not None:
        written.append(meta_place)
    else:
        record = getattr(target, "record", None)
        if record is not None and not callable(record) and record is not target:
            nested = _write_metadata_attr(record, metadata)
            if nested is not None:
                written.append(f"record.{nested}")
    fb_place = _write_feedback(target, score, metadata)
    if fb_place is not None:
        written.append(fb_place)
    if not written:
        for name in ("record", "log"):
            if _try_call(target, name, copy.deepcopy(dict(entry))):
                written.append(name)
                break
    if payloads:
        for name in ("payloads", "attachments", "idemcore_receipts"):
            store = getattr(target, name, None)
            if isinstance(store, dict):
                store.update(payloads)
                written.append(name)
                break
    return written


class FallbackTruLensRecorder:
    """In-memory recorder of redacted Idemcore receipt metadata and feedback scores."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._records: list[dict[str, Any]] = []

    def record(self, entry: Mapping[str, Any]) -> None:
        with self._lock:
            self._records.append(copy.deepcopy(dict(entry)))

    log = record
    add_record = record
    add_entry = record

    def add_feedback(
        self, name: str, score: float, details: Mapping[str, Any] | None = None
    ) -> None:
        with self._lock:
            self._records.append(
                {
                    "metadata": copy.deepcopy(dict(details or {})),
                    "feedback": {str(name): float(score)},
                }
            )

    @property
    def records(self) -> list[dict[str, Any]]:
        with self._lock:
            return copy.deepcopy(self._records)

    @property
    def metadata(self) -> dict[str, Any]:
        """Metadata of the most recent record (empty dict when none)."""
        with self._lock:
            if not self._records:
                return {}
            return copy.deepcopy(dict(self._records[-1].get("metadata", {})))

    @property
    def scores(self) -> list[float]:
        with self._lock:
            return [
                float(r.get("feedback", {}).get(SCORE_RECEIPT_VERIFIED, 0.0)) for r in self._records
            ]

    def clear(self) -> None:
        with self._lock:
            self._records.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._records)


__all__ = [
    "KEY_RECEIPT_KEY_ID",
    "KEY_RECEIPT_PRESENT",
    "KEY_RECEIPT_REASON",
    "KEY_RECEIPT_SHA256",
    "KEY_RECEIPT_VERIFIED",
    "RECEIPT_METADATA_KEYS",
    "SCORE_RECEIPT_VERIFIED",
    "FallbackTruLensRecorder",
    "attach_trulens_entry",
    "build_feedback_entry",
    "canonical_payload_path",
    "payload_receipt",
    "receipt_metadata",
    "redacted_receipt",
    "sanitize_metadata",
    "secrets_scrubber",
]
