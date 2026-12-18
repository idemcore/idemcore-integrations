"""Record Idemcore signed-receipt metadata and verification scores on Langfuse objects."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from ._langfuse import observation_ids, safe_call
from .receipts import (
    ReceiptVerificationResult,
    compute_receipt_sha256,
    verify_receipt,
)

META_RECEIPT_PRESENT = "idemcore_receipt_present"
META_RECEIPT_SHA256 = "idemcore_receipt_sha256"
META_RECEIPT_VERIFIED = "idemcore_receipt_verified"
META_RECEIPT_KEY_ID = "idemcore_receipt_key_id"
META_RECEIPT_REASON = "idemcore_receipt_reason"
SCORE_RECEIPT_VERIFIED = "idemcore_receipt_verified"

RECEIPT_METADATA_KEYS: tuple[str, ...] = (
    META_RECEIPT_PRESENT,
    META_RECEIPT_SHA256,
    META_RECEIPT_VERIFIED,
    META_RECEIPT_KEY_ID,
    META_RECEIPT_REASON,
)

_SENSITIVE_KEY = re.compile(
    r"(api[_-]?key|authorization|auth[_-]?token|secret|password|passwd|signature|"
    r"public[_-]?key|private[_-]?key|bearer|credential|access[_-]?token|"
    r"compute|internal|hardware|device|backend[_-]?id|node[_-]?id|host[_-]?id)",
    re.IGNORECASE,
)
_SENSITIVE_VALUE = re.compile(
    r"(bearer\s+\S+|\b(?:ick|ictk|idsa|idt|idc_live)_[A-Za-z0-9]{12,}\b)", re.IGNORECASE
)
REDACTED = "[redacted]"


def sanitize_metadata(value: Any, _depth: int = 0) -> Any:
    """Return a copy of ``value`` with secret-looking keys and values removed.

    Keys that look like API keys, authorization headers, signatures, public or
    private keys, or internal compute fields are dropped. String values that
    look like bearer tokens or Idemcore credentials are replaced.
    """
    if _depth > 12:
        return None
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for key, item in value.items():
            if _SENSITIVE_KEY.search(str(key)):
                continue
            out[str(key)] = sanitize_metadata(item, _depth + 1)
        return out
    if isinstance(value, (list, tuple)):
        return [sanitize_metadata(item, _depth + 1) for item in value]
    if isinstance(value, str):
        return _SENSITIVE_VALUE.sub(REDACTED, value)
    if value is None or isinstance(value, (bool, int, float)):
        return value
    return str(value)


def receipt_metadata(
    receipt: Mapping[str, Any] | None,
    verification: ReceiptVerificationResult,
    *,
    receipt_sha256: str | None = None,
    verified: bool | None = None,
) -> dict[str, Any]:
    """Build the Idemcore receipt metadata attached to a Langfuse generation."""
    present = isinstance(receipt, Mapping) and bool(receipt)
    digest = receipt_sha256 or verification.receipt_sha256
    if digest is None and present:
        digest = compute_receipt_sha256(receipt)  # type: ignore[arg-type]
    is_verified = bool(verification.valid) if verified is None else bool(verified)
    metadata: dict[str, Any] = {
        META_RECEIPT_PRESENT: bool(present),
        META_RECEIPT_SHA256: digest if present else None,
        META_RECEIPT_VERIFIED: is_verified,
        META_RECEIPT_KEY_ID: verification.key_id if present else None,
    }
    if not is_verified:
        metadata[META_RECEIPT_REASON] = verification.reason
    return metadata


def _merge_metadata(target: Any, metadata: Mapping[str, Any]) -> bool:
    """Write metadata onto a duck-typed Langfuse observation. Returns True on success."""
    if target is None:
        return False
    if isinstance(target, dict):
        existing = target.get("metadata")
        merged = dict(existing) if isinstance(existing, Mapping) else {}
        merged.update(metadata)
        target["metadata"] = merged
        return True
    if callable(getattr(target, "update", None)):
        try:
            target.update(metadata=dict(metadata))
            return True
        except TypeError:
            pass
    existing = getattr(target, "metadata", None)
    if isinstance(existing, dict):
        existing.update(metadata)
        return True
    try:
        target.metadata = dict(metadata)
        return True
    except Exception:  # noqa: BLE001 - duck-typed object may reject attributes
        return False


def _record_score(
    target: Any,
    *,
    name: str,
    value: float,
    comment: str | None,
    langfuse: Any = None,
) -> bool:
    kwargs: dict[str, Any] = {"name": name, "value": value, "data_type": "NUMERIC"}
    if comment:
        kwargs["comment"] = comment
    if isinstance(target, dict):
        scores = target.setdefault("scores", [])
        if isinstance(scores, list):
            scores.append({k: v for k, v in kwargs.items()})
            return True
    if target is not None and callable(getattr(target, "score", None)):
        safe_call(target, "score", **kwargs)
        return True
    if langfuse is not None and callable(getattr(langfuse, "score", None)):
        trace_id, obs_id = observation_ids(target)
        extra: dict[str, Any] = {}
        if trace_id is not None:
            extra["trace_id"] = trace_id
        if obs_id is not None and obs_id != trace_id:
            extra["observation_id"] = obs_id
        safe_call(langfuse, "score", **kwargs, **extra)
        return True
    return False


def record_receipt_on_generation(
    generation: Any,
    receipt: Mapping[str, Any] | None,
    *,
    receipt_sha256: str | None = None,
    public_key: Any = None,
    verify: bool = True,
    langfuse: Any = None,
    trace: Any = None,
    extra_metadata: Mapping[str, Any] | None = None,
    record_score: bool = True,
) -> ReceiptVerificationResult:
    """Attach Idemcore receipt metadata and a verification score to a Langfuse object.

    ``generation`` may be a duck-typed Langfuse generation, trace, span, or a
    plain ``dict``. Metadata keys: ``idemcore_receipt_present``,
    ``idemcore_receipt_sha256``, ``idemcore_receipt_verified``,
    ``idemcore_receipt_key_id`` (plus ``idemcore_receipt_reason`` on failure).
    A numeric score named ``idemcore_receipt_verified`` is recorded with value
    ``1.0`` when the receipt verifies and ``0.0`` when it is missing,
    malformed, or tampered; the score goes to ``generation.score`` when
    available, otherwise to ``trace.score`` or ``langfuse.score``.

    If ``generation`` is ``None`` and ``trace`` or ``langfuse`` is given, a new
    generation is created on that object. Secrets are never written.
    """
    if generation is None:
        creator = trace if trace is not None else langfuse
        if creator is not None:
            generation = safe_call(creator, "generation", name="idemcore.chat")
            if generation is None and creator is not trace and trace is not None:
                generation = safe_call(trace, "generation", name="idemcore.chat")

    if verify:
        verification = verify_receipt(
            receipt,
            public_key=public_key,
            expected_sha256=receipt_sha256 if isinstance(receipt, Mapping) and receipt else None,
        )
        verified = bool(verification.valid)
    else:
        present = isinstance(receipt, Mapping) and bool(receipt)
        digest = receipt_sha256
        if digest is None and present:
            digest = compute_receipt_sha256(receipt)  # type: ignore[arg-type]
        key_id_val = receipt.get("key_id") if present else None  # type: ignore[union-attr]
        verification = ReceiptVerificationResult(
            valid=False,
            reason="not_verified",
            receipt_sha256=digest,
            key_id=str(key_id_val) if key_id_val is not None else None,
        )
        verified = False

    metadata = receipt_metadata(receipt, verification, receipt_sha256=receipt_sha256)
    if not verify:
        metadata[META_RECEIPT_VERIFIED] = None
        metadata.pop(META_RECEIPT_REASON, None)
    if extra_metadata:
        clean = sanitize_metadata(extra_metadata)
        if isinstance(clean, dict):
            metadata = {**clean, **metadata}
    _merge_metadata(generation, sanitize_metadata(metadata))

    if record_score and verify:
        comment = None if verified else f"receipt verification failed: {verification.reason}"
        value = 1.0 if verified else 0.0
        recorded = _record_score(
            generation,
            name=SCORE_RECEIPT_VERIFIED,
            value=value,
            comment=comment,
            langfuse=None,
        )
        if not recorded and trace is not None and trace is not generation:
            recorded = _record_score(
                trace, name=SCORE_RECEIPT_VERIFIED, value=value, comment=comment, langfuse=None
            )
        if not recorded and langfuse is not None:
            _record_score(
                generation if generation is not None else trace,
                name=SCORE_RECEIPT_VERIFIED,
                value=value,
                comment=comment,
                langfuse=langfuse,
            )
    return verification


__all__ = [
    "META_RECEIPT_KEY_ID",
    "META_RECEIPT_PRESENT",
    "META_RECEIPT_REASON",
    "META_RECEIPT_SHA256",
    "META_RECEIPT_VERIFIED",
    "RECEIPT_METADATA_KEYS",
    "SCORE_RECEIPT_VERIFIED",
    "receipt_metadata",
    "record_receipt_on_generation",
    "sanitize_metadata",
]
