"""Record Idemcore signed-receipt tags, span attributes, metrics, and artifacts in MLflow."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from ._mlflow import safe_call, try_call
from .receipts import (
    ReceiptVerificationResult,
    canonical_receipt_bytes,
    compute_receipt_sha256,
    verify_receipt,
)

TAG_RECEIPT_PRESENT = "idemcore.receipt.present"
TAG_RECEIPT_SHA256 = "idemcore.receipt.sha256"
TAG_RECEIPT_VERIFIED = "idemcore.receipt.verified"
TAG_RECEIPT_KEY_ID = "idemcore.receipt.key_id"
TAG_RECEIPT_REASON = "idemcore.receipt.reason"
METRIC_RECEIPT_VERIFIED = "idemcore_receipt_verified"
ARTIFACT_DIR = "receipts"

RECEIPT_TAG_KEYS: tuple[str, ...] = (
    TAG_RECEIPT_PRESENT,
    TAG_RECEIPT_SHA256,
    TAG_RECEIPT_VERIFIED,
    TAG_RECEIPT_KEY_ID,
    TAG_RECEIPT_REASON,
)

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

_SENSITIVE_KEY = re.compile(
    r"(api[_-]?key|authorization|auth[_-]?token|secret|password|passwd|"
    r"private[_-]?key|bearer|credential|access[_-]?token|"
    r"compute|internal|hardware|device|backend[_-]?id|node[_-]?id|host[_-]?id)",
    re.IGNORECASE,
)
_SIGNATURE_OR_KEY = re.compile(r"(signature|^sig$|public[_-]?key)", re.IGNORECASE)
_SENSITIVE_VALUE = re.compile(
    r"(bearer\s+\S+|\b(?:ick|ictk|idsa|idt|idc_live)_[A-Za-z0-9]{12,}\b)", re.IGNORECASE
)
REDACTED = "[redacted]"


def sanitize_metadata(value: Any, _depth: int = 0, *, drop_signature: bool = True) -> Any:
    """Return a copy of value with secret-looking keys and values removed.

    Keys that look like API keys, authorization headers, private keys, or
    internal compute fields are dropped. Receipt signatures and public keys are
    dropped too when drop_signature is true (the default for tags, span
    attributes, metrics, and inputs/outputs). String values that look like
    bearer tokens or Idemcore credentials are replaced.
    """
    if _depth > 12:
        return None
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for key, item in value.items():
            name = str(key)
            if _SENSITIVE_KEY.search(name):
                continue
            if drop_signature and _SIGNATURE_OR_KEY.search(name):
                continue
            out[name] = sanitize_metadata(item, _depth + 1, drop_signature=drop_signature)
        return out
    if isinstance(value, (list, tuple)):
        return [
            sanitize_metadata(item, _depth + 1, drop_signature=drop_signature) for item in value
        ]
    if isinstance(value, str):
        return _SENSITIVE_VALUE.sub(REDACTED, value)
    if value is None or isinstance(value, (bool, int, float)):
        return value
    return str(value)


@dataclass
class MlflowRecordResult:
    """What record_receipt_in_mlflow wrote."""

    verification: ReceiptVerificationResult
    tags: dict[str, str] = field(default_factory=dict)
    metric_value: float | None = None
    artifact_path: str | None = None
    tags_written: bool = False
    span_written: bool = False
    metric_written: bool = False
    artifact_written: bool = False


def receipt_tags(
    receipt: Mapping[str, Any] | None,
    verification: ReceiptVerificationResult,
    *,
    receipt_sha256: str | None = None,
    verify: bool = True,
) -> dict[str, str]:
    """Build the Idemcore receipt tags / span attributes (string values)."""
    present = isinstance(receipt, Mapping) and bool(receipt)
    digest = receipt_sha256 or verification.receipt_sha256
    if digest is None and present:
        digest = compute_receipt_sha256(receipt)  # type: ignore[arg-type]
    tags: dict[str, str] = {
        TAG_RECEIPT_PRESENT: "true" if present else "false",
        TAG_RECEIPT_SHA256: str(digest) if present and digest else "",
        TAG_RECEIPT_VERIFIED: ("true" if verification.valid else "false") if verify else "",
        TAG_RECEIPT_KEY_ID: str(verification.key_id) if present and verification.key_id else "",
    }
    if verify and not verification.valid:
        tags[TAG_RECEIPT_REASON] = str(verification.reason)
    return {k: _SENSITIVE_VALUE.sub(REDACTED, v) for k, v in tags.items()}


def _active_run_id(target: Any) -> str | None:
    run = safe_call(target, "active_run")
    if run is None:
        return None
    rid = getattr(run, "run_id", None)
    if rid is None:
        info = getattr(run, "info", None)
        rid = getattr(info, "run_id", None) if info is not None else None
        if rid is None and isinstance(info, Mapping):
            rid = info.get("run_id")
    return str(rid) if rid is not None else None


def _is_client_style(target: Any) -> bool:
    """MlflowClient instances need a run id; the mlflow module uses the active run."""
    return type(target).__name__ == "MlflowClient" or (
        not callable(getattr(target, "active_run", None))
        and callable(getattr(target, "get_run", None))
    )


def _write_tags(target: Any, tags: Mapping[str, str], run_id: str | None) -> bool:
    if target is None:
        return False
    if isinstance(target, dict):
        existing = target.setdefault("tags", {})
        if isinstance(existing, dict):
            existing.update(tags)
            return True
        return False
    rid = run_id or _active_run_id(target)
    if _is_client_style(target):
        if rid is None:
            return False
        if try_call(target, "set_tags", ((rid, dict(tags)), {})):
            return True
        return all(try_call(target, "set_tag", ((rid, k, v), {})) for k, v in tags.items())
    if try_call(target, "set_tags", ((dict(tags),), {})):
        return True
    if rid is not None and try_call(target, "set_tags", ((rid, dict(tags)), {})):
        return True
    ok = False
    for key, value in tags.items():
        if (
            try_call(target, "set_tag", ((key, value), {}))
            or rid is not None
            and try_call(target, "set_tag", ((rid, key, value), {}))
        ):
            ok = True
    return ok


def _write_span(span: Any, attributes: Mapping[str, Any]) -> bool:
    if span is None:
        return False
    attrs = dict(attributes)
    if isinstance(span, dict):
        existing = span.setdefault("attributes", {})
        if isinstance(existing, dict):
            existing.update(attrs)
            return True
        return False
    if try_call(span, "set_attributes", ((attrs,), {})):
        return True
    ok = False
    for key, value in attrs.items():
        if try_call(span, "set_attribute", ((key, value), {})):
            ok = True
    return ok


def _write_metric(
    target: Any, name: str, value: float, run_id: str | None, step: int | None
) -> bool:
    if target is None:
        return False
    if isinstance(target, dict):
        metrics = target.setdefault("metrics", [])
        if isinstance(metrics, list):
            metrics.append({"key": name, "value": value, "step": step})
            return True
        return False
    kwargs: dict[str, Any] = {"step": step} if step is not None else {}
    rid = run_id or _active_run_id(target)
    if _is_client_style(target):
        if rid is None:
            return False
        return try_call(target, "log_metric", ((rid, name, value), kwargs))
    if try_call(target, "log_metric", ((name, value), kwargs)):
        return True
    if rid is not None:
        return try_call(target, "log_metric", ((rid, name, value), kwargs))
    return False


def artifact_receipt(receipt: Mapping[str, Any]) -> dict[str, Any]:
    """Return the canonical receipt content for the optional artifact.

    The artifact holds the canonical receipt payload: the signed fields in
    canonical form, without the raw signature or the embedded public key.
    The file name receipts/<sha256>.json carries the canonical SHA-256 digest
    of the full receipt. The signature itself stays in the receipt ledger and
    the optional JSONL receipt log, where the receipt can be verified offline.
    """
    payload = json.loads(canonical_receipt_bytes(receipt).decode("utf-8"))
    cleaned = sanitize_metadata(payload)
    return cleaned if isinstance(cleaned, dict) else {}


def _write_artifact(target: Any, path: str, content: Mapping[str, Any], run_id: str | None) -> bool:
    if target is None:
        return False
    text = json.dumps(content, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    if isinstance(target, dict):
        artifacts = target.setdefault("artifacts", {})
        if isinstance(artifacts, dict):
            artifacts[path] = json.loads(text)
            return True
        return False
    rid = run_id or _active_run_id(target)
    if _is_client_style(target):
        if rid is None:
            return False
        return try_call(
            target, "log_dict", ((rid, dict(content), path), {}), ((rid, text, path), {})
        ) or try_call(target, "log_text", ((rid, text, path), {}))
    if try_call(target, "log_dict", ((dict(content), path), {})):
        return True
    if try_call(target, "log_text", ((text, path), {})):
        return True
    if rid is not None:
        return try_call(target, "log_dict", ((rid, dict(content), path), {})) or try_call(
            target, "log_text", ((rid, text, path), {})
        )
    return False


def canonical_artifact_path(digest: str | None) -> str | None:
    """Return receipts/<sha256>.json when digest is a valid lowercase hex SHA-256."""
    if not isinstance(digest, str):
        return None
    normalized = digest.strip().lower()
    if not _SHA256_RE.match(normalized):
        return None
    return f"{ARTIFACT_DIR}/{normalized}.json"


def record_receipt_in_mlflow(
    mlflow_target: Any,
    receipt: Mapping[str, Any] | None,
    *,
    receipt_sha256: str | None = None,
    public_key: Any = None,
    verify: bool = True,
    span: Any = None,
    run_id: str | None = None,
    step: int | None = None,
    log_tags: bool = True,
    log_metric: bool = True,
    log_artifact: bool = False,
) -> ReceiptVerificationResult:
    """Record an Idemcore receipt on a duck-typed MLflow module, client, or span.

    mlflow_target may be the mlflow module, an MlflowClient, a
    FallbackMlflowClient, a plain dict, or None (span-only recording).

    Writes run tags (and span attributes when a span is given):
    idemcore.receipt.present, idemcore.receipt.sha256,
    idemcore.receipt.verified, idemcore.receipt.key_id, plus
    idemcore.receipt.reason when verification fails. Records the numeric metric
    idemcore_receipt_verified: 1.0 when verified, 0.0 when the receipt is
    missing, malformed, or tampered. With log_artifact=True and a present
    receipt with a valid digest, logs receipts/<sha256>.json.

    API keys, authorization headers, and internal compute fields are never
    written. Returns the verification result.
    """
    if verify:
        verification = verify_receipt(
            receipt,
            public_key=public_key,
            expected_sha256=receipt_sha256 if isinstance(receipt, Mapping) and receipt else None,
        )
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

    tags = receipt_tags(receipt, verification, receipt_sha256=receipt_sha256, verify=verify)
    target_span = span
    if target_span is None and mlflow_target is not None:
        target_span = safe_call(mlflow_target, "get_current_active_span")

    if log_tags:
        _write_tags(mlflow_target, tags, run_id)
    _write_span(target_span, tags)

    if log_metric and verify:
        value = 1.0 if verification.valid else 0.0
        wrote = _write_metric(mlflow_target, METRIC_RECEIPT_VERIFIED, value, run_id, step)
        if not wrote and target_span is not None:
            _write_span(target_span, {METRIC_RECEIPT_VERIFIED: value})

    if log_artifact and isinstance(receipt, Mapping) and receipt:
        digest = verification.receipt_sha256 or compute_receipt_sha256(receipt)
        path = canonical_artifact_path(digest)
        if path is not None:
            _write_artifact(mlflow_target, path, artifact_receipt(receipt), run_id)
    return verification


__all__ = [
    "ARTIFACT_DIR",
    "METRIC_RECEIPT_VERIFIED",
    "RECEIPT_TAG_KEYS",
    "TAG_RECEIPT_KEY_ID",
    "TAG_RECEIPT_PRESENT",
    "TAG_RECEIPT_REASON",
    "TAG_RECEIPT_SHA256",
    "TAG_RECEIPT_VERIFIED",
    "MlflowRecordResult",
    "artifact_receipt",
    "canonical_artifact_path",
    "receipt_tags",
    "record_receipt_in_mlflow",
    "sanitize_metadata",
]

# Referenced to keep canonical serialization available to callers importing from recording.
