"""Record Idemcore signed-receipt metadata, scores, and attachments in Braintrust."""

from __future__ import annotations

import copy
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from ._braintrust import FallbackAttachment, FallbackBraintrustClient, safe_call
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
DEFAULT_SPAN_NAME = "idemcore.chat"
RECEIPT_ATTACHMENT_KEY = "idemcore_receipt"
ATTACHMENT_CONTENT_TYPE = "application/json"
ARTIFACT_DIR = "receipts"
ARTIFACT_TYPE = "idemcore-receipt"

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
    r"private[_-]?key|bearer|credential|access[_-]?token|"
    r"compute|internal|hardware|device|backend[_-]?id|node[_-]?id|host[_-]?id)",
    re.IGNORECASE,
)
_SIGNATURE_OR_KEY = re.compile(r"(signature|^sig$|public[_-]?key)", re.IGNORECASE)
_SENSITIVE_VALUE = re.compile(
    r"(bearer\s+\S+|\b(?:ick|ictk|idsa|idt|idc_live|wandb|braintrust)_[A-Za-z0-9_-]{12,}\b"
    r"|\bsk-[A-Za-z0-9_-]{12,}\b)",
    re.IGNORECASE,
)
REDACTED = "[redacted]"
_MAX_DEPTH = 16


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


def canonical_artifact_path(digest: str | None) -> str | None:
    """Return receipts/<sha256>.json when digest is a valid 64-hex SHA-256."""
    if not isinstance(digest, str):
        return None
    normalized = digest.strip().lower()
    if not _SHA256_RE.match(normalized):
        return None
    return f"{ARTIFACT_DIR}/{normalized}.json"


def artifact_receipt(receipt: Mapping[str, Any]) -> dict[str, Any]:
    """Return the redacted canonical receipt content for the optional Braintrust attachment.

    The attachment stores the canonical signed payload fields without the raw
    signature, embedded public key, credentials, or internal compute fields.
    The file name receipts/<sha256>.json carries the canonical SHA-256 digest
    of the receipt. The raw signature stays in the in-memory ReceiptLedger and
    optional JSONL receipt log for offline verification.
    """
    payload = json.loads(canonical_receipt_bytes(receipt).decode("utf-8"))
    cleaned = sanitize_metadata(payload, drop_signature=True, scrub=_secret_scrubber(receipt))
    return cleaned if isinstance(cleaned, dict) else {}


redacted_receipt = artifact_receipt


def receipt_metadata(
    receipt: Mapping[str, Any] | None,
    verification: ReceiptVerificationResult,
    *,
    receipt_sha256: str | None = None,
    verify: bool = True,
) -> dict[str, Any]:
    """Build Idemcore receipt metadata fields for Braintrust span and eval metadata."""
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


@dataclass
class BraintrustRecordResult:
    """Outcome of recording an Idemcore receipt in Braintrust."""

    verification: ReceiptVerificationResult
    metadata: dict[str, Any] = field(default_factory=dict)
    scores: dict[str, float] = field(default_factory=dict)
    score_value: float | None = None
    span: Any = None
    span_id: str | None = None
    attachment_path: str | None = None
    logged: bool = False
    attachment_written: bool = False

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


def _log_event(target: Any, event: dict[str, Any]) -> bool:
    if target is None:
        return False
    if isinstance(target, dict):
        rows = target.setdefault("rows", [])
        if isinstance(rows, list):
            rows.append(copy.deepcopy(event))
            return True
        return False
    log = getattr(target, "log", None)
    if not callable(log):
        return False
    try:
        log(**event)
        return True
    except TypeError:
        pass
    except Exception:  # noqa: BLE001 - duck-typed target may fail in many ways
        return False
    try:
        log(dict(event))
        return True
    except Exception:  # noqa: BLE001
        return False


def _make_attachment(target: Any, text: str, filename: str) -> Any:
    if isinstance(target, dict):
        return {"filename": filename, "content_type": ATTACHMENT_CONTENT_TYPE, "data": text}
    cls: Any = None
    if isinstance(target, FallbackBraintrustClient):
        cls = FallbackAttachment
    else:
        try:
            import braintrust  # type: ignore[import-not-found]

            cls = braintrust.Attachment
        except Exception:  # noqa: BLE001 - optional SDK
            cls = None
    if callable(cls):
        try:
            return cls(data=text, filename=filename, content_type=ATTACHMENT_CONTENT_TYPE)
        except Exception:  # noqa: BLE001, S110 - fall back to plain structure
            pass
    return FallbackAttachment(data=text, filename=filename, content_type=ATTACHMENT_CONTENT_TYPE)


def _close_span(span: Any) -> None:
    for method in ("close", "end"):
        fn = getattr(span, method, None)
        if callable(fn):
            try:
                fn()
                return
            except Exception:  # noqa: BLE001, S112
                continue


def record_receipt_in_braintrust(
    braintrust_target: Any,
    receipt: Mapping[str, Any] | None,
    *,
    receipt_sha256: str | None = None,
    public_key: Any = None,
    verify: bool = True,
    verification: ReceiptVerificationResult | None = None,
    input: Any = None,
    output: Any = None,
    expected: Any = None,
    model: str | None = None,
    response_id: str | None = None,
    span_name: str = DEFAULT_SPAN_NAME,
    start_span: bool = True,
    record_score: bool = True,
    attach_receipt: bool = False,
    extra_metadata: Mapping[str, Any] | None = None,
) -> BraintrustRecordResult:
    """Record Idemcore receipt metadata and the verification score in Braintrust.

    braintrust_target may be a Braintrust Experiment, Logger, or Span, the
    braintrust module, a FallbackBraintrustClient, a FallbackSpan, a plain
    dict, or None.

    When the target can start spans and start_span is True, a child span named
    span_name is opened, logged, and closed. Otherwise the event is logged on
    the target itself.

    Records metadata idemcore.receipt.present, idemcore.receipt.sha256,
    idemcore.receipt.verified, idemcore.receipt.key_id (and
    idemcore.receipt.reason on failure), and score idemcore_receipt_verified
    (1.0 when verified, 0.0 when missing, malformed, or tampered). When
    attach_receipt is True, the redacted canonical receipt is attached as
    receipts/<sha256>.json.

    API keys, authorization headers, raw signatures, embedded public keys, and
    internal compute fields are never written.
    """
    if verification is not None:
        ver = verification
    elif verify:
        ver = verify_receipt(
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
        ver = ReceiptVerificationResult(
            valid=False,
            reason="not_verified",
            receipt_sha256=digest,
            key_id=str(key_id_val) if key_id_val is not None else None,
        )

    meta = receipt_metadata(receipt, ver, receipt_sha256=receipt_sha256, verify=verify)
    scrub = _secret_scrubber(receipt)
    if model is not None:
        meta["idemcore.model"] = _sanitize_str(str(model), scrub)
    if response_id is not None:
        meta["idemcore.response_id"] = _sanitize_str(str(response_id), scrub)
    if extra_metadata:
        sanitized_extra = sanitize_metadata(dict(extra_metadata), drop_signature=True, scrub=scrub)
        if isinstance(sanitized_extra, dict):
            for k, v in sanitized_extra.items():
                if k not in RECEIPT_METADATA_KEYS:
                    meta[k] = v

    score_value: float | None = (1.0 if ver.valid else 0.0) if (record_score and verify) else None
    scores: dict[str, float] = (
        {SCORE_RECEIPT_VERIFIED: score_value} if score_value is not None else {}
    )

    result = BraintrustRecordResult(verification=ver, metadata=meta, scores=scores)
    result.score_value = score_value

    event: dict[str, Any] = {"metadata": dict(meta)}
    if scores:
        event["scores"] = dict(scores)
    if input is not None:
        event["input"] = sanitize_metadata(input, drop_signature=True, scrub=scrub)
    if output is not None:
        event["output"] = sanitize_metadata(output, drop_signature=True, scrub=scrub)
    if expected is not None:
        event["expected"] = sanitize_metadata(expected, drop_signature=True, scrub=scrub)

    attachment_path: str | None = None
    if attach_receipt and isinstance(receipt, Mapping) and receipt:
        digest = ver.receipt_sha256 or compute_receipt_sha256(receipt)
        attachment_path = canonical_artifact_path(digest)

    span: Any = None
    if (
        start_span
        and braintrust_target is not None
        and not isinstance(braintrust_target, dict)
        and callable(getattr(braintrust_target, "start_span", None))
    ):
        try:
            span = braintrust_target.start_span(name=span_name)
        except Exception:  # noqa: BLE001 - duck-typed target may fail in many ways
            span = None

    log_target = span if span is not None else braintrust_target

    if attachment_path is not None:
        redacted = artifact_receipt(receipt)  # type: ignore[arg-type]
        text = json.dumps(redacted, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        attachment = _make_attachment(braintrust_target, text, attachment_path)
        out_field = event.get("output")
        if isinstance(out_field, dict):
            out_field = dict(out_field)
            out_field[RECEIPT_ATTACHMENT_KEY] = attachment
        elif out_field is None:
            out_field = {RECEIPT_ATTACHMENT_KEY: attachment}
        else:
            out_field = {"output": out_field, RECEIPT_ATTACHMENT_KEY: attachment}
        event["output"] = out_field
        result.attachment_path = attachment_path

    result.logged = _log_event(log_target, event)
    if attachment_path is not None:
        result.attachment_written = result.logged

    if span is not None:
        result.span = span
        span_id = getattr(span, "id", None)
        result.span_id = str(span_id) if span_id is not None else None
        _close_span(span)

    return result


__all__ = [
    "ARTIFACT_DIR",
    "ATTACHMENT_CONTENT_TYPE",
    "DEFAULT_SPAN_NAME",
    "KEY_RECEIPT_KEY_ID",
    "KEY_RECEIPT_PRESENT",
    "KEY_RECEIPT_REASON",
    "KEY_RECEIPT_SHA256",
    "KEY_RECEIPT_VERIFIED",
    "RECEIPT_ATTACHMENT_KEY",
    "RECEIPT_METADATA_KEYS",
    "REDACTED",
    "SCORE_RECEIPT_VERIFIED",
    "BraintrustRecordResult",
    "artifact_receipt",
    "canonical_artifact_path",
    "receipt_metadata",
    "record_receipt_in_braintrust",
    "redacted_receipt",
    "safe_call",
    "sanitize_metadata",
]
