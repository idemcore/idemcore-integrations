"""Record Idemcore signed-receipt metadata, scores, and payloads in W&B Weave."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from ._weave import plain, safe_call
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
FEEDBACK_TYPE = "idemcore.receipt"
DEFAULT_OP_NAME = "idemcore.chat"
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
    r"private[_-]?key|bearer|credential|access[_-]?token|"
    r"compute|internal|hardware|device|backend[_-]?id|node[_-]?id|host[_-]?id)",
    re.IGNORECASE,
)
_SIGNATURE_OR_KEY = re.compile(r"(signature|^sig$|public[_-]?key)", re.IGNORECASE)
_SENSITIVE_VALUE = re.compile(
    r"(bearer\s+\S+|\b(?:ick|ictk|idsa|idt|idc_live|wandb|braintrust|langsmith|lsv2)_[A-Za-z0-9_-]{12,}\b"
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


def canonical_payload_path(digest: str | None) -> str | None:
    """Return receipts/<sha256>.json when digest is a valid 64-hex SHA-256."""
    if not isinstance(digest, str):
        return None
    normalized = digest.strip().lower()
    if not _SHA256_RE.match(normalized):
        return None
    return f"{PAYLOAD_DIR}/{normalized}.json"


canonical_artifact_path = canonical_payload_path


def payload_receipt(receipt: Mapping[str, Any]) -> dict[str, Any]:
    """Return the redacted canonical receipt content for the optional Weave payload.

    The payload stores the canonical signed payload fields without the raw
    signature, embedded public key, credentials, or internal compute fields.
    The name receipts/<sha256>.json carries the canonical SHA-256 digest of the
    receipt. The raw signature stays in the in-memory ReceiptLedger and optional
    JSONL receipt log for offline verification.
    """
    payload = json.loads(canonical_receipt_bytes(receipt).decode("utf-8"))
    cleaned = sanitize_metadata(payload, drop_signature=True, scrub=_secret_scrubber(receipt))
    return cleaned if isinstance(cleaned, dict) else {}


artifact_receipt = payload_receipt
redacted_receipt = payload_receipt


def receipt_metadata(
    receipt: Mapping[str, Any] | None,
    verification: ReceiptVerificationResult,
    *,
    receipt_sha256: str | None = None,
    verify: bool = True,
) -> dict[str, Any]:
    """Build Idemcore receipt metadata fields for Weave call attributes and summary."""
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
class WeaveRecordResult:
    """Outcome of recording an Idemcore receipt in W&B Weave."""

    verification: ReceiptVerificationResult
    metadata: dict[str, Any] = field(default_factory=dict)
    score_value: float | None = None
    call_id: str | None = None
    trace_id: str | None = None
    call: Any = None
    target: Any = None
    target_kind: str | None = None
    payload_path: str | None = None
    recorded: bool = False
    feedback_recorded: bool = False
    payload_written: bool = False
    feedback_reason: str | None = None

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
    """Classify a duck-typed Weave target as 'client', 'call', 'dict', or None."""
    if target is None:
        return None
    if isinstance(target, dict):
        return "dict"
    if callable(getattr(target, "create_call", None)):
        return "client"
    if (
        hasattr(target, "summary")
        or hasattr(target, "attributes")
        or hasattr(target, "feedback")
        or hasattr(target, "trace_id")
    ):
        return "call"
    return None


def _as_mapping_input(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, Mapping):
        return dict(value)
    if isinstance(value, (list, tuple)):
        return {"messages": list(value)}
    return {"input": value}


def _merge_dict_attr(obj: Any, name: str, values: Mapping[str, Any]) -> bool:
    """Merge values into obj.<name> when it is a dict, creating it when it is None."""
    try:
        current = getattr(obj, name)
    except Exception:  # noqa: BLE001 - attribute may raise on duck-typed objects
        return False
    if isinstance(current, dict):
        try:
            current.update(values)
        except Exception:  # noqa: BLE001 - Weave freezes call attributes after creation
            return all(current.get(k) == v for k, v in values.items())
        return True
    if current is None and hasattr(obj, name):
        try:
            setattr(obj, name, dict(values))
            return True
        except Exception:  # noqa: BLE001
            return False
    return False


def _store_payload(call: Any, path: str, content: dict[str, Any], summary_entry: dict) -> bool:
    stored = False
    payloads = getattr(call, "payloads", None)
    if isinstance(payloads, dict):
        payloads[path] = dict(content)
        stored = True
    if _merge_dict_attr(call, "summary", {path: summary_entry}):
        stored = True
    return stored


def _feedback_target(call: Any) -> Any:
    try:
        return call.feedback
    except Exception:  # noqa: BLE001 - real Weave raises when the call has no id
        return None


def _record_feedback(call: Any, score: float, reason: str | None, metadata: Mapping) -> bool:
    fb = _feedback_target(call)
    if fb is None:
        return False
    payload: dict[str, Any] = {SCORE_RECEIPT_VERIFIED: score}
    for key in RECEIPT_METADATA_KEYS:
        if key in metadata:
            payload[key] = metadata[key]
    if reason:
        payload["reason"] = reason
    called, _ = safe_call(fb, "add", FEEDBACK_TYPE, payload=payload)
    if not called:
        called, _ = safe_call(fb, "add", feedback_type=FEEDBACK_TYPE, payload=payload)
    if reason:
        safe_call(fb, "add_note", reason)
    return called


def _create_call(client: Any, *, op_name: str, inputs: dict, attributes: dict) -> Any:
    called, call = safe_call(
        client,
        "create_call",
        op_name,
        inputs,
        None,
        dict(attributes),
        display_name=op_name,
        use_stack=False,
    )
    if not called:
        called, call = safe_call(
            client, "create_call", op_name, inputs, attributes=dict(attributes)
        )
    if not called:
        called, call = safe_call(client, "create_call", op=op_name, inputs=inputs)
    if not called:
        called, call = safe_call(client, "create_call", op_name, inputs)
    return call if called else None


def _finish_call(client: Any, call: Any, output: Any) -> None:
    called, _ = safe_call(client, "finish_call", call, output)
    if not called:
        called, _ = safe_call(client, "finish_call", call=call, output=output)
    if not called:
        safe_call(call, "finish", output=output)


def _record_on_call(
    call: Any,
    *,
    metadata: dict[str, Any],
    output: Any,
    payload_path: str | None,
    payload_content: dict[str, Any] | None,
    score_value: float | None,
    reason: str | None,
    write_attributes: bool,
    result: WeaveRecordResult,
) -> None:
    wrote = False
    if write_attributes:
        wrote = _merge_dict_attr(call, "attributes", metadata) or wrote
    summary_values = dict(metadata)
    if score_value is not None:
        summary_values[SCORE_RECEIPT_VERIFIED] = score_value
    wrote = _merge_dict_attr(call, "summary", summary_values) or wrote
    if output is not None:
        try:
            if getattr(call, "output", None) is None:
                call.output = plain(output)
        except Exception:  # noqa: BLE001, S110
            pass
    result.recorded = wrote
    if payload_path is not None and payload_content is not None:
        entry = {
            "content_type": PAYLOAD_CONTENT_TYPE,
            "content": dict(payload_content),
        }
        result.payload_written = _store_payload(call, payload_path, payload_content, entry)
    if score_value is not None:
        result.feedback_recorded = _record_feedback(call, score_value, reason, metadata)


def record_receipt_in_weave(
    weave_target: Any,
    receipt: Mapping[str, Any] | None,
    *,
    receipt_sha256: str | None = None,
    public_key: Any = None,
    verify: bool = True,
    verification: ReceiptVerificationResult | None = None,
    inputs: Any = None,
    outputs: Any = None,
    model: str | None = None,
    response_id: str | None = None,
    op_name: str = DEFAULT_OP_NAME,
    record_feedback: bool = True,
    attach_receipt: bool = False,
    finish_call: bool = True,
    extra_metadata: Mapping[str, Any] | None = None,
    client: Any = None,
) -> WeaveRecordResult:
    """Record Idemcore receipt metadata and the verification score in W&B Weave.

    weave_target may be a Weave client (the object returned by weave.init, or any
    duck-typed object with create_call), a Weave Call (object with summary,
    attributes, or feedback), a FallbackWeaveClient, a FallbackWeaveCall, a dict,
    or None.

    With a client, a new call is created with client.create_call(op, inputs,
    attributes=...) so the receipt metadata is stored in the call attributes, the
    same metadata is copied into call.summary, and the call is finished with
    client.finish_call(call, output) unless finish_call is False. With an existing
    call, the receipt metadata is merged into call.summary (and into
    call.attributes when that dict is writable).

    Records idemcore.receipt.present, idemcore.receipt.sha256,
    idemcore.receipt.verified, idemcore.receipt.key_id (and
    idemcore.receipt.reason on failure), and feedback score
    idemcore_receipt_verified (1.0 when verified, 0.0 when missing, malformed,
    or tampered) through call.feedback.add(...), with call.feedback.add_note(...)
    carrying a short non-sensitive reason on failure. When attach_receipt is
    True, the redacted canonical receipt payload is stored as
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

    score_value: float | None = (
        (1.0 if ver.valid else 0.0) if (record_feedback and verify) else None
    )
    feedback_reason: str | None = None
    if score_value == 0.0:
        feedback_reason = _sanitize_str(f"Idemcore receipt not verified: {ver.reason}", scrub)

    result = WeaveRecordResult(
        verification=ver,
        metadata=meta,
        score_value=score_value,
        feedback_reason=feedback_reason,
    )

    clean_inputs = _as_mapping_input(sanitize_metadata(inputs, drop_signature=True, scrub=scrub))
    clean_outputs = None
    if outputs is not None:
        clean_outputs = sanitize_metadata(outputs, drop_signature=True, scrub=scrub)
        if not isinstance(clean_outputs, (dict, list, str, int, float, bool)):
            clean_outputs = str(clean_outputs)

    payload_path: str | None = None
    payload_content: dict[str, Any] | None = None
    if attach_receipt and isinstance(receipt, Mapping) and receipt:
        digest = ver.receipt_sha256 or compute_receipt_sha256(receipt)
        payload_path = canonical_payload_path(digest)
        if payload_path is not None:
            payload_content = payload_receipt(receipt)
            result.payload_path = payload_path

    kind = classify_target(weave_target)
    result.target_kind = kind
    result.target = weave_target

    if kind == "client":
        call = _create_call(weave_target, op_name=op_name, inputs=clean_inputs, attributes=meta)
        if call is None:
            return result
        result.call = call
        _merge_dict_attr(call, "attributes", meta)
        _record_on_call(
            call,
            metadata=meta,
            output=None,
            payload_path=payload_path,
            payload_content=payload_content,
            score_value=None,
            reason=None,
            write_attributes=True,
            result=result,
        )
        if score_value is not None:
            _merge_dict_attr(call, "summary", {SCORE_RECEIPT_VERIFIED: score_value})
        result.recorded = True
        if finish_call:
            _finish_call(weave_target, call, clean_outputs)
        elif clean_outputs is not None:
            try:
                call.output = plain(clean_outputs)
            except Exception:  # noqa: BLE001, S110
                pass
        if score_value is not None:
            result.feedback_recorded = _record_feedback(call, score_value, feedback_reason, meta)
        cid = getattr(call, "id", None)
        tid = getattr(call, "trace_id", None)
        result.call_id = str(cid) if cid is not None else None
        result.trace_id = str(tid) if tid is not None else None
        return result

    if kind == "call":
        result.call = weave_target
        _record_on_call(
            weave_target,
            metadata=meta,
            output=clean_outputs,
            payload_path=payload_path,
            payload_content=payload_content,
            score_value=score_value,
            reason=feedback_reason,
            write_attributes=True,
            result=result,
        )
        cid = getattr(weave_target, "id", None)
        tid = getattr(weave_target, "trace_id", None)
        result.call_id = str(cid) if cid is not None else None
        result.trace_id = str(tid) if tid is not None else None
        return result

    if kind == "dict":
        rows = weave_target.setdefault("calls", [])
        if isinstance(rows, list):
            row: dict[str, Any] = {
                "op_name": op_name,
                "inputs": clean_inputs,
                "output": clean_outputs,
                "attributes": dict(meta),
                "summary": dict(meta),
            }
            if payload_path is not None and payload_content is not None:
                row["payloads"] = {payload_path: dict(payload_content)}
                result.payload_written = True
            rows.append(row)
            result.recorded = True
        if score_value is not None:
            fb = weave_target.setdefault("feedback", [])
            if isinstance(fb, list):
                entry: dict[str, Any] = {
                    "feedback_type": FEEDBACK_TYPE,
                    "payload": {SCORE_RECEIPT_VERIFIED: score_value},
                }
                if feedback_reason:
                    entry["payload"]["reason"] = feedback_reason
                fb.append(entry)
                result.feedback_recorded = True
        return result

    return result


__all__ = [
    "DEFAULT_OP_NAME",
    "FEEDBACK_TYPE",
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
    "WeaveRecordResult",
    "artifact_receipt",
    "canonical_artifact_path",
    "canonical_payload_path",
    "classify_target",
    "payload_receipt",
    "receipt_metadata",
    "record_receipt_in_weave",
    "redacted_receipt",
    "sanitize_metadata",
]
