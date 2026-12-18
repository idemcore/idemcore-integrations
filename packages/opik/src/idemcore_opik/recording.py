"""Record Idemcore signed-receipt metadata, scores, and attachments in Opik."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from ._opik import FallbackOpikSpan, safe_call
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
DEFAULT_TRACE_NAME = "idemcore.chat"
DEFAULT_SPAN_TYPE = "llm"
ATTACHMENT_CONTENT_TYPE = "application/json"
ARTIFACT_DIR = "receipts"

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


def canonical_artifact_path(digest: str | None) -> str | None:
    """Return receipts/<sha256>.json when digest is a valid 64-hex SHA-256."""
    if not isinstance(digest, str):
        return None
    normalized = digest.strip().lower()
    if not _SHA256_RE.match(normalized):
        return None
    return f"{ARTIFACT_DIR}/{normalized}.json"


def artifact_receipt(receipt: Mapping[str, Any]) -> dict[str, Any]:
    """Return the redacted canonical receipt content for the optional Opik attachment.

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
    """Build Idemcore receipt metadata fields for Opik trace and span metadata."""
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
class OpikRecordResult:
    """Outcome of recording an Idemcore receipt in Opik."""

    verification: ReceiptVerificationResult
    metadata: dict[str, Any] = field(default_factory=dict)
    score_value: float | None = None
    trace_id: str | None = None
    span_id: str | None = None
    target: Any = None
    target_kind: str | None = None
    attachment_path: str | None = None
    recorded: bool = False
    feedback_recorded: bool = False
    attachment_written: bool = False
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


def classify_target(target: Any) -> str | None:
    """Classify a duck-typed Opik target as 'client', 'span', 'trace', 'dict', or None."""
    if target is None:
        return None
    if isinstance(target, dict):
        return "dict"
    if callable(getattr(target, "trace", None)):
        return "client"
    if getattr(target, "trace_id", None) is not None:
        return "span"
    if (
        callable(getattr(target, "span", None))
        or callable(getattr(target, "log_feedback_score", None))
        or callable(getattr(target, "update", None))
        or isinstance(getattr(target, "metadata", None), dict)
    ):
        return "trace"
    return None


def _as_mapping_input(value: Any) -> dict[str, Any] | None:
    if value is None:
        return None
    if isinstance(value, Mapping):
        return dict(value)
    if isinstance(value, (list, tuple)):
        return {"messages": list(value)}
    return {"input": value}


def _as_mapping_output(value: Any) -> dict[str, Any] | None:
    if value is None:
        return None
    if isinstance(value, Mapping):
        return dict(value)
    return {"output": value}


def _make_attachment(path: str, text: str) -> Any:
    """Build an opik Attachment when the SDK is installed, else a plain mapping."""
    data = text.encode("utf-8")
    try:  # pragma: no cover - depends on the environment
        from opik.api_objects.attachment import Attachment  # type: ignore[import-not-found]

        return Attachment(data=data, file_name=path, content_type=ATTACHMENT_CONTENT_TYPE)
    except Exception:  # noqa: BLE001
        return {
            "file_name": path,
            "data": data,
            "content_type": ATTACHMENT_CONTENT_TYPE,
        }


def _store_attachment_locally(obs: Any, path: str, text: str) -> bool:
    """Store an attachment on fallback objects or duck-typed objects with an attachments dict."""
    if isinstance(obs, FallbackOpikSpan) or hasattr(obs, "add_attachments"):
        called, _ = safe_call(
            obs,
            "add_attachments",
            [
                {
                    "file_name": path,
                    "data": text,
                    "content_type": ATTACHMENT_CONTENT_TYPE,
                }
            ],
        )
        if called:
            return True
    current = getattr(obs, "attachments", None)
    if isinstance(current, dict):
        current[path] = {"content_type": ATTACHMENT_CONTENT_TYPE, "data": text}
        return True
    if isinstance(current, list):
        current.append({"file_name": path, "content_type": ATTACHMENT_CONTENT_TYPE, "data": text})
        return True
    return False


def _obs_id(obs: Any) -> str | None:
    value = getattr(obs, "id", None)
    return str(value) if value is not None else None


def _set_metadata(obs: Any, metadata: dict[str, Any], output: dict[str, Any] | None) -> bool:
    kwargs: dict[str, Any] = {"metadata": dict(metadata)}
    if output:
        kwargs["output"] = dict(output)
    called, _ = safe_call(obs, "update", **kwargs)
    if called:
        return True
    current = getattr(obs, "metadata", None)
    if isinstance(current, dict):
        current.update(metadata)
        if output:
            try:
                existing = getattr(obs, "output", None)
                if isinstance(existing, dict):
                    existing.update(output)
                else:
                    obs.output = dict(output)
            except Exception:  # noqa: BLE001, S110
                pass
        return True
    return False


def _end(obs: Any, output: dict[str, Any] | None) -> None:
    if output:
        called, _ = safe_call(obs, "end", output=dict(output))
        if called:
            return
    safe_call(obs, "end")


def _feedback_on_observation(obs: Any, kind: str, score: float, reason: str | None) -> bool:
    called, _ = safe_call(obs, "log_feedback_score", SCORE_RECEIPT_VERIFIED, score, reason=reason)
    if called:
        return True
    called, _ = safe_call(
        obs,
        "log_feedback_score",
        name=SCORE_RECEIPT_VERIFIED,
        value=score,
        reason=reason,
    )
    return called


def _feedback_via_client(
    client: Any, kind: str, obs_id: str | None, score: float, reason: str | None
) -> bool:
    if client is None or obs_id is None:
        return False
    entry: dict[str, Any] = {
        "id": obs_id,
        "name": SCORE_RECEIPT_VERIFIED,
        "value": score,
    }
    if reason:
        entry["reason"] = reason
    method = "log_spans_feedback_scores" if kind == "span" else "log_traces_feedback_scores"
    called, _ = safe_call(client, method, scores=[entry])
    if called:
        return True
    called, _ = safe_call(client, method, [entry])
    return called


def _record_on_observation(
    obs: Any,
    kind: str,
    *,
    client: Any,
    metadata: dict[str, Any],
    output: dict[str, Any] | None,
    attachment_path: str | None,
    attachment_text: str | None,
    end_observation: bool,
    score_value: float | None,
    reason: str | None,
    result: OpikRecordResult,
) -> None:
    result.recorded = _set_metadata(obs, metadata, output)
    if attachment_path is not None and attachment_text is not None:
        result.attachment_written = _store_attachment_locally(obs, attachment_path, attachment_text)
    if end_observation:
        _end(obs, output)
    if score_value is not None:
        ok = _feedback_on_observation(obs, kind, score_value, reason)
        if not ok:
            ok = _feedback_via_client(client, kind, _obs_id(obs), score_value, reason)
        result.feedback_recorded = ok


def _create_kwargs(
    *,
    name: str,
    inputs: dict[str, Any] | None,
    output: dict[str, Any] | None,
    metadata: dict[str, Any],
    attachment: Any,
    project_name: str | None,
    span_type: str | None,
    model: str | None,
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {"name": name, "metadata": dict(metadata)}
    if inputs:
        kwargs["input"] = dict(inputs)
    if output:
        kwargs["output"] = dict(output)
    if attachment is not None:
        kwargs["attachments"] = [attachment]
    if project_name is not None:
        kwargs["project_name"] = project_name
    if span_type is not None:
        kwargs["type"] = span_type
        if model is not None:
            kwargs["model"] = model
    return kwargs


def _create_child_span(
    owner: Any,
    kwargs: dict[str, Any],
    attachment_requested: bool,
) -> tuple[Any, bool]:
    called, span = safe_call(owner, "span", **kwargs)
    attached = called and attachment_requested
    if not called and attachment_requested:
        slim = {k: v for k, v in kwargs.items() if k != "attachments"}
        called, span = safe_call(owner, "span", **slim)
        attached = False
    if not called:
        minimal = {k: v for k, v in kwargs.items() if k in ("name", "metadata", "type")}
        called, span = safe_call(owner, "span", **minimal)
        attached = False
    return (span if called else None), attached


def record_receipt_in_opik(
    opik_target: Any,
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
    trace_name: str = DEFAULT_TRACE_NAME,
    span_name: str = DEFAULT_TRACE_NAME,
    span_type: str = DEFAULT_SPAN_TYPE,
    project_name: str | None = None,
    create_span: bool = True,
    record_feedback: bool = True,
    attach_receipt: bool = False,
    end_observation: bool = True,
    extra_metadata: Mapping[str, Any] | None = None,
    client: Any = None,
) -> OpikRecordResult:
    """Record Idemcore receipt metadata and the verification feedback score in Comet Opik.

    opik_target may be an opik.Opik client (or any duck-typed object with trace()),
    an Opik trace (object with span()), an Opik span (object with trace_id), a
    FallbackOpikClient, FallbackOpikTrace, FallbackOpikSpan, a dict, or None.

    With a client, a new trace is created; when create_span is True an llm span is
    created under it and receives the receipt metadata, otherwise the trace does.
    With a trace, a child span is created (when create_span is True) or the trace
    metadata is updated. With a span, the span metadata is updated.

    Records metadata idemcore.receipt.present, idemcore.receipt.sha256,
    idemcore.receipt.verified, idemcore.receipt.key_id (and idemcore.receipt.reason
    on failure), and feedback score idemcore_receipt_verified (1.0 when verified,
    0.0 when missing, malformed, or tampered). When attach_receipt is True, the
    redacted canonical receipt is attached as receipts/<sha256>.json.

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

    result = OpikRecordResult(
        verification=ver,
        metadata=meta,
        score_value=score_value,
        feedback_reason=feedback_reason,
    )

    clean_inputs = _as_mapping_input(sanitize_metadata(inputs, drop_signature=True, scrub=scrub))
    clean_outputs = _as_mapping_output(sanitize_metadata(outputs, drop_signature=True, scrub=scrub))

    attachment_path: str | None = None
    attachment_text: str | None = None
    if attach_receipt and isinstance(receipt, Mapping) and receipt:
        digest = ver.receipt_sha256 or compute_receipt_sha256(receipt)
        attachment_path = canonical_artifact_path(digest)
        if attachment_path is not None:
            redacted = artifact_receipt(receipt)
            attachment_text = json.dumps(
                redacted, sort_keys=True, separators=(",", ":"), ensure_ascii=False
            )
            result.attachment_path = attachment_path
    want_attachment = attachment_path is not None and attachment_text is not None
    attachment_obj = (
        _make_attachment(attachment_path, attachment_text)  # type: ignore[arg-type]
        if want_attachment
        else None
    )

    kind = classify_target(opik_target)
    result.target_kind = kind
    result.target = opik_target

    if kind == "client":
        trace_kwargs = _create_kwargs(
            name=trace_name,
            inputs=clean_inputs,
            output=None if create_span else clean_outputs,
            metadata={} if create_span else meta,
            attachment=None if create_span else attachment_obj,
            project_name=project_name,
            span_type=None,
            model=None,
        )
        called, trace = safe_call(opik_target, "trace", **trace_kwargs)
        if not called and not create_span and want_attachment:
            trace_kwargs.pop("attachments", None)
            called, trace = safe_call(opik_target, "trace", **trace_kwargs)
        if not called:
            called, trace = safe_call(opik_target, "trace", name=trace_name)
        if not called or trace is None:
            return result
        result.trace_id = _obs_id(trace)
        result.recorded = True
        if create_span:
            span_kwargs = _create_kwargs(
                name=span_name,
                inputs=clean_inputs,
                output=clean_outputs,
                metadata=meta,
                attachment=attachment_obj,
                project_name=None,
                span_type=span_type,
                model=model,
            )
            span, attached = _create_child_span(trace, span_kwargs, want_attachment)
            if span is not None:
                result.span_id = _obs_id(span)
                result.attachment_written = attached or (
                    want_attachment
                    and _store_attachment_locally(span, attachment_path, attachment_text)  # type: ignore[arg-type]
                )
                if end_observation:
                    _end(span, clean_outputs)
                if score_value is not None:
                    ok = _feedback_on_observation(span, "span", score_value, feedback_reason)
                    if not ok:
                        ok = _feedback_via_client(
                            opik_target,
                            "span",
                            result.span_id,
                            score_value,
                            feedback_reason,
                        )
                    result.feedback_recorded = ok
            else:
                _record_on_observation(
                    trace,
                    "trace",
                    client=opik_target,
                    metadata=meta,
                    output=clean_outputs,
                    attachment_path=attachment_path,
                    attachment_text=attachment_text,
                    end_observation=False,
                    score_value=score_value,
                    reason=feedback_reason,
                    result=result,
                )
        else:
            result.attachment_written = want_attachment and (
                bool(trace_kwargs.get("attachments"))
                or _store_attachment_locally(trace, attachment_path, attachment_text)  # type: ignore[arg-type]
            )
            if score_value is not None:
                ok = _feedback_on_observation(trace, "trace", score_value, feedback_reason)
                if not ok:
                    ok = _feedback_via_client(
                        opik_target,
                        "trace",
                        result.trace_id,
                        score_value,
                        feedback_reason,
                    )
                result.feedback_recorded = ok
        if end_observation:
            _end(trace, None if create_span else clean_outputs)
        return result

    if kind == "trace":
        result.trace_id = _obs_id(opik_target)
        span = None
        if create_span:
            span_kwargs = _create_kwargs(
                name=span_name,
                inputs=clean_inputs,
                output=clean_outputs,
                metadata=meta,
                attachment=attachment_obj,
                project_name=None,
                span_type=span_type,
                model=model,
            )
            span_kwargs.pop("project_name", None)
            span, attached = _create_child_span(opik_target, span_kwargs, want_attachment)
        if span is not None:
            result.span_id = _obs_id(span)
            result.recorded = True
            result.attachment_written = attached or (
                want_attachment
                and _store_attachment_locally(span, attachment_path, attachment_text)  # type: ignore[arg-type]
            )
            if end_observation:
                _end(span, clean_outputs)
            if score_value is not None:
                ok = _feedback_on_observation(span, "span", score_value, feedback_reason)
                if not ok:
                    ok = _feedback_via_client(
                        client, "span", result.span_id, score_value, feedback_reason
                    )
                result.feedback_recorded = ok
            return result
        _record_on_observation(
            opik_target,
            "trace",
            client=client,
            metadata=meta,
            output=clean_outputs,
            attachment_path=attachment_path,
            attachment_text=attachment_text,
            end_observation=end_observation,
            score_value=score_value,
            reason=feedback_reason,
            result=result,
        )
        return result

    if kind == "span":
        result.span_id = _obs_id(opik_target)
        tid = getattr(opik_target, "trace_id", None)
        result.trace_id = str(tid) if tid is not None else None
        _record_on_observation(
            opik_target,
            "span",
            client=client,
            metadata=meta,
            output=clean_outputs,
            attachment_path=attachment_path,
            attachment_text=attachment_text,
            end_observation=end_observation,
            score_value=score_value,
            reason=feedback_reason,
            result=result,
        )
        return result

    if kind == "dict":
        rows = opik_target.setdefault("traces", [])
        if isinstance(rows, list):
            row: dict[str, Any] = {
                "input": clean_inputs or {},
                "output": clean_outputs or {},
                "metadata": dict(meta),
            }
            if want_attachment:
                row["attachments"] = {attachment_path: attachment_text}
                result.attachment_written = True
            rows.append(row)
            result.recorded = True
        if score_value is not None:
            fb = opik_target.setdefault("feedback_scores", [])
            if isinstance(fb, list):
                entry = {"name": SCORE_RECEIPT_VERIFIED, "value": score_value}
                if feedback_reason:
                    entry["reason"] = feedback_reason
                fb.append(entry)
                result.feedback_recorded = True
        return result

    return result


__all__ = [
    "ARTIFACT_DIR",
    "ATTACHMENT_CONTENT_TYPE",
    "DEFAULT_SPAN_TYPE",
    "DEFAULT_TRACE_NAME",
    "KEY_RECEIPT_KEY_ID",
    "KEY_RECEIPT_PRESENT",
    "KEY_RECEIPT_REASON",
    "KEY_RECEIPT_SHA256",
    "KEY_RECEIPT_VERIFIED",
    "RECEIPT_METADATA_KEYS",
    "REDACTED",
    "SCORE_RECEIPT_VERIFIED",
    "OpikRecordResult",
    "artifact_receipt",
    "canonical_artifact_path",
    "classify_target",
    "receipt_metadata",
    "record_receipt_in_opik",
    "redacted_receipt",
    "sanitize_metadata",
]
