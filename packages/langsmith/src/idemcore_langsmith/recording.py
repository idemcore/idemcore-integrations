"""Record Idemcore signed-receipt metadata, scores, and attachments in LangSmith."""

from __future__ import annotations

import json
import re
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from ._langsmith import safe_call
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
DEFAULT_RUN_NAME = "idemcore.chat"
DEFAULT_RUN_TYPE = "llm"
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
    """Return the redacted canonical receipt content for the optional LangSmith attachment.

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
    """Build Idemcore receipt metadata fields for LangSmith run extra.metadata."""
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
class LangsmithRecordResult:
    """Outcome of recording an Idemcore receipt in LangSmith."""

    verification: ReceiptVerificationResult
    metadata: dict[str, Any] = field(default_factory=dict)
    score_value: float | None = None
    run_id: str | None = None
    run: Any = None
    attachment_path: str | None = None
    run_recorded: bool = False
    feedback_recorded: bool = False
    attachment_written: bool = False
    feedback_comment: str | None = None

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


def _is_run_tree(target: Any) -> bool:
    """A RunTree-like object exposes add_metadata and keeps extra/outputs locally."""
    return (
        target is not None
        and not isinstance(target, dict)
        and callable(getattr(target, "add_metadata", None))
        and not callable(getattr(target, "create_run", None))
    )


def _is_client(target: Any) -> bool:
    return target is not None and callable(getattr(target, "create_run", None))


def _as_mapping_inputs(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, Mapping):
        return dict(value)
    if isinstance(value, (list, tuple)):
        return {"messages": list(value)}
    return {"input": value}


def _as_mapping_outputs(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, Mapping):
        return dict(value)
    return {"output": value}


def _attachment_entry(text: str) -> tuple[str, bytes]:
    return (ATTACHMENT_CONTENT_TYPE, text.encode("utf-8"))


def _record_on_run_tree(
    run: Any,
    *,
    inputs: dict[str, Any],
    outputs: dict[str, Any],
    metadata: dict[str, Any],
    attachment_path: str | None,
    attachment_text: str | None,
    end_run: bool,
) -> tuple[bool, bool]:
    ok = True
    current_inputs = getattr(run, "inputs", None)
    if inputs and isinstance(current_inputs, dict) and not current_inputs:
        try:
            current_inputs.update(inputs)
        except Exception:  # noqa: BLE001, S110
            pass
    called, _ = safe_call(run, "add_metadata", dict(metadata))
    if not called:
        extra = getattr(run, "extra", None)
        if isinstance(extra, dict):
            meta = extra.setdefault("metadata", {})
            if isinstance(meta, dict):
                meta.update(metadata)
            else:
                ok = False
        else:
            ok = False
    if outputs:
        current = getattr(run, "outputs", None)
        try:
            if isinstance(current, dict):
                current.update(outputs)
            else:
                run.outputs = dict(outputs)
        except Exception:  # noqa: BLE001
            ok = False
    attached = False
    if attachment_path is not None and attachment_text is not None:
        current = getattr(run, "attachments", None)
        try:
            if isinstance(current, dict):
                current[attachment_path] = _attachment_entry(attachment_text)
            else:
                run.attachments = {attachment_path: _attachment_entry(attachment_text)}
            attached = True
        except Exception:  # noqa: BLE001
            attached = False
    if end_run:
        called_end, _ = safe_call(run, "end", outputs=dict(outputs) if outputs else None)
        if not called_end:
            safe_call(run, "end")
    return ok, attached


def _record_on_client(
    client: Any,
    *,
    run_id: str | None,
    run_name: str,
    run_type: str,
    project_name: str | None,
    inputs: dict[str, Any],
    outputs: dict[str, Any],
    metadata: dict[str, Any],
    attachment_path: str | None,
    attachment_text: str | None,
) -> tuple[str | None, bool, bool]:
    extra = {"metadata": dict(metadata)}
    attachments = (
        {attachment_path: _attachment_entry(attachment_text)}
        if attachment_path is not None and attachment_text is not None
        else None
    )
    if run_id is None:
        new_id = str(uuid.uuid4())
        kwargs: dict[str, Any] = {
            "extra": extra,
            "id": new_id,
            "end_time": datetime.now(timezone.utc),
        }
        if project_name is not None:
            kwargs["project_name"] = project_name
        if outputs:
            kwargs["outputs"] = dict(outputs)
        if attachments:
            kwargs["attachments"] = attachments
        called, _ = safe_call(client, "create_run", run_name, dict(inputs), run_type, **kwargs)
        if not called:
            # Duck-typed clients may reject id/outputs/attachments/end_time.
            minimal: dict[str, Any] = {"extra": extra}
            if project_name is not None:
                minimal["project_name"] = project_name
            called, _ = safe_call(client, "create_run", run_name, dict(inputs), run_type, **minimal)
            if not called:
                called, _ = safe_call(client, "create_run", run_name, dict(inputs), run_type)
            if not called:
                return None, False, False
            upd: dict[str, Any] = {"extra": extra}
            if outputs:
                upd["outputs"] = dict(outputs)
            if attachments:
                upd["attachments"] = attachments
            safe_call(client, "update_run", new_id, **upd)
        return new_id, True, attachments is not None
    upd2: dict[str, Any] = {"extra": extra}
    if outputs:
        upd2["outputs"] = dict(outputs)
    if attachments:
        upd2["attachments"] = attachments
    called, _ = safe_call(client, "update_run", run_id, **upd2)
    if not called and attachments:
        upd2.pop("attachments")
        called, _ = safe_call(client, "update_run", run_id, **upd2)
        return str(run_id), called, False
    return str(run_id), called, attachments is not None


def _record_feedback(
    target: Any,
    run_id: str | None,
    score: float,
    comment: str | None,
) -> bool:
    if target is None:
        return False
    if _is_run_tree(target):
        called, _ = safe_call(
            target, "create_feedback", SCORE_RECEIPT_VERIFIED, score=score, comment=comment
        )
        if called:
            return True
        client = getattr(target, "ls_client", None)
        rid = run_id or getattr(target, "id", None)
        if client is not None and rid is not None:
            called, _ = safe_call(
                client,
                "create_feedback",
                rid,
                SCORE_RECEIPT_VERIFIED,
                score=score,
                comment=comment,
            )
            return called
        return False
    if run_id is None:
        return False
    called, _ = safe_call(
        target, "create_feedback", run_id, SCORE_RECEIPT_VERIFIED, score=score, comment=comment
    )
    if called:
        return True
    called, _ = safe_call(
        target,
        "create_feedback",
        key=SCORE_RECEIPT_VERIFIED,
        score=score,
        run_id=run_id,
        comment=comment,
    )
    return called


def record_receipt_in_langsmith(
    langsmith_target: Any,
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
    run_id: Any = None,
    run_name: str = DEFAULT_RUN_NAME,
    run_type: str = DEFAULT_RUN_TYPE,
    project_name: str | None = None,
    record_feedback: bool = True,
    attach_receipt: bool = False,
    end_run: bool = True,
    extra_metadata: Mapping[str, Any] | None = None,
) -> LangsmithRecordResult:
    """Record Idemcore receipt metadata and the verification feedback score in LangSmith.

    langsmith_target may be a langsmith.Client (or any duck-typed object with
    create_run / update_run / create_feedback), a langsmith RunTree (or any
    object with add_metadata), a FallbackLangsmithClient, a FallbackRunTree,
    or None.

    With a client, a new run is created (or run_id is updated) with the receipt
    fields in extra.metadata. With a RunTree, the fields are added to the run
    metadata and the run is ended when end_run is True.

    Records extra.metadata idemcore.receipt.present, idemcore.receipt.sha256,
    idemcore.receipt.verified, idemcore.receipt.key_id (and
    idemcore.receipt.reason on failure), and feedback idemcore_receipt_verified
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

    score_value: float | None = (
        (1.0 if ver.valid else 0.0) if (record_feedback and verify) else None
    )
    comment: str | None = None
    if score_value == 0.0:
        comment = _sanitize_str(f"Idemcore receipt not verified: {ver.reason}", scrub)

    result = LangsmithRecordResult(
        verification=ver, metadata=meta, score_value=score_value, feedback_comment=comment
    )

    clean_inputs = _as_mapping_inputs(sanitize_metadata(inputs, drop_signature=True, scrub=scrub))
    clean_outputs = _as_mapping_outputs(
        sanitize_metadata(outputs, drop_signature=True, scrub=scrub)
    )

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

    if _is_run_tree(langsmith_target):
        ok, attached = _record_on_run_tree(
            langsmith_target,
            inputs=clean_inputs,
            outputs=clean_outputs,
            metadata=meta,
            attachment_path=attachment_path,
            attachment_text=attachment_text,
            end_run=end_run,
        )
        rid = getattr(langsmith_target, "id", None)
        result.run = langsmith_target
        result.run_id = str(rid) if rid is not None else (str(run_id) if run_id else None)
        result.run_recorded = ok
        result.attachment_written = attached
    elif _is_client(langsmith_target):
        rid_out, ok, attached = _record_on_client(
            langsmith_target,
            run_id=str(run_id) if run_id is not None else None,
            run_name=run_name,
            run_type=run_type,
            project_name=project_name,
            inputs=clean_inputs,
            outputs=clean_outputs,
            metadata=meta,
            attachment_path=attachment_path,
            attachment_text=attachment_text,
        )
        result.run_id = rid_out
        result.run_recorded = ok
        result.attachment_written = attached
    elif isinstance(langsmith_target, dict):
        runs = langsmith_target.setdefault("runs", [])
        if isinstance(runs, list):
            row: dict[str, Any] = {
                "inputs": clean_inputs,
                "outputs": clean_outputs,
                "extra": {"metadata": dict(meta)},
            }
            if attachment_path is not None and attachment_text is not None:
                row["attachments"] = {attachment_path: attachment_text}
                result.attachment_written = True
            runs.append(row)
            result.run_recorded = True
        if score_value is not None:
            fb = langsmith_target.setdefault("feedback", [])
            if isinstance(fb, list):
                fb.append({"key": SCORE_RECEIPT_VERIFIED, "score": score_value, "comment": comment})
                result.feedback_recorded = True
        return result

    if score_value is not None and result.run_recorded:
        result.feedback_recorded = _record_feedback(
            langsmith_target, result.run_id, score_value, comment
        )
    return result


__all__ = [
    "ARTIFACT_DIR",
    "ATTACHMENT_CONTENT_TYPE",
    "DEFAULT_RUN_NAME",
    "DEFAULT_RUN_TYPE",
    "KEY_RECEIPT_KEY_ID",
    "KEY_RECEIPT_PRESENT",
    "KEY_RECEIPT_REASON",
    "KEY_RECEIPT_SHA256",
    "KEY_RECEIPT_VERIFIED",
    "RECEIPT_METADATA_KEYS",
    "REDACTED",
    "SCORE_RECEIPT_VERIFIED",
    "LangsmithRecordResult",
    "artifact_receipt",
    "canonical_artifact_path",
    "receipt_metadata",
    "record_receipt_in_langsmith",
    "redacted_receipt",
    "sanitize_metadata",
]
