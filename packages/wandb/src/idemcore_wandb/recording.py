"""Record Idemcore signed-receipt metadata, metrics, tables, and artifacts in W&B."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from ._wandb import FallbackArtifact, FallbackTable, safe_call, try_call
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
METRIC_RECEIPT_VERIFIED = "idemcore_receipt_verified"
DEFAULT_TABLE_KEY = "idemcore_receipts"
ARTIFACT_DIR = "receipts"
ARTIFACT_TYPE = "idemcore-receipt"

RECEIPT_METADATA_KEYS: tuple[str, ...] = (
    KEY_RECEIPT_PRESENT,
    KEY_RECEIPT_SHA256,
    KEY_RECEIPT_VERIFIED,
    KEY_RECEIPT_KEY_ID,
    KEY_RECEIPT_REASON,
)

RECEIPT_TABLE_COLUMNS: tuple[str, ...] = (
    "step",
    "model",
    "response_id",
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
    r"(bearer\s+\S+|\b(?:ick|ictk|idsa|idt|idc_live|wandb)_[A-Za-z0-9_-]{12,}\b"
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
    """Return the canonical receipt content for the optional W&B artifact.

    The artifact stores the canonical signed payload fields without the raw
    signature, embedded public key, credentials, or internal compute fields.
    The file name receipts/<sha256>.json carries the canonical SHA-256 digest
    of the receipt. The raw signature stays in the in-memory ReceiptLedger and
    optional JSONL receipt log for offline verification.
    """
    payload = json.loads(canonical_receipt_bytes(receipt).decode("utf-8"))
    cleaned = sanitize_metadata(payload, drop_signature=True, scrub=_secret_scrubber(receipt))
    return cleaned if isinstance(cleaned, dict) else {}


def receipt_metadata(
    receipt: Mapping[str, Any] | None,
    verification: ReceiptVerificationResult,
    *,
    receipt_sha256: str | None = None,
    verify: bool = True,
) -> dict[str, Any]:
    """Build Idemcore receipt metadata fields for W&B summary, config, and tables."""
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
class WandbRecordResult:
    """Outcome of recording an Idemcore receipt in Weights & Biases."""

    verification: ReceiptVerificationResult
    metadata: dict[str, Any] = field(default_factory=dict)
    metric_value: float | None = None
    artifact_path: str | None = None
    summary_written: bool = False
    config_written: bool = False
    metric_written: bool = False
    table_written: bool = False
    artifact_written: bool = False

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


def _resolve_run_target(target: Any) -> Any:
    """Return the active run when target is a wandb-like module, else target itself."""
    if target is None or isinstance(target, dict):
        return target
    active = getattr(target, "run", None)
    if active is not None:
        return active
    return target


def _write_summary(target: Any, data: Mapping[str, Any]) -> bool:
    if target is None:
        return False
    if isinstance(target, dict):
        summary = target.setdefault("summary", {})
        if isinstance(summary, dict):
            summary.update(data)
            return True
        return False
    try:
        run_obj = _resolve_run_target(target)
        summary = getattr(run_obj, "summary", None)
    except Exception:  # noqa: BLE001 - duck-typed target may fail in many ways
        return False
    if summary is None:
        try:
            summary = getattr(target, "summary", None)
        except Exception:  # noqa: BLE001
            return False
    if summary is None:
        return False
    if try_call(summary, "update", ((dict(data),), {})):
        return True
    wrote = False
    for key, value in data.items():
        try:
            summary[key] = value
            wrote = True
        except Exception:  # noqa: BLE001, S112
            continue
    return wrote


def _write_config(target: Any, data: Mapping[str, Any]) -> bool:
    if target is None:
        return False
    if isinstance(target, dict):
        config = target.setdefault("config", {})
        if isinstance(config, dict):
            config.update(data)
            return True
        return False
    try:
        run_obj = _resolve_run_target(target)
        config = getattr(run_obj, "config", None)
    except Exception:  # noqa: BLE001 - duck-typed target may fail in many ways
        return False
    if config is None:
        try:
            config = getattr(target, "config", None)
        except Exception:  # noqa: BLE001
            return False
    if config is None:
        return False
    if try_call(
        config,
        "update",
        ((dict(data),), {"allow_val_change": True}),
        ((dict(data),), {}),
    ):
        return True
    wrote = False
    for key, value in data.items():
        try:
            config[key] = value
            wrote = True
        except Exception:  # noqa: BLE001, S112
            continue
    return wrote


def _write_log(target: Any, payload: Mapping[str, Any], step: int | None) -> bool:
    if target is None or not payload:
        return False
    if isinstance(target, dict):
        logs = target.setdefault("logs", [])
        if isinstance(logs, list):
            logs.append({"data": dict(payload), "step": step})
            return True
        return False
    run_obj = _resolve_run_target(target)
    kwargs: dict[str, Any] = {"step": step} if step is not None else {}
    if try_call(run_obj, "log", ((dict(payload),), kwargs), ((dict(payload),), {})):
        return True
    if run_obj is not target:
        return try_call(target, "log", ((dict(payload),), kwargs), ((dict(payload),), {}))
    return False


def _build_table(target: Any, columns: Sequence[str], rows: Sequence[Sequence[Any]]) -> Any:
    table_cls = getattr(target, "Table", None)
    if callable(table_cls):
        try:
            return table_cls(columns=list(columns), data=[list(r) for r in rows])
        except Exception:  # noqa: BLE001, S110
            pass
    return FallbackTable(columns=list(columns), data=[list(r) for r in rows])


def _write_artifact(
    target: Any,
    path: str,
    content: Mapping[str, Any],
    *,
    artifact_name: str,
    artifact_metadata: Mapping[str, Any],
) -> bool:
    if target is None:
        return False
    text = json.dumps(content, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    if isinstance(target, dict):
        artifacts = target.setdefault("artifacts", {})
        if isinstance(artifacts, dict):
            artifacts[path] = json.loads(text)
            return True
        return False

    artifact_cls = getattr(target, "Artifact", None)
    artifact: Any = None
    if callable(artifact_cls):
        try:
            artifact = artifact_cls(
                name=artifact_name,
                type=ARTIFACT_TYPE,
                metadata=dict(artifact_metadata),
            )
        except Exception:  # noqa: BLE001
            artifact = None
    if artifact is None:
        artifact = FallbackArtifact(
            name=artifact_name,
            type=ARTIFACT_TYPE,
            metadata=dict(artifact_metadata),
        )

    new_file = getattr(artifact, "new_file", None)
    if callable(new_file):
        try:
            with new_file(path, mode="w") as handle:
                handle.write(text)
        except Exception:  # noqa: BLE001
            return False
    else:
        return False

    run_obj = _resolve_run_target(target)
    if try_call(run_obj, "log_artifact", ((artifact,), {})):
        return True
    return bool(run_obj is not target and try_call(target, "log_artifact", ((artifact,), {})))


def record_receipt_in_wandb(
    wandb_target: Any,
    receipt: Mapping[str, Any] | None,
    *,
    receipt_sha256: str | None = None,
    public_key: Any = None,
    verify: bool = True,
    verification: ReceiptVerificationResult | None = None,
    step: int | None = None,
    model: str | None = None,
    response_id: str | None = None,
    record_summary: bool = True,
    record_config: bool = False,
    record_metric: bool = True,
    record_table: bool = False,
    table_key: str = DEFAULT_TABLE_KEY,
    table_rows: list[list[Any]] | None = None,
    log_artifact: bool = False,
    artifact_name: str | None = None,
    extra_metadata: Mapping[str, Any] | None = None,
) -> WandbRecordResult:
    """Record Idemcore receipt metadata, metrics, table rows, and artifacts in W&B.

    wandb_target may be the wandb module, a wandb.Run, a FallbackWandbClient,
    a FallbackRun, a plain dict, or None.

    Records idemcore.receipt.present, idemcore.receipt.sha256,
    idemcore.receipt.verified, idemcore.receipt.key_id (and
    idemcore.receipt.reason on failure), logs numeric metric
    idemcore_receipt_verified (1.0 when verified, 0.0 when missing, malformed,
    or tampered), and optionally logs receipts/<sha256>.json as a W&B artifact.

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
    if extra_metadata:
        sanitized_extra = sanitize_metadata(
            dict(extra_metadata), drop_signature=True, scrub=_secret_scrubber(receipt)
        )
        if isinstance(sanitized_extra, dict):
            for k, v in sanitized_extra.items():
                if k not in RECEIPT_METADATA_KEYS:
                    meta[k] = v

    metric_value: float | None = (1.0 if ver.valid else 0.0) if (record_metric and verify) else None

    result = WandbRecordResult(
        verification=ver,
        metadata=meta,
        metric_value=metric_value,
    )

    if record_summary:
        result.summary_written = _write_summary(wandb_target, meta)

    if record_config:
        result.config_written = _write_config(wandb_target, meta)

    log_payload: dict[str, Any] = {}
    if metric_value is not None:
        log_payload[METRIC_RECEIPT_VERIFIED] = metric_value

    if record_table:
        row = [
            step,
            _sanitize_str(str(model), scrub) if model is not None else "",
            _sanitize_str(str(response_id), scrub) if response_id is not None else "",
            meta[KEY_RECEIPT_PRESENT],
            meta[KEY_RECEIPT_SHA256],
            meta[KEY_RECEIPT_VERIFIED],
            meta[KEY_RECEIPT_KEY_ID],
            meta.get(KEY_RECEIPT_REASON, ""),
        ]
        if table_rows is not None:
            table_rows.append(row)
            rows_to_log: Sequence[Sequence[Any]] = table_rows
        else:
            rows_to_log = [row]

        if isinstance(wandb_target, dict):
            tables = wandb_target.setdefault("tables", {})
            if isinstance(tables, dict):
                tables[table_key] = {
                    "columns": list(RECEIPT_TABLE_COLUMNS),
                    "data": [list(r) for r in rows_to_log],
                }
                result.table_written = True
        elif wandb_target is not None:
            log_payload[table_key] = _build_table(wandb_target, RECEIPT_TABLE_COLUMNS, rows_to_log)
            result.table_written = True

    if log_payload:
        wrote_log = _write_log(wandb_target, log_payload, step)
        if metric_value is not None:
            result.metric_written = wrote_log
        if record_table and not isinstance(wandb_target, dict):
            result.table_written = wrote_log

    if log_artifact and isinstance(receipt, Mapping) and receipt:
        digest = ver.receipt_sha256 or compute_receipt_sha256(receipt)
        path = canonical_artifact_path(digest)
        if path is not None:
            art_name = artifact_name or f"idemcore-receipt-{digest[:16]}"
            art_meta = sanitize_metadata(meta, drop_signature=True, scrub=_secret_scrubber(receipt))
            wrote_art = _write_artifact(
                wandb_target,
                path,
                artifact_receipt(receipt),
                artifact_name=art_name,
                artifact_metadata=art_meta if isinstance(art_meta, dict) else {},
            )
            result.artifact_written = wrote_art
            if wrote_art:
                result.artifact_path = path

    return result


__all__ = [
    "ARTIFACT_DIR",
    "ARTIFACT_TYPE",
    "DEFAULT_TABLE_KEY",
    "KEY_RECEIPT_KEY_ID",
    "KEY_RECEIPT_PRESENT",
    "KEY_RECEIPT_REASON",
    "KEY_RECEIPT_SHA256",
    "KEY_RECEIPT_VERIFIED",
    "METRIC_RECEIPT_VERIFIED",
    "RECEIPT_METADATA_KEYS",
    "RECEIPT_TABLE_COLUMNS",
    "REDACTED",
    "WandbRecordResult",
    "artifact_receipt",
    "canonical_artifact_path",
    "receipt_metadata",
    "record_receipt_in_wandb",
    "safe_call",
    "sanitize_metadata",
]
