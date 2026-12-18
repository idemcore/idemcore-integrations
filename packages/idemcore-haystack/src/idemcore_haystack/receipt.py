# SPDX-License-Identifier: Apache-2.0
"""Receipt extraction and offline verification helpers for Haystack replies."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from idemcore import VerificationResult, verify_receipt


class IdemcoreReceiptError(ValueError):
    """Raised when an Idemcore receipt is missing or fails offline verification."""


@dataclass
class ReceiptVerification:
    """Result of verifying an Idemcore receipt attached to a Haystack reply."""

    ok: bool
    receipt_id: str | None
    verification: VerificationResult
    log_ok: bool | None = None
    log_errors: list[str] = field(default_factory=list)
    log_details: dict[str, Any] = field(default_factory=dict)


def extract_receipt_payload(source: Any) -> dict[str, Any] | None:
    """Extract an Idemcore receipt envelope from a Haystack reply, output dict, or mapping."""
    if source is None:
        return None

    meta = getattr(source, "meta", None)
    if isinstance(meta, Mapping):
        found = extract_receipt_payload(meta)
        if found is not None:
            return found

    if isinstance(source, Mapping):
        replies = source.get("replies")
        if isinstance(replies, Sequence) and not isinstance(replies, (str, bytes)) and replies:
            found = extract_receipt_payload(replies[0])
            if found is not None:
                return found

        if isinstance(source.get("idemcore_receipt"), Mapping):
            rec = dict(source["idemcore_receipt"])
            return {
                "receipt_id": source.get("receipt_id") or rec.get("receipt_id"),
                "receipt": rec,
                "salt": source.get("salt"),
                "privacy": source.get("privacy") or rec.get("privacy"),
                "model": source.get("model") or rec.get("model_id"),
                "finish_reason": source.get("finish_reason"),
                "id": source.get("id"),
                "usage": source.get("usage") or {},
            }

        if isinstance(source.get("receipt"), Mapping):
            rec = dict(source["receipt"])
            return {
                "receipt_id": source.get("receipt_id") or rec.get("receipt_id"),
                "receipt": rec,
                "salt": source.get("salt"),
                "privacy": source.get("privacy") or rec.get("privacy"),
                "model": source.get("model") or rec.get("model_id"),
                "finish_reason": source.get("finish_reason"),
                "id": source.get("id"),
                "usage": source.get("usage") or {},
            }

        if "receipt_id" in source and "receipt_version" in source:
            return {
                "receipt_id": source.get("receipt_id"),
                "receipt": dict(source),
                "salt": None,
                "privacy": source.get("privacy"),
                "model": source.get("model_id"),
                "finish_reason": None,
                "id": None,
                "usage": {},
            }

        nested = source.get("idemcore")
        if isinstance(nested, Mapping):
            return extract_receipt_payload(nested)

    return None


def _is_v2_log(log_text: str) -> bool:
    for line in log_text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        return stripped == "FORMAT idemcore-log/v2"
    return False


def _verify_v2_log_open(log_text: str) -> tuple[bool | None, list[str], dict[str, Any]]:
    try:
        from idemcore_verify import core as verify_core
    except ImportError:
        return None, [], {}
    res = verify_core.verify_v2_log(log_text)
    return bool(res.ok), list(res.errors), dict(res.details)


def verify_haystack_receipt(
    source: Any,
    *,
    keys: Any = None,
    log_text: str | None = None,
    messages: Sequence[Mapping[str, Any]] | None = None,
    salt: str | bytes | None = None,
    output_token_ids: Sequence[int] | None = None,
    output_text: str | None = None,
    check_signature: bool = True,
    raise_on_failure: bool = False,
) -> ReceiptVerification:
    """Verify the signed Idemcore receipt attached to a Haystack ChatMessage or output dict."""
    payload = extract_receipt_payload(source)
    if not payload or not isinstance(payload.get("receipt"), Mapping):
        raise IdemcoreReceiptError("No Idemcore receipt found on the supplied object.")

    receipt = payload["receipt"]
    if salt is None:
        salt = payload.get("salt")
    if output_text is None:
        text_attr = getattr(source, "text", None)
        if isinstance(text_attr, str):
            output_text = text_attr

    verification = verify_receipt(
        receipt,
        keys=keys,
        log_text=log_text,
        messages=messages,
        salt=salt,
        output_token_ids=output_token_ids,
        output_text=output_text,
        check_signature=check_signature,
    )

    log_ok: bool | None = None
    log_errors: list[str] = []
    log_details: dict[str, Any] = {}
    if log_text is not None and _is_v2_log(log_text):
        log_ok, log_errors, log_details = _verify_v2_log_open(log_text)

    ok = bool(verification.ok) and (log_ok is not False)
    result = ReceiptVerification(
        ok=ok,
        receipt_id=payload.get("receipt_id") or receipt.get("receipt_id"),
        verification=verification,
        log_ok=log_ok,
        log_errors=log_errors,
        log_details=log_details,
    )
    if raise_on_failure and not result.ok:
        raise IdemcoreReceiptError(
            f"Idemcore receipt verification failed for {result.receipt_id or 'unknown'}."
        )
    return result
