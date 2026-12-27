# SPDX-FileCopyrightText: Copyright (c) 2026 Idemcore. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Receipt metadata helpers shared with the upstream garak generator."""

from __future__ import annotations

import base64
import hashlib
import json
from typing import Any, Dict, Mapping, Optional


def _decode_header_receipt(raw: str) -> Optional[Dict[str, Any]]:
    text = raw.strip()
    if not text:
        return None
    if text.startswith("{"):
        try:
            obj = json.loads(text)
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            return None
    try:
        padded = text + "=" * (-len(text) % 4)
        decoded = base64.urlsafe_b64decode(padded.encode("ascii"))
        obj = json.loads(decoded.decode("utf-8"))
        return obj if isinstance(obj, dict) else None
    except (ValueError, UnicodeDecodeError):
        return None


def _compute_receipt_sha256(receipt: Mapping[str, Any]) -> str:
    canonical = json.dumps(
        receipt, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def extract_receipt_metadata(
    payload: Optional[Mapping[str, Any]] = None,
    headers: Optional[Mapping[str, str]] = None,
) -> Optional[Dict[str, Any]]:
    """Extract cryptographic receipt metadata from an Idemcore API response."""
    receipt: Optional[Dict[str, Any]] = None
    digest: Optional[str] = None
    receipt_id: Optional[str] = None

    if isinstance(payload, Mapping):
        for key in ("idemcore_receipt", "receipt"):
            candidate = payload.get(key)
            if isinstance(candidate, Mapping):
                receipt = dict(candidate)
                break
        if receipt is None:
            nested = payload.get("idemcore")
            if isinstance(nested, Mapping) and isinstance(
                nested.get("receipt"), Mapping
            ):
                receipt = dict(nested["receipt"])

        for key in ("receipt_sha256", "idemcore_receipt_sha256"):
            val = payload.get(key)
            if isinstance(val, str) and val.strip():
                digest = val.strip().lower()
                break

        for key in ("receipt_id", "idemcore_receipt_id"):
            val = payload.get(key)
            if isinstance(val, str) and val.strip():
                receipt_id = val.strip()
                break

    lowered_headers: Dict[str, str] = (
        {k.lower(): v for k, v in headers.items()} if headers else {}
    )

    if receipt is None:
        raw_header = lowered_headers.get("x-idemcore-receipt")
        if raw_header:
            receipt = _decode_header_receipt(raw_header)

    if digest is None:
        hdr_digest = lowered_headers.get("x-idemcore-receipt-sha256")
        if hdr_digest and hdr_digest.strip():
            digest = hdr_digest.strip().lower()

    if receipt_id is None:
        hdr_id = lowered_headers.get("x-idemcore-receipt-id")
        if hdr_id and hdr_id.strip():
            receipt_id = hdr_id.strip()

    if receipt is not None:
        if digest is None:
            for key in ("receipt_sha256", "sha256"):
                val = receipt.get(key)
                if isinstance(val, str) and val.strip():
                    digest = val.strip().lower()
                    break
            if digest is None:
                digest = _compute_receipt_sha256(receipt)
        if receipt_id is None:
            for key in ("receipt_id", "id"):
                val = receipt.get(key)
                if isinstance(val, str) and val.strip():
                    receipt_id = val.strip()
                    break

    if receipt is None and digest is None and receipt_id is None:
        return None

    return {
        "receipt": receipt,
        "receipt_sha256": digest,
        "receipt_id": receipt_id,
    }
