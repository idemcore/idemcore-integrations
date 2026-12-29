# SPDX-License-Identifier: Apache-2.0
"""Receipt extraction, thread-safe ledger, hashing, and offline Ed25519 verification."""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import threading
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from cryptography.hazmat.primitives.serialization import load_pem_public_key

from . import _receipt_l1 as _l1
from .errors import IdemcoreReceiptError

_SIGNATURE_FIELDS = ("signature", "sig")


@dataclass(frozen=True)
class ReceiptEntry:
    """Single captured turn receipt and its metadata."""

    model: str
    response_id: str
    receipt: dict[str, Any] | None = None
    receipt_sha256: str | None = None
    receipt_id: str | None = None
    salt: str | None = None
    privacy: Any = None


class ReceiptLedger:
    """Thread-safe ledger capturing Idemcore receipts across agent turns."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: list[ReceiptEntry] = []

    def record(
        self,
        *,
        model: str,
        response_id: str,
        fields: Mapping[str, Any],
    ) -> ReceiptEntry:
        """Record a turn's extracted receipt fields and return the stored entry."""
        raw_receipt = fields.get("idemcore_receipt")
        receipt_copy = dict(raw_receipt) if isinstance(raw_receipt, Mapping) else None
        entry = ReceiptEntry(
            model=model,
            response_id=response_id,
            receipt=receipt_copy,
            receipt_sha256=(
                str(fields["idemcore_receipt_sha256"])
                if fields.get("idemcore_receipt_sha256") is not None
                else None
            ),
            receipt_id=(
                str(fields["idemcore_receipt_id"])
                if fields.get("idemcore_receipt_id") is not None
                else None
            ),
            salt=(
                str(fields["idemcore_salt"]) if fields.get("idemcore_salt") is not None else None
            ),
            privacy=fields.get("idemcore_privacy"),
        )
        with self._lock:
            self._entries.append(entry)
        return entry

    @property
    def last_entry(self) -> ReceiptEntry | None:
        """Return the most recently recorded turn entry, if any."""
        with self._lock:
            return self._entries[-1] if self._entries else None

    @property
    def last_receipt(self) -> dict[str, Any] | None:
        """Return a shallow copy of the most recently captured receipt dict, if any."""
        with self._lock:
            for entry in reversed(self._entries):
                if entry.receipt is not None:
                    return dict(entry.receipt)
            return None

    @property
    def receipts(self) -> list[dict[str, Any]]:
        """Return shallow copies of all captured receipt dicts in chronological order."""
        with self._lock:
            return [dict(e.receipt) for e in self._entries if e.receipt is not None]

    @property
    def entries(self) -> list[ReceiptEntry]:
        """Return a snapshot list of all recorded turn entries in chronological order."""
        with self._lock:
            return list(self._entries)

    def clear(self) -> None:
        """Remove all recorded entries from the ledger."""
        with self._lock:
            self._entries.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)


@dataclass
class ReceiptVerification:
    """Outcome of an offline Idemcore receipt verification check."""

    ok: bool
    receipt_id: str | None = None
    receipt_sha256: str | None = None
    key_id: str | None = None
    errors: list[str] = field(default_factory=list)

    def __bool__(self) -> bool:
        return self.ok


def canonical_json_bytes(obj: Mapping[str, Any]) -> bytes:
    """Serialize a mapping to deterministic canonical UTF-8 JSON bytes."""
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")


def compute_receipt_sha256(receipt: Mapping[str, Any]) -> str:
    """Return the lowercase hex SHA-256 digest of a receipt's canonical JSON bytes."""
    return hashlib.sha256(canonical_json_bytes(receipt)).hexdigest()


def extract_receipt_fields(
    data: Mapping[str, Any],
    headers: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Extract receipt metadata from an Idemcore API response payload and headers."""
    hdrs = {k.lower(): v for k, v in (headers or {}).items()}
    idemcore_block = data.get("idemcore") if isinstance(data.get("idemcore"), Mapping) else {}

    receipt: Mapping[str, Any] | None = None
    if isinstance(data.get("idemcore_receipt"), Mapping):
        receipt = data["idemcore_receipt"]
    elif isinstance(idemcore_block.get("receipt"), Mapping):
        receipt = idemcore_block["receipt"]
    elif isinstance(data.get("receipt"), Mapping):
        receipt = data["receipt"]

    receipt_dict = dict(receipt) if isinstance(receipt, Mapping) else None

    receipt_id = (
        idemcore_block.get("receipt_id")
        or (receipt_dict.get("receipt_id") if receipt_dict else None)
        or data.get("receipt_id")
        or hdrs.get("x-idemcore-receipt-id")
    )

    explicit_sha = (
        data.get("receipt_sha256")
        or idemcore_block.get("receipt_sha256")
        or hdrs.get("x-idemcore-receipt-sha256")
    )
    receipt_sha256 = (
        str(explicit_sha)
        if isinstance(explicit_sha, str) and explicit_sha
        else (compute_receipt_sha256(receipt_dict) if receipt_dict is not None else None)
    )

    disclosure = (
        idemcore_block.get("disclosure")
        if isinstance(idemcore_block.get("disclosure"), Mapping)
        else {}
    )
    salt = (
        data.get("idemcore_salt")
        or idemcore_block.get("salt")
        or disclosure.get("salt")
        or data.get("salt")
    )
    privacy = (
        idemcore_block.get("privacy")
        or (receipt_dict.get("privacy") if receipt_dict else None)
        or data.get("privacy")
    )

    return {
        "idemcore_receipt": receipt_dict,
        "idemcore_receipt_sha256": receipt_sha256,
        "idemcore_receipt_id": receipt_id,
        "idemcore_salt": salt,
        "idemcore_privacy": privacy,
    }


def extract_receipt(source: Any) -> dict[str, Any] | None:
    """Pull an Idemcore receipt dict from a provider, model, ledger, entry, or mapping."""
    if source is None:
        return None

    if isinstance(source, ReceiptEntry):
        return dict(source.receipt) if source.receipt is not None else None

    last_receipt = getattr(source, "last_receipt", None)
    if isinstance(last_receipt, Mapping):
        return dict(last_receipt)

    if isinstance(source, Mapping):
        if isinstance(source.get("idemcore_receipt"), Mapping):
            return dict(source["idemcore_receipt"])
        if isinstance(source.get("receipt"), Mapping):
            return dict(source["receipt"])
        if isinstance(source.get("idemcore"), Mapping):
            nested = extract_receipt(source["idemcore"])
            if nested is not None:
                return nested
        if any(k in source for k in ("receipt_id", "receipt_version", "signature", "sig")):
            return dict(source)

    return None


def _decode_bytes(value: str | bytes, *, field_name: str) -> bytes:
    if isinstance(value, (bytes, bytearray)):
        return bytes(value)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be non-empty bytes or string.")
    text = value.strip()
    if len(text) % 2 == 0 and all(c in "0123456789abcdefABCDEF" for c in text):
        try:
            return bytes.fromhex(text)
        except ValueError:
            pass
    padded = text + "=" * (-len(text) % 4)
    if "-" in text or "_" in text:
        try:
            return base64.urlsafe_b64decode(padded)
        except (binascii.Error, ValueError) as exc:
            raise ValueError(f"Could not decode {field_name} as base64url.") from exc
    try:
        return base64.b64decode(padded, validate=True)
    except (binascii.Error, ValueError):
        pass
    try:
        return base64.urlsafe_b64decode(padded)
    except (binascii.Error, ValueError):
        pass
    raise ValueError(f"Could not decode {field_name} as hex or base64.")


def _load_ed25519_public_key(key_material: Any) -> Ed25519PublicKey:
    if isinstance(key_material, Ed25519PublicKey):
        return key_material
    if isinstance(key_material, Mapping):
        if isinstance(key_material.get("x"), str):
            raw = _decode_bytes(key_material["x"], field_name="jwk.x")
            return Ed25519PublicKey.from_public_bytes(raw)
        if isinstance(key_material.get("public_key"), (str, bytes)):
            return _load_ed25519_public_key(key_material["public_key"])
        raise ValueError("Unsupported public key mapping format.")
    if isinstance(key_material, str) and "BEGIN PUBLIC KEY" in key_material:
        loaded = load_pem_public_key(key_material.encode("utf-8"))
        if not isinstance(loaded, Ed25519PublicKey):
            raise ValueError("PEM key is not an Ed25519 public key.")
        return loaded
    if isinstance(key_material, (bytes, bytearray)) and b"BEGIN PUBLIC KEY" in key_material:
        loaded = load_pem_public_key(bytes(key_material))
        if not isinstance(loaded, Ed25519PublicKey):
            raise ValueError("PEM key is not an Ed25519 public key.")
        return loaded
    raw = _decode_bytes(key_material, field_name="public_key")
    return Ed25519PublicKey.from_public_bytes(raw)


def _trusted_raw_key(key_material: Any) -> bytes:
    """Raw bytes of a caller-configured key; JWKs follow the Idemcore SDK rules."""
    if isinstance(key_material, Mapping):
        if any(m in key_material for m in _l1._PRIVATE_JWK_MEMBERS):
            raise ValueError("key object carries a private component; load the public key instead")
        if "kty" in key_material or "crv" in key_material:
            return _l1.trusted_key_from_jwk(key_material)[1]
    return _load_ed25519_public_key(key_material).public_bytes_raw()


def _l1_errors(receipt: dict[str, Any], trusted: dict[str, bytes] | None) -> list[str]:
    status, errs = _l1.verify_l1(receipt, trusted)
    if status == "ok":
        return []
    if status == "bad_signature":
        return ["Ed25519 signature verification failed."]
    return list(errs) or ["Ed25519 signature verification failed."]


def verify_receipt(
    source: Any,
    *,
    public_key: Any = None,
    expected_sha256: str | None = None,
    require_signature: bool = True,
    raise_on_error: bool = False,
) -> ReceiptVerification:
    """Verify an Idemcore receipt offline using Ed25519 and SHA-256.

    Follows the Idemcore SDK: formats r1, r2 and r6-draft, signed with the
    idemcore-receipt/r1 domain. Without public_key the bundled Idemcore production
    keys apply; a supplied public_key replaces them. A key carried inside the
    receipt is not trusted.
    """
    errors: list[str] = []
    receipt = extract_receipt(source)
    if receipt is None:
        result = ReceiptVerification(ok=False, errors=["No Idemcore receipt found in input."])
        if raise_on_error:
            raise IdemcoreReceiptError(result.errors[0])
        return result

    receipt_id = (
        str(receipt["receipt_id"])
        if isinstance(receipt.get("receipt_id"), str) and receipt["receipt_id"]
        else None
    )
    key_id = (
        str(receipt["key_id"])
        if isinstance(receipt.get("key_id"), str) and receipt["key_id"]
        else (
            str(receipt["kid"]) if isinstance(receipt.get("kid"), str) and receipt["kid"] else None
        )
    )
    receipt_sha256 = compute_receipt_sha256(receipt)

    if expected_sha256 is not None and receipt_sha256.lower() != expected_sha256.strip().lower():
        errors.append(
            f"Receipt SHA-256 mismatch: expected {expected_sha256.strip().lower()}, "
            f"got {receipt_sha256}."
        )

    if receipt.get("signature") is None:
        if require_signature:
            errors.append("Receipt does not contain an Ed25519 signature.")
    else:
        trusted: dict[str, bytes] | None = None
        try:
            if public_key is not None:
                trusted = _l1.trusted_keys([_trusted_raw_key(public_key)])
        except Exception as exc:
            errors.append(f"Public key or signature error: {exc}")
        else:
            errors.extend(_l1_errors(receipt, trusted))

    result = ReceiptVerification(
        ok=len(errors) == 0,
        receipt_id=receipt_id,
        receipt_sha256=receipt_sha256,
        key_id=key_id,
        errors=errors,
    )
    if raise_on_error and not result.ok:
        raise IdemcoreReceiptError("; ".join(errors))
    return result
