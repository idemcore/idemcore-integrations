# SPDX-License-Identifier: Apache-2.0
"""Receipt extraction, hashing, and offline Ed25519 verification helpers."""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from cryptography.hazmat.primitives.serialization import load_pem_public_key

from . import _receipt_l1 as _l1
from .errors import IdemcoreReceiptError

_SIGNATURE_FIELDS = ("signature", "sig")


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
    """Pull an Idemcore receipt dict from a LlamaIndex response, LLM, or mapping."""
    if source is None:
        return None

    # IdemcoreLLM instance exposing last_receipt
    last_receipt = getattr(source, "last_receipt", None)
    if isinstance(last_receipt, Mapping):
        return dict(last_receipt)

    # CompletionResponse / ChatResponse / ChatMessage additional_kwargs
    additional_kwargs = getattr(source, "additional_kwargs", None)
    if isinstance(additional_kwargs, Mapping):
        found = extract_receipt(additional_kwargs)
        if found is not None:
            return found

    # ChatResponse.message
    message = getattr(source, "message", None)
    if message is not None and message is not source:
        found = extract_receipt(message)
        if found is not None:
            return found

    if isinstance(source, Mapping):
        if isinstance(source.get("idemcore_receipt"), Mapping):
            return dict(source["idemcore_receipt"])
        if isinstance(source.get("receipt"), Mapping):
            return dict(source["receipt"])
        if isinstance(source.get("idemcore"), Mapping):
            nested = extract_receipt(source["idemcore"])
            if nested is not None:
                return nested
        if isinstance(source.get("additional_kwargs"), Mapping):
            nested = extract_receipt(source["additional_kwargs"])
            if nested is not None:
                return nested
        # Raw receipt dict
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


def _configured_keys(public_key: Any, keys: Mapping[str, Any] | None) -> dict[str, bytes] | None:
    """Caller-configured trusted keys, or None for the bundled production keys."""
    if public_key is not None:
        return _l1.trusted_keys([_trusted_raw_key(public_key)])
    if keys is None:
        return None
    if not isinstance(keys, Mapping):
        raise ValueError("keys must be a JWKS or a mapping of key_id to public key.")
    if isinstance(keys.get("keys"), list):
        return _l1.trusted_keys([_trusted_raw_key(entry) for entry in keys["keys"]])
    trusted: dict[str, bytes] = {}
    for kid, value in keys.items():
        raw = _trusted_raw_key(value)
        if kid != _l1.key_id_for(raw):
            raise ValueError(f"key id {kid!r} does not match the key bytes.")
        trusted[kid] = raw
    return trusted


def verify_receipt(
    source: Any,
    *,
    public_key: Any = None,
    keys: Mapping[str, Any] | None = None,
    expected_sha256: str | None = None,
    check_signature: bool = True,
    raise_on_failure: bool = False,
) -> ReceiptVerification:
    """Verify an Idemcore receipt offline without making any network requests.

    Accepts a LlamaIndex CompletionResponse, ChatResponse, ChatMessage,
    an IdemcoreLLM instance (reading last_receipt), an envelope mapping
    containing idemcore_receipt, or a raw receipt dict.

    Follows the Idemcore SDK: formats r1, r2 and r6-draft, signed with the
    idemcore-receipt/r1 domain. Without public_key or keys the bundled Idemcore
    production keys apply; supplied keys replace them. A key carried inside the
    receipt is not trusted.
    """
    receipt = extract_receipt(source)
    if receipt is None:
        result = ReceiptVerification(
            ok=False,
            errors=["No Idemcore receipt found on the supplied object."],
        )
        if raise_on_failure:
            raise IdemcoreReceiptError(result.errors[0])
        return result

    receipt_id_val = receipt.get("receipt_id")
    receipt_id = str(receipt_id_val) if isinstance(receipt_id_val, str) and receipt_id_val else None
    receipt_sha256 = compute_receipt_sha256(receipt)
    errors: list[str] = []

    if expected_sha256 is not None and receipt_sha256 != expected_sha256.lower():
        errors.append(
            f"Receipt SHA-256 mismatch: expected {expected_sha256.lower()}, got {receipt_sha256}."
        )

    if not check_signature:
        result = ReceiptVerification(
            ok=len(errors) == 0,
            receipt_id=receipt_id,
            receipt_sha256=receipt_sha256,
            key_id=str(receipt.get("key_id") or receipt.get("kid") or "") or None,
            errors=errors,
        )
        if raise_on_failure and not result.ok:
            raise IdemcoreReceiptError("; ".join(result.errors))
        return result

    key_id_str = str(receipt.get("key_id") or receipt.get("kid") or "") or None
    if not receipt.get("signature"):
        errors.append("Receipt is missing a signature field.")
    else:
        try:
            trusted = _configured_keys(public_key, keys)
        except Exception as exc:
            errors.append(f"Invalid public_key or keys: {exc}")
        else:
            errors.extend(_l1_errors(receipt, trusted))

    result = ReceiptVerification(
        ok=len(errors) == 0,
        receipt_id=receipt_id,
        receipt_sha256=receipt_sha256,
        key_id=key_id_str,
        errors=errors,
    )
    if raise_on_failure and not result.ok:
        raise IdemcoreReceiptError("; ".join(result.errors))
    return result
