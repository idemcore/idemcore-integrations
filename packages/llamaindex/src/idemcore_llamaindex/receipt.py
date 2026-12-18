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

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from cryptography.hazmat.primitives.serialization import load_pem_public_key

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


def _resolve_public_key(
    receipt: Mapping[str, Any],
    public_key: Any = None,
    keys: Mapping[str, Any] | None = None,
) -> tuple[Ed25519PublicKey | None, str | None, str | None]:
    key_id = receipt.get("key_id") or receipt.get("kid")
    key_id_str = str(key_id) if isinstance(key_id, str) and key_id else None

    if public_key is not None:
        try:
            return _load_ed25519_public_key(public_key), key_id_str, None
        except Exception as exc:
            return None, key_id_str, f"Invalid public_key: {exc}"

    if keys is not None:
        if "keys" in keys and isinstance(keys["keys"], list):
            for entry in keys["keys"]:
                if isinstance(entry, Mapping):
                    entry_kid = entry.get("kid") or entry.get("key_id")
                    if key_id_str is None or entry_kid == key_id_str:
                        try:
                            return _load_ed25519_public_key(entry), key_id_str or entry_kid, None
                        except Exception as exc:
                            return None, key_id_str, f"Invalid JWKS key entry: {exc}"
            return None, key_id_str, f"No matching key found in JWKS for key_id={key_id_str!r}."

        if key_id_str and key_id_str in keys:
            try:
                return _load_ed25519_public_key(keys[key_id_str]), key_id_str, None
            except Exception as exc:
                return None, key_id_str, f"Invalid key for {key_id_str!r}: {exc}"
        if len(keys) == 1 and key_id_str is None:
            single_kid, single_val = next(iter(keys.items()))
            try:
                return _load_ed25519_public_key(single_val), str(single_kid), None
            except Exception as exc:
                return None, str(single_kid), f"Invalid key for {single_kid!r}: {exc}"
        return None, key_id_str, f"Key {key_id_str!r} not found in supplied keys mapping."

    return None, key_id_str, None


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

    When public_key or keys is supplied, Ed25519 signature verification runs
    directly via cryptography over the canonical JSON receipt bytes (excluding
    the signature / sig field). When neither is supplied and the optional
    idemcore SDK is installed, verification delegates to idemcore.verify_receipt.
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

    if public_key is None and keys is None:
        try:
            from idemcore import verify_receipt as sdk_verify_receipt  # type: ignore[import-not-found]
        except ImportError as exc:
            errors.append(
                "No public_key or keys provided for offline Ed25519 verification "
                "(and optional 'idemcore' SDK is not installed)."
            )
            result = ReceiptVerification(
                ok=False,
                receipt_id=receipt_id,
                receipt_sha256=receipt_sha256,
                errors=errors,
            )
            if raise_on_failure:
                raise IdemcoreReceiptError("; ".join(result.errors)) from exc
            return result

        sdk_res = sdk_verify_receipt(receipt, check_signature=True)
        sdk_ok = bool(getattr(sdk_res, "ok", False))
        if not sdk_ok:
            sdk_errors = getattr(sdk_res, "errors", None)
            if isinstance(sdk_errors, list) and sdk_errors:
                errors.extend(str(e) for e in sdk_errors)
            else:
                errors.append("Idemcore SDK receipt verification failed.")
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

    sig_field = next((f for f in _SIGNATURE_FIELDS if f in receipt), None)
    if sig_field is None or not receipt.get(sig_field):
        errors.append("Receipt is missing a signature field.")
        result = ReceiptVerification(
            ok=False,
            receipt_id=receipt_id,
            receipt_sha256=receipt_sha256,
            errors=errors,
        )
        if raise_on_failure:
            raise IdemcoreReceiptError("; ".join(result.errors))
        return result

    pub_key, key_id_str, key_err = _resolve_public_key(receipt, public_key=public_key, keys=keys)
    if key_err or pub_key is None:
        errors.append(key_err or "Could not resolve Ed25519 public key.")
        result = ReceiptVerification(
            ok=False,
            receipt_id=receipt_id,
            receipt_sha256=receipt_sha256,
            key_id=key_id_str,
            errors=errors,
        )
        if raise_on_failure:
            raise IdemcoreReceiptError("; ".join(result.errors))
        return result

    try:
        sig_bytes = _decode_bytes(receipt[sig_field], field_name=sig_field)
    except ValueError as exc:
        errors.append(str(exc))
        result = ReceiptVerification(
            ok=False,
            receipt_id=receipt_id,
            receipt_sha256=receipt_sha256,
            key_id=key_id_str,
            errors=errors,
        )
        if raise_on_failure:
            raise IdemcoreReceiptError("; ".join(result.errors)) from exc
        return result

    unsigned_payload = {k: v for k, v in receipt.items() if k not in _SIGNATURE_FIELDS}
    canonical_msg = canonical_json_bytes(unsigned_payload)
    try:
        pub_key.verify(sig_bytes, canonical_msg)
    except InvalidSignature:
        errors.append("Ed25519 signature verification failed.")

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
