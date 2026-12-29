# SPDX-License-Identifier: Apache-2.0
# GENERATED FILE. Do not edit. Source: shared/receipt-verifier/receipt_l1.py
# Regenerate with: python3 scripts/sync-receipt-verifier.py
"""Offline L1 verification of Idemcore receipts (formats r1, r2 and r6-draft).

Follows the L1 rules of the Idemcore Python SDK 0.5.2: receipt format and Ed25519
signature over the signing domain followed by the canonical JSON body, checked
against a trusted key set.
"""
from __future__ import annotations

import base64
import datetime
import hashlib
import json
import re
from typing import Any, Dict, List, Mapping, Optional, Tuple

#: Idemcore receipt-signing public keys (public halves), bundled so receipts
#: verify offline. The live set is published at ``GET /v1/keys``.
DEFAULT_TRUSTED_KEYS: List[Dict[str, str]] = [
    {"kty": "OKP", "crv": "Ed25519", "x": "AdQX-eipjpmqi4GDvqYHIep2Vb7l5Vas4xncNN453OY",
     "kid": "ed25519:2fab59995ac55e4f"},
]

RECEIPT_VERSION = "r2"
RECEIPT_VERSIONS = ("r1", "r2", "r6-draft")
#: r6-draft: DRAFT receipt format whose log commitment is ``log_chain`` over a format v2 log.
R6_DRAFT = "r6-draft"
LOG_V2 = "idemcore-log/v2"
SIG_DOMAIN = b"idemcore-receipt/r1\n"
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_HEX16 = re.compile(r"^[0-9a-f]{16}$")
_ISSUED = re.compile(r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(\.\d{1,6})?Z$")
_KEY_ID = re.compile(r"ed25519:[0-9a-f]{16}")
_ISSUED_PARTS = re.compile(r"(\d{4})-(\d\d)-(\d\d)T(\d\d):(\d\d):(\d\d)(?:\.\d{1,6})?Z", re.ASCII)
_SIGNATURE = re.compile(r"[A-Za-z0-9_-]{86}")  # Ed25519 signature: 64 bytes, base64url without padding
_COMMON = {
    "receipt_version": str, "receipt_id": str, "issued_at": str, "tenant_id": str,
    "model_id": str, "weights_hash": str, "engine_build": str,
    "privacy": str, "prompt_hash": str, "params_hash": str, "decoding": str,
    "prompt_tokens": int, "output_tokens": int, "output_token_hash": str,
    "chain_digest": str, "log_ref": str, "key_id": str, "signature": str,
}
_REQUIRED_R2 = dict(_COMMON, variant=int, chain_check=str, engine_version=str)
_REQUIRED_R1 = dict(_COMMON, seed=int)
#: r1 receipts carry two more string fields under their earlier names (the r2
#: ``chain_check`` and ``engine_version``); they are bound by the signature.
_R1_LEGACY_COUNT = 2
#: input_commitment_sha256, output_commitment_sha256 and output_tokens_sha256: optional SHA-256
#: commitments on multimodal (vision and OCR) receipts.
_OPTIONAL = {"finish_reason": str, "request_id": str, "output_text_hash": str,
             "input_commitment_sha256": str, "output_commitment_sha256": str, "output_tokens_sha256": str}
_COMMITMENTS = ("input_commitment_sha256", "output_commitment_sha256", "output_tokens_sha256")
_HASH_FIELDS = ("weights_hash", "prompt_hash", "params_hash", "output_token_hash", "chain_digest")
# r6-draft (the draft rules are all in this block): no chain_digest / chain_check; adds log_format and log_chain.
_REQUIRED_R6 = dict({k: v for k, v in _COMMON.items() if k != "chain_digest"},
                    variant=int, engine_version=str, log_format=str, log_chain=str)
_HASH_FIELDS_R6 = ("weights_hash", "prompt_hash", "params_hash", "output_token_hash", "log_chain")
_OPTIONAL_LISTS = ("attachments",)  # r6-draft: a non-empty list when present
#: r6-draft attachment entries: name and sha256, plus the image metadata the API signs with vision and OCR receipts.
_ATTACHMENT_META = ("id", "bytes", "mime", "width", "height", "uploaded_at", "exif")
_ATT_MIMES = ("image/jpeg", "image/png", "image/webp", "image/heic", "image/heif")
_SAFE_INT = 2 ** 53 - 1


def _r1_legacy(r: Mapping[str, Any]) -> List[str]:
    known = set(_REQUIRED_R1) | set(_OPTIONAL)
    return sorted(k for k in r if k not in known)


def chain_check_field(r: Mapping[str, Any]) -> str:
    """Name of the 16-hex chain check field for this receipt's version
    (``chain_check`` in r2; its earlier name in r1)."""
    if r.get("receipt_version") in ("r2", R6_DRAFT):
        return "chain_check"
    for k in _r1_legacy(r):
        if isinstance(r.get(k), str) and _HEX16.match(r[k]):
            return k
    return "chain_check"


def b64u(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).rstrip(b"=").decode()


def b64u_decode(s: str) -> bytes:
    if not isinstance(s, str) or not re.match(r"^[A-Za-z0-9_-]*$", s):
        raise ValueError("not base64url")
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


def _calendar_ok(ts: str) -> bool:
    """Calendar check of issued_at (shape already checked): a real date, hour 0-23, minute 0-59, second 0-60 (a leap second stays valid)."""
    m = _ISSUED_PARTS.fullmatch(ts)
    if not m:
        return False
    y, mo, d, h, mi, s = (int(x) for x in m.groups())
    try:
        datetime.date(y, mo, d)
    except ValueError:
        return False
    return h <= 23 and mi <= 59 and s <= 60


def _check_canonical(v: Any, path: str = "$") -> None:
    if isinstance(v, bool) or v is None or isinstance(v, str):
        return
    if isinstance(v, int):
        if not -_SAFE_INT <= v <= _SAFE_INT:
            raise ValueError(f"{path}: whole number outside the safe range")
        return
    if isinstance(v, float):
        raise ValueError(f"{path}: numbers must be whole")
    if isinstance(v, (list, tuple)):
        for i, x in enumerate(v):
            _check_canonical(x, f"{path}[{i}]")
        return
    if isinstance(v, dict):
        for k, x in v.items():
            if not isinstance(k, str):
                raise ValueError(f"{path}: object keys must be strings")
            _check_canonical(x, f"{path}.{k}")
        return
    raise ValueError(f"{path}: unsupported type {type(v).__name__}")


def canonical_json(obj: Any) -> bytes:
    """Canonical JSON: keys sorted by code point, no whitespace,
    UTF-8 with non-ASCII literal, whole numbers."""
    _check_canonical(obj)
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")

#: JWK members that hold private or secret key material (OKP and EC "d", RSA "d p q dp dq qi oth", symmetric "k")
_PRIVATE_JWK_MEMBERS = ("d", "p", "q", "dp", "dq", "qi", "oth", "k")


def _whole_floats(v: Any, path: str = "$"):
    """Copy of a parsed value with whole-valued floats (20.0, 2e1) replaced by ints, and the paths changed."""
    if isinstance(v, float) and v == v and abs(v) <= _SAFE_INT and v == int(v):
        return int(v), [path]
    if isinstance(v, dict):
        out, hits = {}, []
        for k, x in v.items():
            out[k], h = _whole_floats(x, f"{path}.{k}")
            hits += h
        return out, hits
    if isinstance(v, (list, tuple)):
        out_l, hits = [], []
        for i, x in enumerate(v):
            y, h = _whole_floats(x, f"{path}[{i}]")
            out_l.append(y)
            hits += h
        return out_l, hits
    return v, []


def check_format(r: Any) -> List[str]:
    if not isinstance(r, dict):
        return ["receipt is not an object"]
    r = _whole_floats(r)[0]
    if r.get("receipt_version") not in RECEIPT_VERSIONS:
        return [f"unsupported receipt_version {r.get('receipt_version')}"]
    r6 = r["receipt_version"] == R6_DRAFT
    required = _REQUIRED_R6 if r6 else _REQUIRED_R2 if r["receipt_version"] == "r2" else _REQUIRED_R1
    chk = chain_check_field(r)
    errs: List[str] = []
    for k, t in required.items():
        if k not in r:
            errs.append(f"missing field {k}")
        elif not isinstance(r[k], t) or isinstance(r[k], bool):
            errs.append(f"field {k} must be {t.__name__}")
    extra = [k for k in r if k not in required and k not in _OPTIONAL and not (r6 and k in _OPTIONAL_LISTS)]
    if r["receipt_version"] == "r1":
        strs = [k for k in extra if isinstance(r[k], str)]
        for k in extra:
            if k not in strs:
                errs.append(f"unknown field {k}")
        if len(strs) != _R1_LEGACY_COUNT:
            errs.append(f"r1 receipt must have {_R1_LEGACY_COUNT} more string fields, found {len(strs)}")
    else:
        for k in extra:
            errs.append(f"unknown field {k}")
    for k, t in _OPTIONAL.items():
        if k in r and not isinstance(r[k], t):
            errs.append(f"field {k} must be {t.__name__}")
    if errs:
        return errs
    if r6:
        for k in _OPTIONAL_LISTS:
            if k in r and (not isinstance(r[k], list) or not r[k]):
                errs.append(f"field {k} must be a non-empty list")
        if errs:
            return errs
        for i, it in enumerate(r.get("attachments") or []):
            at = f"attachments[{i}]"
            if not isinstance(it, dict):
                errs.append(at + " must be an object")
            elif "name" not in it or "sha256" not in it or any(k not in ("name", "sha256") and k not in _ATTACHMENT_META for k in it):
                # Text-attachment receipts carry exactly name and sha256; vision and OCR receipts also carry image metadata.
                errs.append(at + " must hold name and sha256, plus the image fields id, bytes, mime, width, height, uploaded_at and exif")
            else:
                if not isinstance(it["name"], str):
                    errs.append(at + ".name must be a string")
                if not isinstance(it["sha256"], str) or not re.fullmatch(r"[0-9a-f]{64}", it["sha256"]):
                    errs.append(at + ".sha256 must be 64 lowercase hex")
                if "id" in it and (not isinstance(it["id"], str) or not re.fullmatch(r"att_[0-9a-f]{24}", it["id"])):
                    errs.append(at + ".id must be att_ followed by 24 lowercase hex")
                for k in ("bytes", "width", "height"):
                    if k in it and (not isinstance(it[k], int) or isinstance(it[k], bool) or it[k] < 1):
                        errs.append(at + "." + k + " must be a whole number of at least 1")
                if "mime" in it and (not isinstance(it["mime"], str) or it["mime"] not in _ATT_MIMES):
                    errs.append(at + ".mime is not a supported image format")
                if "uploaded_at" in it and (not isinstance(it["uploaded_at"], str)
                                            or not re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(\.\d{1,6})?Z", it["uploaded_at"])):
                    errs.append(at + ".uploaded_at must be RFC 3339 UTC (Z)")
                if "exif" in it:
                    e = it["exif"]
                    if not isinstance(e, dict) or not e:
                        errs.append(at + ".exif must be a non-empty object")
                    else:
                        for k, x in e.items():
                            if k not in ("datetime_original", "make", "model"):
                                errs.append(at + ".exif: unknown field " + str(k))
                            elif not isinstance(x, str) or not x or len(x) > 64:
                                errs.append(at + ".exif." + k + " must be a string (max 64)")
        if errs:
            return errs
    for k in (_HASH_FIELDS_R6 if r6 else _HASH_FIELDS):
        if not _HEX64.match(r[k]):
            errs.append(f"{k} must be 64 lowercase hex")
    if r6 and r["log_format"] != LOG_V2:
        errs.append(f"log_format must be {LOG_V2}")
    if "output_text_hash" in r and not _HEX64.match(r["output_text_hash"]):
        errs.append("output_text_hash must be 64 lowercase hex")
    for k in _COMMITMENTS:
        if k in r and not _HEX64.match(r[k]):
            errs.append(f"{k} must be 64 lowercase hex")
    if not r6 and (not isinstance(r.get(chk), str) or not _HEX16.match(r[chk])):
        errs.append(f"{chk} must be 16 lowercase hex")
    if not _KEY_ID.fullmatch(r["key_id"]):
        errs.append("key_id must be ed25519: followed by 16 lowercase hex digits")
    if not _SIGNATURE.fullmatch(r["signature"]):
        errs.append("signature must be 86 base64url characters (64 bytes, no padding)")
    if r["privacy"] not in ("hash_only", "full"):
        errs.append("privacy must be hash_only or full")
    if r["prompt_tokens"] < 1 or r["output_tokens"] < 0:
        errs.append("token counts out of range")
    if not _ISSUED.match(r["issued_at"]):
        errs.append("issued_at must be RFC 3339 UTC (Z)")
    elif not _calendar_ok(r["issued_at"]):
        errs.append("issued_at is not a date and time that exist on the calendar")
    try:
        canonical_json(r)
    except ValueError as e:
        errs.append(str(e))
    return errs


def signing_payload(receipt: Mapping[str, Any]) -> bytes:
    return SIG_DOMAIN + canonical_json(_whole_floats({k: v for k, v in receipt.items() if k != "signature"})[0])


def key_id_for(raw: bytes) -> str:
    return "ed25519:" + hashlib.sha256(raw).hexdigest()[:16]


def is_signature(value: Any) -> bool:
    return isinstance(value, str) and _SIGNATURE.fullmatch(value) is not None


def trusted_key_from_jwk(jwk: Any) -> Tuple[str, bytes]:
    """Return (key_id, raw public key) for an Ed25519 public JWK."""
    if not isinstance(jwk, Mapping):
        raise ValueError("not an Ed25519 public JWK")
    if any(m in jwk for m in _PRIVATE_JWK_MEMBERS):
        raise ValueError("key object carries a private component; load the public key instead")
    if jwk.get("kty") != "OKP" or jwk.get("crv") != "Ed25519" or not isinstance(jwk.get("x"), str):
        raise ValueError("not an Ed25519 public JWK")
    raw = b64u_decode(jwk["x"])
    if len(raw) != 32:
        raise ValueError("Ed25519 public key must be 32 bytes")
    kid = key_id_for(raw)
    if "kid" in jwk and jwk["kid"] != kid:
        raise ValueError(f"kid {jwk['kid']} does not match the key bytes ({kid})")
    return kid, raw


def trusted_keys(raw_keys: Optional[List[bytes]] = None) -> Dict[str, bytes]:
    """Trusted key set by key_id. None selects the bundled production keys;
    configured keys replace them."""
    if raw_keys is None:
        return dict(trusted_key_from_jwk(k) for k in DEFAULT_TRUSTED_KEYS)
    out: Dict[str, bytes] = {}
    for raw in raw_keys:
        if len(raw) != 32:
            raise ValueError("Ed25519 public key must be 32 bytes")
        out[key_id_for(raw)] = bytes(raw)
    return out


def _ed25519_ok(raw: bytes, sig: bytes, msg: bytes) -> bool:
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    try:
        Ed25519PublicKey.from_public_bytes(raw).verify(sig, msg)
        return True
    except (InvalidSignature, ValueError):
        return False


def verify_l1(receipt: Any, keys: Optional[Mapping[str, bytes]] = None) -> Tuple[str, List[str]]:
    """Return (status, errors). status is one of ok, invalid_format, unknown_key, bad_signature."""
    try:
        errs = check_format(receipt)
    except (TypeError, ValueError, RecursionError):
        errs = ["receipt is not a valid object"]
    if errs:
        return "invalid_format", errs
    trusted = trusted_keys() if keys is None else keys
    raw = trusted.get(receipt["key_id"])
    if raw is None or key_id_for(raw) != receipt["key_id"]:
        return "unknown_key", [f"unknown key_id {receipt['key_id']} (not in the trusted key set)"]
    sig = b64u_decode(receipt["signature"])
    if len(sig) != 64 or not _ed25519_ok(raw, sig, signing_payload(receipt)):
        return "bad_signature", ["signature does not verify"]
    return "ok", []
