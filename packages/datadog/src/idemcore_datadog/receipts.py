"""Receipt ledger and offline Ed25519 verification helpers for the Idemcore Datadog LLM Observability integration."""

from __future__ import annotations

import base64
import copy
import hashlib
import hmac
import json
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

try:  # optional extra: idemcore-datadog[verify]
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    _CRYPTOGRAPHY_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised through monkeypatched tests
    InvalidSignature = Exception  # type: ignore[assignment,misc]
    serialization = None  # type: ignore[assignment]
    Ed25519PublicKey = Any  # type: ignore[assignment,misc]
    _CRYPTOGRAPHY_AVAILABLE = False

CRYPTOGRAPHY_MISSING_REASON = "signature_verification_unavailable"

_SIGNATURE_FIELDS = frozenset({"signature", "sig"})


@dataclass(frozen=True)
class ReceiptEntry:
    """A single signed receipt recorded by ReceiptLedger."""

    receipt: dict[str, Any]
    receipt_sha256: str | None
    response_id: str | None
    model: str | None
    recorded_at: str


@dataclass(frozen=True)
class ReceiptVerificationResult:
    """Outcome of offline Ed25519 and SHA-256 receipt verification."""

    valid: bool
    reason: str
    receipt_sha256: str | None = None
    key_id: str | None = None
    signature_verified: bool = False
    hash_verified: bool = False


class ReceiptLedger:
    """Thread-safe in-memory ledger of Idemcore receipts across model turns."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: list[ReceiptEntry] = []

    def record(
        self,
        receipt: Mapping[str, Any],
        *,
        receipt_sha256: str | None = None,
        response_id: str | None = None,
        model: str | None = None,
    ) -> ReceiptEntry:
        """Append a receipt snapshot to the ledger and return the stored entry."""
        snapshot = copy.deepcopy(dict(receipt))
        digest = receipt_sha256 or compute_receipt_sha256(snapshot)
        entry = ReceiptEntry(
            receipt=snapshot,
            receipt_sha256=digest,
            response_id=response_id,
            model=model,
            recorded_at=datetime.now(timezone.utc).isoformat(),
        )
        with self._lock:
            self._entries.append(entry)
        return entry

    @property
    def last_receipt(self) -> dict[str, Any] | None:
        """Return a copy of the most recently recorded receipt, if any."""
        with self._lock:
            if not self._entries:
                return None
            return copy.deepcopy(self._entries[-1].receipt)

    @property
    def last_receipt_entry(self) -> ReceiptEntry | None:
        """Return the most recently recorded ReceiptEntry, if any."""
        with self._lock:
            if not self._entries:
                return None
            entry = self._entries[-1]
            return ReceiptEntry(
                receipt=copy.deepcopy(entry.receipt),
                receipt_sha256=entry.receipt_sha256,
                response_id=entry.response_id,
                model=entry.model,
                recorded_at=entry.recorded_at,
            )

    @property
    def receipts(self) -> list[dict[str, Any]]:
        """Return copies of all recorded receipts in chronological order."""
        with self._lock:
            return [copy.deepcopy(e.receipt) for e in self._entries]

    @property
    def receipt_entries(self) -> list[ReceiptEntry]:
        """Return copies of all recorded ReceiptEntry objects."""
        with self._lock:
            return [
                ReceiptEntry(
                    receipt=copy.deepcopy(e.receipt),
                    receipt_sha256=e.receipt_sha256,
                    response_id=e.response_id,
                    model=e.model,
                    recorded_at=e.recorded_at,
                )
                for e in self._entries
            ]

    def clear_receipts(self) -> None:
        """Remove all recorded receipts from the ledger."""
        with self._lock:
            self._entries.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)


def canonical_receipt_bytes(receipt: Mapping[str, Any]) -> bytes:
    """Serialize receipt payload fields (excluding signature) to canonical JSON bytes."""
    payload = {k: v for k, v in receipt.items() if k not in _SIGNATURE_FIELDS}
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")


def compute_receipt_sha256(receipt: Mapping[str, Any]) -> str:
    """Compute the lowercase hex SHA-256 digest of a canonical receipt payload."""
    return hashlib.sha256(canonical_receipt_bytes(receipt)).hexdigest()


def extract_receipt(
    payload: Mapping[str, Any] | None,
    headers: Mapping[str, str] | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    """Extract an Idemcore receipt and SHA-256 digest from body JSON and/or headers."""
    receipt: dict[str, Any] | None = None
    digest: str | None = None

    if isinstance(payload, Mapping):
        for key in ("idemcore_receipt", "receipt"):
            candidate = payload.get(key)
            if isinstance(candidate, Mapping):
                receipt = dict(candidate)
                break
        if receipt is None:
            nested = payload.get("idemcore")
            if isinstance(nested, Mapping) and isinstance(nested.get("receipt"), Mapping):
                receipt = dict(nested["receipt"])
        for key in ("receipt_sha256", "idemcore_receipt_sha256"):
            val = payload.get(key)
            if isinstance(val, str) and val.strip():
                digest = val.strip().lower()
                break

    lowered_headers = {k.lower(): v for k, v in headers.items()} if headers else {}

    if receipt is None:
        raw_header = lowered_headers.get("x-idemcore-receipt")
        if raw_header:
            parsed = _decode_header_receipt(raw_header)
            if parsed is not None:
                receipt = parsed

    if digest is None:
        hdr_digest = lowered_headers.get("x-idemcore-receipt-sha256")
        if hdr_digest and hdr_digest.strip():
            digest = hdr_digest.strip().lower()

    if receipt is not None and digest is None:
        for key in ("receipt_sha256", "sha256"):
            val = receipt.get(key)
            if isinstance(val, str) and val.strip():
                digest = val.strip().lower()
                break
        if digest is None:
            digest = compute_receipt_sha256(receipt)

    return receipt, digest


def _decode_header_receipt(raw: str) -> dict[str, Any] | None:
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
    except (ValueError, UnicodeDecodeError, json.JSONDecodeError):
        return None


def _decode_bytes(value: bytes | str, *, expected_len: int) -> bytes:
    if isinstance(value, (bytes, bytearray)):
        raw = bytes(value)
        if len(raw) == expected_len:
            return raw
        raise ValueError(f"Expected {expected_len} bytes, got {len(raw)}")
    if not isinstance(value, str):
        raise ValueError("Expected bytes or string")  # noqa: TRY004
    text = value.strip()
    if not text:
        raise ValueError("Empty value")
    if len(text) == expected_len * 2:
        try:
            raw = bytes.fromhex(text)
            if len(raw) == expected_len:
                return raw
        except ValueError:
            pass

    padded = text + "=" * (-len(text) % 4)
    for decoder in (base64.urlsafe_b64decode, base64.b64decode):
        try:
            raw = decoder(padded.encode("ascii"))
            if len(raw) == expected_len:
                return raw
        except (ValueError, TypeError):
            continue

    raise ValueError(f"Could not decode {expected_len}-byte value from hex or base64")


def cryptography_available() -> bool:
    """Return True when the optional cryptography extra is importable."""
    return bool(_CRYPTOGRAPHY_AVAILABLE)


def _load_public_key(key: Any) -> Any:
    if isinstance(key, Ed25519PublicKey):
        return key
    if isinstance(key, str) and "BEGIN PUBLIC KEY" in key:
        loaded = serialization.load_pem_public_key(key.encode("utf-8"))
        if not isinstance(loaded, Ed25519PublicKey):
            raise ValueError("PEM key is not an Ed25519 public key")
        return loaded
    if isinstance(key, bytes) and b"BEGIN PUBLIC KEY" in key:
        loaded = serialization.load_pem_public_key(key)
        if not isinstance(loaded, Ed25519PublicKey):
            raise ValueError("PEM key is not an Ed25519 public key")
        return loaded
    raw = _decode_bytes(key, expected_len=32)
    return Ed25519PublicKey.from_public_bytes(raw)


def verify_receipt(
    receipt: Mapping[str, Any] | None,
    *,
    public_key: bytes | str | Ed25519PublicKey | None = None,
    expected_sha256: str | None = None,
    signature: bytes | str | None = None,
) -> ReceiptVerificationResult:
    """Verify an Idemcore receipt offline using canonical SHA-256 and Ed25519.

    The canonical SHA-256 check uses the Python standard library. Ed25519
    signature verification needs the optional ``cryptography`` extra
    (``idemcore-datadog[verify]``). When it is not installed and the canonical
    SHA-256 check has passed, the result is not valid and ``reason`` is
    ``signature_verification_unavailable``.
    """
    if not isinstance(receipt, Mapping) or not receipt:
        return ReceiptVerificationResult(valid=False, reason="missing_receipt")

    key_id_val = receipt.get("key_id") or receipt.get("kid")
    key_id = str(key_id_val) if key_id_val is not None else None

    canonical = canonical_receipt_bytes(receipt)
    computed_sha256 = hashlib.sha256(canonical).hexdigest()

    hash_verified = True
    if expected_sha256 is not None:
        normalized_expected = expected_sha256.strip().lower()
        if not hmac.compare_digest(computed_sha256, normalized_expected):
            return ReceiptVerificationResult(
                valid=False,
                reason="sha256_mismatch",
                receipt_sha256=computed_sha256,
                key_id=key_id,
                signature_verified=False,
                hash_verified=False,
            )

    raw_sig = (
        signature if signature is not None else (receipt.get("signature") or receipt.get("sig"))
    )
    if raw_sig is None or (isinstance(raw_sig, str) and not raw_sig.strip()):
        return ReceiptVerificationResult(
            valid=False,
            reason="missing_signature",
            receipt_sha256=computed_sha256,
            key_id=key_id,
            signature_verified=False,
            hash_verified=hash_verified,
        )

    try:
        sig_bytes = _decode_bytes(raw_sig, expected_len=64)
    except ValueError:
        return ReceiptVerificationResult(
            valid=False,
            reason="invalid_signature_encoding",
            receipt_sha256=computed_sha256,
            key_id=key_id,
            signature_verified=False,
            hash_verified=hash_verified,
        )

    if not _CRYPTOGRAPHY_AVAILABLE:
        return ReceiptVerificationResult(
            valid=False,
            reason=CRYPTOGRAPHY_MISSING_REASON,
            receipt_sha256=computed_sha256,
            key_id=key_id,
            signature_verified=False,
            hash_verified=hash_verified,
        )

    raw_key = public_key if public_key is not None else receipt.get("public_key")
    if raw_key is None:
        return ReceiptVerificationResult(
            valid=False,
            reason="missing_public_key",
            receipt_sha256=computed_sha256,
            key_id=key_id,
            signature_verified=False,
            hash_verified=hash_verified,
        )

    try:
        pub = _load_public_key(raw_key)
    except (ValueError, TypeError):
        return ReceiptVerificationResult(
            valid=False,
            reason="invalid_public_key",
            receipt_sha256=computed_sha256,
            key_id=key_id,
            signature_verified=False,
            hash_verified=hash_verified,
        )

    try:
        pub.verify(sig_bytes, canonical)
    except InvalidSignature:
        return ReceiptVerificationResult(
            valid=False,
            reason="invalid_signature",
            receipt_sha256=computed_sha256,
            key_id=key_id,
            signature_verified=False,
            hash_verified=hash_verified,
        )

    return ReceiptVerificationResult(
        valid=True,
        reason="ok",
        receipt_sha256=computed_sha256,
        key_id=key_id,
        signature_verified=True,
        hash_verified=hash_verified,
    )
