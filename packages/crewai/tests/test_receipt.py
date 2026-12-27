# SPDX-License-Identifier: Apache-2.0
"""Tests for receipt extraction, thread-safe ReceiptLedger, and offline Ed25519 verification."""

from __future__ import annotations

import base64
import threading
from typing import Any

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from idemcore_crewai import (
    IdemcoreReceiptError,
    ReceiptLedger,
    canonical_json_bytes,
    compute_receipt_sha256,
    extract_receipt,
    extract_receipt_fields,
    verify_receipt,
)


def _make_signed_receipt(
    payload: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], Ed25519PrivateKey]:
    priv = Ed25519PrivateKey.generate()
    unsigned = dict(
        payload
        or {
            "receipt_id": "rcpt_crewai_001",
            "receipt_version": "r1",
            "model": "qwen3-30b-a3b-fp8",
            "key_id": "key_test_01",
        }
    )
    sig = priv.sign(canonical_json_bytes(unsigned))
    signed = dict(unsigned)
    signed["signature"] = sig.hex()
    return signed, priv


def test_verify_receipt_with_raw_hex_pem_and_jwk_keys() -> None:
    signed, priv = _make_signed_receipt()
    pub = priv.public_key()
    raw_pub = pub.public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    pem_pub = pub.public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    ).decode("utf-8")
    jwk_pub = {"kty": "OKP", "crv": "Ed25519", "x": base64.urlsafe_b64encode(raw_pub).decode()}

    expected_sha = compute_receipt_sha256(signed)

    for key_material in (pub, raw_pub, raw_pub.hex(), pem_pub, jwk_pub):
        result = verify_receipt(signed, public_key=key_material, expected_sha256=expected_sha)
        assert result.ok is True
        assert bool(result) is True
        assert result.receipt_id == "rcpt_crewai_001"
        assert result.key_id == "key_test_01"
        assert result.receipt_sha256 == expected_sha
        assert result.errors == []


def test_verify_receipt_detects_tampering_and_sha_mismatch() -> None:
    signed, priv = _make_signed_receipt()
    pub = priv.public_key()

    tampered = dict(signed)
    tampered["model"] = "qwen3-vl-30b-a3b-fp8"
    bad_sig = verify_receipt(tampered, public_key=pub)
    assert bad_sig.ok is False
    assert any("signature verification failed" in err.lower() for err in bad_sig.errors)

    bad_sha = verify_receipt(signed, public_key=pub, expected_sha256="0" * 64)
    assert bad_sha.ok is False
    assert any("sha-256 mismatch" in err.lower() for err in bad_sha.errors)

    with pytest.raises(IdemcoreReceiptError):
        verify_receipt(tampered, public_key=pub, raise_on_error=True)


def test_verify_receipt_missing_signature_and_missing_input() -> None:
    missing = verify_receipt(None)
    assert missing.ok is False
    assert "No Idemcore receipt" in missing.errors[0]

    unsigned = {"receipt_id": "rcpt_unsigned", "model": "qwen3-30b-a3b-fp8"}
    strict = verify_receipt(unsigned, require_signature=True)
    assert strict.ok is False
    assert any("signature" in err.lower() for err in strict.errors)

    relaxed = verify_receipt(unsigned, require_signature=False)
    assert relaxed.ok is True
    assert relaxed.receipt_id == "rcpt_unsigned"


def test_extract_receipt_fields_from_nested_and_headers() -> None:
    signed, _ = _make_signed_receipt()
    data = {
        "id": "chatcmpl_1",
        "idemcore": {
            "receipt": signed,
            "receipt_id": "rcpt_crewai_001",
            "disclosure": {"salt": "salt_abc"},
            "privacy": "public",
        },
    }
    fields = extract_receipt_fields(data, {"X-Idemcore-Receipt-Id": "rcpt_header"})
    assert fields["idemcore_receipt"] == signed
    assert fields["idemcore_receipt_id"] == "rcpt_crewai_001"
    assert fields["idemcore_receipt_sha256"] == compute_receipt_sha256(signed)
    assert fields["idemcore_salt"] == "salt_abc"
    assert fields["idemcore_privacy"] == "public"
    assert extract_receipt(data) == signed


def test_receipt_ledger_thread_safety() -> None:
    ledger = ReceiptLedger()
    num_threads = 8
    per_thread = 25
    errors: list[Exception] = []

    def worker(tid: int) -> None:
        try:
            for i in range(per_thread):
                ledger.record(
                    model="qwen3-30b-a3b-fp8",
                    response_id=f"resp_{tid}_{i}",
                    fields={
                        "idemcore_receipt": {"receipt_id": f"rcpt_{tid}_{i}"},
                        "idemcore_receipt_id": f"rcpt_{tid}_{i}",
                        "idemcore_receipt_sha256": "a" * 64,
                    },
                )
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(t,)) for t in range(num_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []
    assert len(ledger) == num_threads * per_thread
    assert len(ledger.receipts) == num_threads * per_thread
    assert ledger.last_receipt is not None
    assert extract_receipt(ledger) == ledger.last_receipt

    ledger.clear()
    assert len(ledger) == 0
    assert ledger.last_receipt is None
