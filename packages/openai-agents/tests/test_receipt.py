# SPDX-License-Identifier: Apache-2.0
"""Unit tests for receipt extraction, thread-safe ledger, and offline Ed25519 verification."""

from __future__ import annotations

import base64
import threading
from typing import Any

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from idemcore_openai_agents import (
    IdemcoreReceiptError,
    ReceiptLedger,
    compute_receipt_sha256,
    extract_receipt,
    extract_receipt_fields,
    verify_receipt,
)

from receipt_support import SIGNING_KEY, TEST_KEY_ID, receipt_body, sign_body


def _make_signed_receipt(
    *,
    sig_field: str = "signature",
    sig_encoding: str = "base64url",
    receipt_id: str = "rcpt_test_001",
) -> tuple[dict[str, Any], Ed25519PrivateKey]:
    priv = SIGNING_KEY
    unsigned: dict[str, Any] = receipt_body(priv, receipt_id=receipt_id, model="qwen3-30b-a3b-fp8", output_text_hash="a" * 64)
    sig_bytes = sign_body(priv, unsigned)
    if sig_encoding == "hex":
        encoded: Any = sig_bytes.hex()
    elif sig_encoding == "base64url":
        encoded = base64.urlsafe_b64encode(sig_bytes).decode("ascii").rstrip("=")
    elif sig_encoding == "mapping":
        encoded = {"alg": "Ed25519", "value": base64.b64encode(sig_bytes).decode("ascii")}
    else:
        encoded = base64.b64encode(sig_bytes).decode("ascii")
    signed = dict(unsigned)
    signed[sig_field] = encoded
    return signed, priv


def test_verify_receipt_all_key_formats() -> None:
    receipt, priv = _make_signed_receipt()
    pub = priv.public_key()
    raw_pub = pub.public_bytes(Encoding.Raw, PublicFormat.Raw)
    pem_pub = pub.public_bytes(Encoding.PEM, PublicFormat.SubjectPublicKeyInfo).decode("ascii")
    jwk_pub = {"kty": "OKP", "crv": "Ed25519", "x": base64.urlsafe_b64encode(raw_pub).decode().rstrip("=")}

    expected_sha = compute_receipt_sha256(receipt)
    for key_material in (
        pub,
        pem_pub,
        pem_pub.encode("ascii"),
        raw_pub,
        raw_pub.hex(),
        base64.b64encode(raw_pub).decode("ascii"),
        jwk_pub,
        {"public_key": raw_pub.hex()},
    ):
        res = verify_receipt(receipt, public_key=key_material, expected_sha256=expected_sha)
        assert res.ok is True
        assert bool(res) is True
        assert res.receipt_id == "rcpt_test_001"
        assert res.key_id == TEST_KEY_ID
        assert res.receipt_sha256 == expected_sha
        assert res.errors == []


def test_verify_receipt_accepts_base64url_signatures_only() -> None:
    receipt, priv = _make_signed_receipt(sig_encoding="base64url")
    assert verify_receipt(receipt, public_key=priv.public_key()).ok is True
    for sig_field, enc in (("sig", "base64url"), ("signature", "hex"), ("signature", "base64"), ("signature", "mapping")):
        receipt, priv = _make_signed_receipt(sig_field=sig_field, sig_encoding=enc)
        res = verify_receipt(receipt, public_key=priv.public_key())
        assert res.ok is False


def test_verify_receipt_tampered_payload_fails() -> None:
    receipt, priv = _make_signed_receipt()
    tampered = dict(receipt)
    tampered["output_text_hash"] = "b" * 64
    res = verify_receipt(tampered, public_key=priv.public_key())
    assert res.ok is False
    assert any("signature verification failed" in err.lower() for err in res.errors)

    with pytest.raises(IdemcoreReceiptError):
        verify_receipt(tampered, public_key=priv.public_key(), raise_on_error=True)


def test_verify_receipt_sha256_mismatch() -> None:
    receipt, priv = _make_signed_receipt()
    res = verify_receipt(receipt, public_key=priv.public_key(), expected_sha256="0" * 64)
    assert res.ok is False
    assert any("sha-256 mismatch" in err.lower() for err in res.errors)


def test_verify_receipt_missing_signature_and_optional_mode() -> None:
    unsigned = {"receipt_id": "rcpt_unsigned", "receipt_version": "r1"}
    res_strict = verify_receipt(unsigned)
    assert res_strict.ok is False
    assert any("does not contain" in err.lower() for err in res_strict.errors)

    res_optional = verify_receipt(unsigned, require_signature=False)
    assert res_optional.ok is True
    assert res_optional.receipt_sha256 == compute_receipt_sha256(unsigned)


def test_verify_receipt_missing_input() -> None:
    res = verify_receipt(None)
    assert res.ok is False
    with pytest.raises(IdemcoreReceiptError):
        verify_receipt({}, raise_on_error=True)


def test_extract_receipt_fields_and_headers() -> None:
    receipt, _ = _make_signed_receipt(receipt_id="rcpt_hdr_01")
    fields = extract_receipt_fields(
        {"idemcore": {"receipt": receipt, "salt": "s123", "privacy": "private"}},
        headers={"X-Idemcore-Receipt-Id": "rcpt_fallback"},
    )
    assert fields["idemcore_receipt"] == receipt
    assert fields["idemcore_receipt_id"] == "rcpt_hdr_01"
    assert fields["idemcore_receipt_sha256"] == compute_receipt_sha256(receipt)
    assert fields["idemcore_salt"] == "s123"
    assert fields["idemcore_privacy"] == "private"


def test_receipt_ledger_thread_safety() -> None:
    ledger = ReceiptLedger()
    total_threads = 8
    per_thread = 25

    def _worker(tid: int) -> None:
        for i in range(per_thread):
            rcpt = {"receipt_id": f"rcpt_{tid}_{i}", "receipt_version": "r1"}
            fields = extract_receipt_fields({"idemcore": {"receipt": rcpt}})
            ledger.record(
                model="qwen3-30b-a3b-fp8",
                response_id=f"resp_{tid}_{i}",
                fields=fields,
            )

    threads = [threading.Thread(target=_worker, args=(t,)) for t in range(total_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(ledger) == total_threads * per_thread
    assert len(ledger.receipts) == total_threads * per_thread
    assert ledger.last_receipt is not None
    assert extract_receipt(ledger) == ledger.last_receipt

    ledger.clear()
    assert len(ledger) == 0
    assert ledger.last_receipt is None
