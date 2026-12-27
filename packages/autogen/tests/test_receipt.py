# SPDX-License-Identifier: Apache-2.0
"""Unit tests for thread-safe ReceiptLedger and offline Ed25519 verify_receipt."""

from __future__ import annotations

import base64
import threading
from typing import Any

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from idemcore_autogen import (
    IdemcoreReceiptError,
    ReceiptLedger,
    canonical_json_bytes,
    compute_receipt_sha256,
    extract_receipt_fields,
    verify_receipt,
)


def _signed_receipt(
    priv: Ed25519PrivateKey,
    *,
    receipt_id: str = "rcpt_001",
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "receipt_version": "r1",
        "receipt_id": receipt_id,
        "key_id": "idemcore-k1",
        "model": "qwen3-30b-a3b-fp8",
        "output_sha256": "b" * 64,
    }
    sig = priv.sign(canonical_json_bytes(body))
    signed = dict(body)
    signed["signature"] = base64.urlsafe_b64encode(sig).decode("ascii").rstrip("=")
    return signed


def test_verify_receipt_key_formats() -> None:
    priv = Ed25519PrivateKey.generate()
    pub = priv.public_key()
    raw = pub.public_bytes(Encoding.Raw, PublicFormat.Raw)
    pem = pub.public_bytes(Encoding.PEM, PublicFormat.SubjectPublicKeyInfo).decode("ascii")
    jwk = {
        "kty": "OKP",
        "crv": "Ed25519",
        "x": base64.urlsafe_b64encode(raw).decode("ascii").rstrip("="),
    }

    receipt = _signed_receipt(priv)
    sha = compute_receipt_sha256(receipt)

    for key_material in (pub, raw, raw.hex(), pem, jwk):
        res = verify_receipt(receipt, public_key=key_material, expected_sha256=sha)
        assert res.ok
        assert bool(res) is True
        assert res.receipt_id == "rcpt_001"
        assert res.key_id == "idemcore-k1"
        assert res.receipt_sha256 == sha


def test_verify_receipt_tampered_and_error_cases() -> None:
    priv = Ed25519PrivateKey.generate()
    raw = priv.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
    receipt = _signed_receipt(priv)

    tampered = dict(receipt)
    tampered["output_sha256"] = "c" * 64
    res = verify_receipt(tampered, public_key=raw)
    assert not res.ok
    assert any("Ed25519" in err for err in res.errors)

    sha_mismatch = verify_receipt(receipt, public_key=raw, expected_sha256="0" * 64)
    assert not sha_mismatch.ok
    assert any("SHA-256 mismatch" in err for err in sha_mismatch.errors)

    unsigned = dict(receipt)
    unsigned.pop("signature")
    no_sig = verify_receipt(unsigned, public_key=raw, require_signature=True)
    assert not no_sig.ok
    assert verify_receipt(unsigned, require_signature=False).ok

    with pytest.raises(IdemcoreReceiptError):
        verify_receipt({}, raise_on_error=True)


def test_receipt_ledger_thread_safety() -> None:
    ledger = ReceiptLedger()
    num_threads = 8
    per_thread = 25
    errors: list[Exception] = []

    def worker(tid: int) -> None:
        try:
            for i in range(per_thread):
                payload = {
                    "idemcore": {
                        "receipt": {
                            "receipt_id": f"rcpt_{tid}_{i}",
                            "receipt_version": "r1",
                        }
                    }
                }
                fields = extract_receipt_fields(payload)
                ledger.record(
                    model="qwen3-30b-a3b-fp8",
                    response_id=f"resp_{tid}_{i}",
                    fields=fields,
                )
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(t,)) for t in range(num_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    assert len(ledger) == num_threads * per_thread
    assert len(ledger.receipts) == num_threads * per_thread
    assert ledger.last_receipt is not None

    ledger.clear()
    assert len(ledger) == 0
    assert ledger.last_receipt is None
