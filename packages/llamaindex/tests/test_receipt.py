# SPDX-License-Identifier: Apache-2.0
"""Unit tests for offline Idemcore receipt extraction, hashing, and Ed25519 verification."""

from __future__ import annotations

import base64
from typing import Any

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
from llama_index.core.llms import CompletionResponse

from idemcore_llamaindex import (
    IdemcoreReceiptError,
    compute_receipt_sha256,
    extract_receipt,
    verify_receipt,
)

from receipt_support import SIGNING_KEY, TEST_KEY_ID, receipt_body, sign_body


def _signed_receipt(
    priv: Ed25519PrivateKey,
    *,
    key_id: str = TEST_KEY_ID,
    sig_encoding: str = "b64url",
) -> dict[str, Any]:
    payload = receipt_body(priv, receipt_id="rcpt_verify_42", model_id="qwen3-30b-a3b-fp8")
    raw_sig = sign_body(priv, payload)
    if sig_encoding == "hex":
        sig_str = raw_sig.hex()
    elif sig_encoding == "b64url":
        sig_str = base64.urlsafe_b64encode(raw_sig).decode("ascii").rstrip("=")
    else:
        sig_str = base64.b64encode(raw_sig).decode("ascii")
    return {**payload, "signature": sig_str}


def test_verify_receipt_with_multiple_key_and_signature_encodings() -> None:
    priv = SIGNING_KEY
    pub = priv.public_key()
    raw_pub = pub.public_bytes(Encoding.Raw, PublicFormat.Raw)
    pem_pub = pub.public_bytes(Encoding.PEM, PublicFormat.SubjectPublicKeyInfo).decode("utf-8")

    rec_b64 = _signed_receipt(priv, sig_encoding="b64")
    rec = _signed_receipt(priv)
    rec_b64url = _signed_receipt(priv, sig_encoding="b64url")
    rec_hex = _signed_receipt(priv, sig_encoding="hex")

    assert verify_receipt(rec, public_key=pub).ok is True
    assert verify_receipt(rec, public_key=raw_pub).ok is True
    assert verify_receipt(rec, public_key=raw_pub.hex()).ok is True
    assert verify_receipt(rec, public_key=base64.b64encode(raw_pub).decode("ascii")).ok is True
    assert verify_receipt(rec, public_key=pem_pub).ok is True
    assert verify_receipt(rec_b64url, public_key=raw_pub).ok is True
    assert verify_receipt(rec_b64, public_key=raw_pub).ok is False
    assert verify_receipt(rec_hex, public_key=raw_pub).ok is False


def test_verify_receipt_with_keys_mapping_and_jwks() -> None:
    priv = SIGNING_KEY
    raw_pub = priv.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
    rec = _signed_receipt(priv, key_id=TEST_KEY_ID)

    res_map = verify_receipt(rec, keys={TEST_KEY_ID: raw_pub})
    assert res_map.ok is True
    assert res_map.key_id == TEST_KEY_ID
    assert res_map.receipt_id == "rcpt_verify_42"
    assert res_map.receipt_sha256 == compute_receipt_sha256(rec)

    jwks = {
        "keys": [
            {
                "kty": "OKP",
                "crv": "Ed25519",
                "kid": TEST_KEY_ID,
                "x": base64.urlsafe_b64encode(raw_pub).decode("ascii").rstrip("="),
            }
        ]
    }
    res_jwks = verify_receipt(rec, keys=jwks)
    assert bool(res_jwks) is True
    assert res_jwks.key_id == TEST_KEY_ID


def test_verify_receipt_rejects_tampered_payload() -> None:
    priv = SIGNING_KEY
    pub = priv.public_key()
    rec = _signed_receipt(priv)
    tampered = dict(rec)
    tampered["model_id"] = "tampered-model"

    res = verify_receipt(tampered, public_key=pub)
    assert res.ok is False
    assert bool(res) is False
    assert any("signature verification failed" in err for err in res.errors)

    with pytest.raises(IdemcoreReceiptError):
        verify_receipt(tampered, public_key=pub, raise_on_failure=True)


def test_verify_receipt_rejects_wrong_key_and_missing_signature() -> None:
    priv_a = Ed25519PrivateKey.generate()
    priv_b = Ed25519PrivateKey.generate()
    rec = _signed_receipt(priv_a)

    wrong_key_res = verify_receipt(rec, public_key=priv_b.public_key())
    assert wrong_key_res.ok is False

    unsigned = {k: v for k, v in rec.items() if k != "signature"}
    missing_sig_res = verify_receipt(unsigned, public_key=priv_a.public_key())
    assert missing_sig_res.ok is False
    assert any("missing a signature" in err for err in missing_sig_res.errors)


def test_verify_receipt_missing_receipt_and_sha_mismatch() -> None:
    empty_resp = CompletionResponse(text="no receipt")
    assert extract_receipt(empty_resp) is None

    res_missing = verify_receipt(empty_resp)
    assert res_missing.ok is False
    with pytest.raises(IdemcoreReceiptError):
        verify_receipt(empty_resp, raise_on_failure=True)

    priv = SIGNING_KEY
    rec = _signed_receipt(priv)
    expected = compute_receipt_sha256(rec)

    assert verify_receipt(rec, expected_sha256=expected, check_signature=False).ok is True
    mismatch = verify_receipt(rec, expected_sha256="0" * 64, check_signature=False)
    assert mismatch.ok is False
    assert any("SHA-256 mismatch" in err for err in mismatch.errors)
