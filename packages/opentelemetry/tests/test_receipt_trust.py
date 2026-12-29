"""Receipt verification follows the Idemcore SDK trust rules.

Generated from shared/receipt-verifier/test_receipt_trust.py.tmpl.
"""

from __future__ import annotations

import base64
import copy
import hashlib
import json
from typing import Any

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from idemcore_opentelemetry.receipts import verify_receipt

# Public production receipt from idemcore/idemcore-verifier (tests/fixtures/vlm_image_receipt_0.json).
PRODUCTION: dict[str, Any] = json.loads(
    r"""
{
  "receipt_version": "r6-draft",
  "receipt_id": "rcpt_74f5f98a78541307b7a219d8",
  "issued_at": "2026-12-27T05:10:26.013Z",
  "tenant_id": "80f93930-4fd9-4537-872b-ced55eee46f3",
  "model_id": "qwen3-vl-30b-a3b-fp8",
  "weights_hash": "3a98c9a8e2659278516e5c73cb7ff4178a2c9f4fe28eea75a1136ccf5ab1509e",
  "engine_version": "idemcore-n3-vlm-phase1b",
  "engine_build": "0000000000000000000000000000000000000000000000000000000000000000",
  "privacy": "hash_only",
  "prompt_hash": "8b267a41f80fcba91f6d978bf37a19d30a53f2b4345ca4c6b8c08abe51f2a0d8",
  "params_hash": "9cffcb3859cf989ee88ee60a86812ae49243490c4e588e4d552444b2df61386a",
  "variant": 0,
  "decoding": "greedy",
  "prompt_tokens": 199,
  "output_tokens": 2,
  "output_token_hash": "918eb17f327da69b7edb94ea6eeeeb4fc930d2ee2573408a0b23f98f7d9a57da",
  "log_format": "idemcore-log/v2",
  "log_chain": "cc450711d8d4c2297b91a68e7e7afb6c5dd0904da3c74da9055688e7c1179938",
  "log_ref": "idemcore://logs/rcpt_74f5f98a78541307b7a219d8",
  "output_text_hash": "0c2a720eb7ce84d9fd4166ded92e297f183d90d1917d7d671ff8a26df25613c8",
  "finish_reason": "stop",
  "input_commitment_sha256": "ea6d0b6b8aa1b8cda3fbb6d948d45af9738824057fdcfece222218e1aad994ef",
  "output_commitment_sha256": "8a798890fe93817163b10b5f7bd2ca4d25d84c52739a645a889c173eee7d9d3d",
  "output_tokens_sha256": "04f6c96a856b38933f78d89123e7a124aab8413a3c58cb638760f7fddf090d5e",
  "attachments": [
    {
      "id": "att_a4134cc3e0d7ab7a84312ee4",
      "name": "image-1.png",
      "sha256": "3c7ebc83e92cc9e4f970dcae622fbe71f0a580af8d2acdfca2053bf80ca3f471",
      "bytes": 4137,
      "mime": "image/png",
      "width": 640,
      "height": 200,
      "uploaded_at": "2026-12-27T05:10:25.806Z"
    }
  ],
  "key_id": "ed25519:2fab59995ac55e4f",
  "signature": "4kaFb4hBk0xylJKW_7C3_ISHkwZC8Iop1pLVrJwFq1AQdMT1Gqz9x5X-P7MT4wJIEo7LGowug2xAeRRQkeZoBA"
}
"""
)
# Public production image receipt from idemcore/idemcore-python (tests/fixtures/vlm_image_receipt.json).
PRODUCTION_IMAGE: dict[str, Any] = json.loads(
    r"""
{
  "receipt_version": "r6-draft",
  "receipt_id": "rcpt_b5e742f0542a25580e71f3f9",
  "issued_at": "2026-12-26T00:39:17.849Z",
  "tenant_id": "80f93930-4fd9-4537-872b-ced55eee46f3",
  "model_id": "qwen3-vl-30b-a3b-fp8",
  "weights_hash": "3a98c9a8e2659278516e5c73cb7ff4178a2c9f4fe28eea75a1136ccf5ab1509e",
  "engine_version": "idemcore-n3-vlm-phase1b",
  "engine_build": "0000000000000000000000000000000000000000000000000000000000000000",
  "privacy": "hash_only",
  "prompt_hash": "d24f6530f0d8bfc921e9d4cfeeab2230edd01b8cd2ac3ec30df71e7fda901d15",
  "params_hash": "853b6c064d0152ed26915a48b86c60e6c3712dbc9f3f3c7719cf86ad230165f3",
  "variant": 0,
  "decoding": "greedy",
  "prompt_tokens": 91,
  "output_tokens": 9,
  "output_token_hash": "74ecdbd1cb0bc1781c7d81a5f19ad471c197dc8782e62c2a95d438af07686003",
  "log_format": "idemcore-log/v2",
  "log_chain": "d9621e1b62897fdaeeab3b8cc5d47c7bd4a0aa41d45500e98ea9c3cab2fbd3f9",
  "log_ref": "idemcore://logs/rcpt_b5e742f0542a25580e71f3f9",
  "output_text_hash": "5f096ec3c80899d7ebb52a1c8a5f446738669494d5fdfad1efea82eda6bea6c3",
  "finish_reason": "stop",
  "input_commitment_sha256": "60a733be62791c187330e3e1ec05266ebe726cead373143f6fae5f6e221837a7",
  "output_commitment_sha256": "f052866899b5c305d18555beb9fd7d4e436d7cb108bc2aa19d9d41e2c2f56e78",
  "output_tokens_sha256": "6e54b7c50254a4ab1e3b5b63f3910badb998d0219c877c068fe6ef965c14a0f4",
  "attachments": [
    {
      "id": "att_10ac76578a38568809e3828a",
      "name": "image-1.png",
      "sha256": "cebec26dcece5a62e6562a57691781a3f0c839cae25812c89c30125440a72a40",
      "bytes": 1584,
      "mime": "image/png",
      "width": 320,
      "height": 120,
      "uploaded_at": "2026-12-26T00:39:16.573Z"
    }
  ],
  "key_id": "ed25519:2fab59995ac55e4f",
  "signature": "MXr-Qzg7UJAOWzxC2nxD1qt3o3RDVzxDMHpmoWDCXKspHASU-ot5pCfWe89qWm-EsZZxL9G9t9MR9cks3ZXgCQ"
}
"""
)
DOMAIN = b"idemcore-receipt/r1\n"


def _b64u(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _raw(key: Ed25519PrivateKey) -> bytes:
    return key.public_key().public_bytes_raw()


def _kid(key: Ed25519PrivateKey) -> str:
    return "ed25519:" + hashlib.sha256(_raw(key)).hexdigest()[:16]


def _sign(body: dict[str, Any], key: Ed25519PrivateKey, domain: bytes = DOMAIN) -> dict[str, Any]:
    body = {k: v for k, v in body.items() if k != "signature"}
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return {**body, "signature": _b64u(key.sign(domain + canonical.encode("utf-8")))}


def _ok(receipt: dict[str, Any], key: Ed25519PrivateKey | None = None) -> bool:
    if key is None:
        return bool(verify_receipt(receipt).valid)
    return bool(verify_receipt(receipt, public_key=_raw(key)).valid)


@pytest.fixture
def key() -> Ed25519PrivateKey:
    return Ed25519PrivateKey.generate()


def _body(key: Ed25519PrivateKey) -> dict[str, Any]:
    return {**copy.deepcopy(PRODUCTION), "key_id": _kid(key)}


def test_production_receipt_verifies_with_default_keys() -> None:
    assert _ok(copy.deepcopy(PRODUCTION)) is True


def test_production_image_receipt_verifies_with_default_keys() -> None:
    assert PRODUCTION_IMAGE["attachments"][0]["name"]
    assert _ok(copy.deepcopy(PRODUCTION_IMAGE)) is True


def test_self_signed_receipt_with_embedded_key_is_rejected(key: Ed25519PrivateKey) -> None:
    embedded = _b64u(_raw(key))
    assert _ok(_sign({**_body(key), "public_key": embedded}, key)) is False
    assert _ok(_sign({"model": "m", "key_id": "k", "public_key": embedded}, key, b"")) is False
    assert _ok(_sign(_body(key), key)) is False
    assert _ok(_sign(copy.deepcopy(PRODUCTION), key)) is False


def test_configured_key_replaces_default_keys(key: Ed25519PrivateKey) -> None:
    assert _ok(_sign(_body(key), key), key) is True
    assert _ok(copy.deepcopy(PRODUCTION), key) is False
    assert _ok(_sign(_body(key), key), Ed25519PrivateKey.generate()) is False


def test_missing_domain_prefix_is_rejected(key: Ed25519PrivateKey) -> None:
    assert _ok(_sign(_body(key), key, b""), key) is False


def test_tampered_body_is_rejected(key: Ed25519PrivateKey) -> None:
    assert _ok({**copy.deepcopy(PRODUCTION), "output_tokens": 3}) is False
    signed = _sign(_body(key), key)
    assert _ok({**signed, "model_id": "other"}, key) is False


@pytest.mark.parametrize("version", ["r0", "r3", "r99", ""])
def test_unknown_version_is_rejected(key: Ed25519PrivateKey, version: str) -> None:
    assert _ok(_sign({**_body(key), "receipt_version": version}, key), key) is False


def test_schema_and_encoding_are_enforced(key: Ed25519PrivateKey) -> None:
    assert _ok(_sign({**_body(key), "extra": "x"}, key), key) is False
    assert _ok(_sign({**_body(key), "privacy": "private"}, key), key) is False
    signed = _sign(_body(key), key)
    raw = base64.urlsafe_b64decode(signed["signature"] + "==")
    assert _ok({**signed, "signature": raw.hex()}, key) is False
    assert _ok({**signed, "signature": signed["signature"] + "=="}, key) is False


@pytest.mark.parametrize("version", ["r1", "r2"])
def test_earlier_formats_verify(key: Ed25519PrivateKey, version: str) -> None:
    body = {
        k: v
        for k, v in _body(key).items()
        if k not in ("log_format", "log_chain", "attachments")
    }
    body.update(receipt_version=version, chain_digest="a" * 64, chain_check="b" * 16)
    if version == "r1":
        body["seed"] = body.pop("variant")
    assert _ok(_sign(body, key), key) is True
