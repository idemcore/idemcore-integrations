"""Test signing key and receipt builder for the integration tests."""

from __future__ import annotations

import base64
import hashlib
import json
from typing import Any

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

SIGNING_KEY = Ed25519PrivateKey.from_private_bytes(bytes(range(32)))
TEST_KEY_ID = "ed25519:56475aa75463474c"
TEST_JWK = {"kty": "OKP", "crv": "Ed25519", "x": "A6EHv_POEL4dcN0Y50vAmWfk1jCbpQ1fHdyGZBJVMbg", "kid": TEST_KEY_ID}


def b64u(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def key_id_of(key: Ed25519PrivateKey) -> str:
    return "ed25519:" + hashlib.sha256(key.public_key().public_bytes_raw()).hexdigest()[:16]


def receipt_body(key: Ed25519PrivateKey = SIGNING_KEY, **fields: Any) -> dict[str, Any]:
    """Unsigned r1 receipt. The two extra r1 string fields are chain_check and model."""
    model = fields.get("model", "qwen3-30b-a3b-fp8")
    body: dict[str, Any] = {
        "receipt_version": "r1",
        "receipt_id": "rcpt_test",
        "issued_at": "2026-12-01T00:00:00Z",
        "tenant_id": "tenant-test",
        "model_id": model,
        "weights_hash": "1" * 64,
        "engine_build": "build-test",
        "privacy": "hash_only",
        "prompt_hash": "2" * 64,
        "params_hash": "3" * 64,
        "decoding": "greedy",
        "prompt_tokens": 8,
        "output_tokens": 4,
        "output_token_hash": "4" * 64,
        "chain_digest": "5" * 64,
        "log_ref": "idemcore://logs/rcpt_test",
        "key_id": key_id_of(key),
        "seed": 0,
        "chain_check": "6" * 16,
        "model": model,
    }
    body.update(fields)
    return body


def sign_body(key: Ed25519PrivateKey, body: dict[str, Any]) -> bytes:
    unsigned = {k: v for k, v in body.items() if k != "signature"}
    canonical = json.dumps(unsigned, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return key.sign(b"idemcore-receipt/r1\n" + canonical.encode("utf-8"))
