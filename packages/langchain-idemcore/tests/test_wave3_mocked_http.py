# SPDX-License-Identifier: Apache-2.0
"""Mocked HTTP transport tests for langchain-idemcore (zero live network calls)."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import urllib.error
import urllib.request
from typing import Any

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from idemcore import AuthenticationError
from idemcore.verify import prompt_hash as compute_prompt_hash
from idemcore.verify import signing_payload
from idemcore.verify import text_hash as compute_text_hash
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from langchain_idemcore import (
    DEFAULT_BASE_URL,
    LIVE_MODELS,
    ChatIdemcore,
    verify_langchain_receipt,
)

TEST_BEARER_TOKEN = "idc_live_synthetic_test_token_0000000000000000"


def _b64u(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def make_signed_receipt(
    *,
    model_id: str = "qwen3-30b-a3b-fp8",
    messages: list[dict[str, str]] | None = None,
    output_text: str = "Red, blue, and yellow.",
    receipt_id: str = "rcpt_0123456789abcdef01234567",
) -> tuple[dict[str, Any], dict[str, str], str]:
    """Generate an ephemeral Ed25519 key pair and a genuine signed r2 receipt."""
    priv = Ed25519PrivateKey.generate()
    pub_bytes = priv.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    key_id = "ed25519:" + hashlib.sha256(pub_bytes).hexdigest()[:16]
    pub_jwk = {"kty": "OKP", "crv": "Ed25519", "x": _b64u(pub_bytes), "kid": key_id}

    salt_bytes = bytes([0x22]) * 16
    salt_b64u = _b64u(salt_bytes)
    wire_msgs = messages or [{"role": "user", "content": "Name the three primary colours."}]
    p_hash = compute_prompt_hash(wire_msgs, salt_bytes)
    t_hash = compute_text_hash(output_text, salt_bytes)

    receipt: dict[str, Any] = {
        "receipt_version": "r2",
        "receipt_id": receipt_id,
        "issued_at": "2026-12-18T00:00:00Z",
        "tenant_id": "tnt_test",
        "model_id": model_id,
        "weights_hash": "a" * 64,
        "engine_build": "build_test",
        "engine_version": "1.0.0",
        "privacy": "hash_only",
        "prompt_hash": p_hash,
        "params_hash": "b" * 64,
        "decoding": "greedy",
        "variant": 0,
        "prompt_tokens": 12,
        "output_tokens": 6,
        "output_token_hash": "c" * 64,
        "output_text_hash": t_hash,
        "chain_digest": "d" * 64,
        "chain_check": "0123456789abcdef",
        "log_ref": f"/v1/receipts/{receipt_id}/log",
        "key_id": key_id,
        "signature": "",
    }
    sig = priv.sign(signing_payload(receipt))
    receipt["signature"] = _b64u(sig)
    return receipt, pub_jwk, salt_b64u


class _FakeHTTPResponse:
    def __init__(self, payload: dict[str, Any], status: int = 200) -> None:
        self._raw = json.dumps(payload).encode("utf-8")
        self.status = status
        self.headers: dict[str, str] = {"Content-Type": "application/json"}

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> Any:
        return self

    def __exit__(self, *exc: object) -> None:
        return None


def _api_payload(
    *,
    model_id: str,
    content: str,
    receipt: dict[str, Any] | None,
    salt: str | None = None,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "id": "chatcmpl_lc_001",
        "object": "chat.completion",
        "model": model_id,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 12, "completion_tokens": 6, "total_tokens": 18},
    }
    if receipt is not None:
        body["idemcore_receipt"] = receipt
        body["idemcore_salt"] = salt
    return body


def test_default_base_url_and_live_models() -> None:
    assert DEFAULT_BASE_URL == "https://api.idemcore.net/v1"
    assert LIVE_MODELS == ("qwen3-30b-a3b-fp8", "qwen3-coder-30b-a3b-fp8", "qwen3-vl-30b-a3b-fp8")
    llm = ChatIdemcore(api_key=TEST_BEARER_TOKEN)
    assert llm.base_url == "https://api.idemcore.net/v1"


@pytest.mark.parametrize("model_id", LIVE_MODELS)
def test_mocked_v1_http_all_live_models_and_ed25519_verify(
    monkeypatch: pytest.MonkeyPatch,
    model_id: str,
) -> None:
    captured: dict[str, Any] = {}
    wire = [
        {"role": "system", "content": "Answer concisely."},
        {"role": "user", "content": "Name the three primary colours."},
    ]
    answer = "Red, blue, and yellow."
    receipt, pub_jwk, salt = make_signed_receipt(
        model_id=model_id,
        messages=wire,
        output_text=answer,
    )

    def fake_urlopen(req: urllib.request.Request, timeout: float = 120.0) -> _FakeHTTPResponse:
        captured["url"] = req.full_url
        captured["auth"] = req.get_header("Authorization")
        captured["body"] = json.loads((req.data or b"{}").decode("utf-8"))
        return _FakeHTTPResponse(
            _api_payload(model_id=model_id, content=answer, receipt=receipt, salt=salt)
        )

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    llm = ChatIdemcore(model=model_id, api_key=TEST_BEARER_TOKEN, max_tokens=64)
    msg = llm.invoke(
        [
            SystemMessage(content="Answer concisely."),
            HumanMessage(content="Name the three primary colours."),
        ]
    )

    assert isinstance(msg, AIMessage)
    assert captured["url"] == "https://api.idemcore.net/v1/chat/completions"
    assert captured["auth"] == f"Bearer {TEST_BEARER_TOKEN}"
    assert captured["body"]["model"] == model_id
    assert captured["body"]["max_tokens"] == 64
    assert msg.content == answer
    assert msg.usage_metadata == {"input_tokens": 12, "output_tokens": 6, "total_tokens": 18}
    assert msg.response_metadata["receipt_id"] == receipt["receipt_id"]
    assert msg.response_metadata["idemcore_receipt"] == receipt

    bundle = verify_langchain_receipt(msg, keys=[pub_jwk], messages=wire)
    assert bundle.ok is True
    assert bundle.receipt_id == receipt["receipt_id"]


def test_tampered_receipt_fails_verification_and_verify_receipts_flag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wire = [{"role": "user", "content": "Verify this"}]
    answer = "Verified answer."
    receipt, pub_jwk, salt = make_signed_receipt(messages=wire, output_text=answer)
    tampered = dict(receipt)
    tampered["model_id"] = "tampered-model"

    def fake_urlopen(req: urllib.request.Request, timeout: float = 120.0) -> _FakeHTTPResponse:
        return _FakeHTTPResponse(
            _api_payload(
                model_id="qwen3-30b-a3b-fp8",
                content=answer,
                receipt=tampered,
                salt=salt,
            )
        )

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    llm = ChatIdemcore(model="qwen3-30b-a3b-fp8", api_key=TEST_BEARER_TOKEN)
    msg = llm.invoke([HumanMessage(content="Verify this")])
    assert verify_langchain_receipt(msg, keys=[pub_jwk], messages=wire).ok is False

    strict_llm = ChatIdemcore(
        model="qwen3-30b-a3b-fp8",
        api_key=TEST_BEARER_TOKEN,
        verify_receipts=True,
        trusted_keys=[pub_jwk],
    )
    with pytest.raises(ValueError, match="verification failed"):
        strict_llm.invoke([HumanMessage(content="Verify this")])


def test_http_401_raises_authentication_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_urlopen(req: urllib.request.Request, timeout: float = 120.0) -> Any:
        err_body = json.dumps({"error": {"message": "Invalid key", "type": "authentication_error"}})
        raise urllib.error.HTTPError(
            req.full_url,
            401,
            "Unauthorized",
            hdrs={},  # type: ignore[arg-type]
            fp=io.BytesIO(err_body.encode("utf-8")),
        )

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    llm = ChatIdemcore(model="qwen3-30b-a3b-fp8", api_key=TEST_BEARER_TOKEN)
    with pytest.raises(AuthenticationError):
        llm.invoke([HumanMessage(content="hi")])
