# SPDX-License-Identifier: Apache-2.0
"""Mocked unit tests for idemcore-haystack (zero live network calls)."""

from __future__ import annotations

import base64
import hashlib
import json
from typing import Any

import httpx
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from haystack.dataclasses import ChatMessage
from haystack.utils import Secret
from idemcore.verify import prompt_hash as compute_prompt_hash
from idemcore.verify import signing_payload
from idemcore.verify import text_hash as compute_text_hash

from idemcore_haystack import (
    DEFAULT_API_BASE_URL,
    LIVE_MODELS,
    IdemcoreAPIError,
    IdemcoreChatGenerator,
    IdemcoreReceiptError,
    extract_receipt_payload,
    verify_haystack_receipt,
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

    salt_bytes = b"" * 16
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


def make_api_response(
    *,
    model_id: str,
    content: str,
    receipt: dict[str, Any] | None,
    salt: str | None = None,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "id": "chatcmpl_test_001",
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
        body["idemcore"] = {
            "receipt_id": receipt["receipt_id"],
            "receipt": receipt,
            "salt": salt,
            "privacy": receipt["privacy"],
        }
    return body


def test_default_base_url_and_live_models() -> None:
    assert DEFAULT_API_BASE_URL == "https://api.idemcore.net/v1"
    assert LIVE_MODELS == ("qwen3-30b-a3b-fp8", "qwen3-coder-30b-a3b-fp8", "qwen3-vl-30b-a3b-fp8")
    gen = IdemcoreChatGenerator(api_key=Secret.from_token(TEST_BEARER_TOKEN))
    assert gen.api_base_url == "https://api.idemcore.net/v1"
    assert gen.model == "qwen3-30b-a3b-fp8"


@pytest.mark.parametrize("model_id", LIVE_MODELS)
def test_chat_generation_all_live_models_and_receipt_capture(model_id: str) -> None:
    captured: dict[str, Any] = {}
    prompt = [
        ChatMessage.from_system("Answer concisely."),
        ChatMessage.from_user("Name the three primary colours."),
    ]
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

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("authorization")
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json=make_api_response(model_id=model_id, content=answer, receipt=receipt, salt=salt),
            headers={"x-idemcore-receipt-id": receipt["receipt_id"]},
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    gen = IdemcoreChatGenerator(
        model=model_id,
        api_key=Secret.from_token(TEST_BEARER_TOKEN),
        generation_kwargs={"max_tokens": 64, "temperature": 0},
        http_client=client,
    )

    out = gen.run(messages=prompt)
    assert captured["url"] == "https://api.idemcore.net/v1/chat/completions"
    assert captured["auth"] == f"Bearer {TEST_BEARER_TOKEN}"
    assert captured["body"]["model"] == model_id
    assert captured["body"]["max_tokens"] == 64
    assert captured["body"]["messages"] == wire

    replies = out["replies"]
    assert len(replies) == 1
    reply = replies[0]
    assert reply.text == answer
    assert reply.meta["model"] == model_id
    assert reply.meta["receipt_id"] == receipt["receipt_id"]
    assert reply.meta["idemcore_receipt"] == receipt
    assert reply.meta["usage"]["total_tokens"] == 18

    check = verify_haystack_receipt(reply, keys=[pub_jwk], messages=wire)
    assert check.ok is True
    assert check.receipt_id == receipt["receipt_id"]


def test_receipt_verification_fails_on_tampered_receipt() -> None:
    wire = [{"role": "user", "content": "Hello"}]
    answer = "Hello back."
    receipt, pub_jwk, salt = make_signed_receipt(messages=wire, output_text=answer)
    tampered = dict(receipt)
    tampered["model_id"] = "tampered-model"

    reply = ChatMessage.from_assistant(
        answer,
        meta={
            "receipt_id": tampered["receipt_id"],
            "idemcore_receipt": tampered,
            "salt": salt,
        },
    )
    check = verify_haystack_receipt(reply, keys=[pub_jwk], messages=wire)
    assert check.ok is False

    with pytest.raises(IdemcoreReceiptError, match="verification failed"):
        verify_haystack_receipt(reply, keys=[pub_jwk], messages=wire, raise_on_failure=True)


def test_receipt_verification_fails_on_missing_receipt() -> None:
    reply = ChatMessage.from_assistant("No receipt here.", meta={"model": "qwen3-30b-a3b-fp8"})
    assert extract_receipt_payload(reply) is None
    with pytest.raises(IdemcoreReceiptError, match="No Idemcore receipt"):
        verify_haystack_receipt(reply)


def test_verify_receipts_flag_passes_and_rejects_tampered() -> None:
    wire = [{"role": "user", "content": "Verify me"}]
    answer = "Verified."
    receipt, pub_jwk, salt = make_signed_receipt(messages=wire, output_text=answer)

    def ok_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=make_api_response(
                model_id="qwen3-30b-a3b-fp8",
                content=answer,
                receipt=receipt,
                salt=salt,
            ),
        )

    ok_gen = IdemcoreChatGenerator(
        api_key=Secret.from_token(TEST_BEARER_TOKEN),
        verify_receipts=True,
        trusted_keys=[pub_jwk],
        http_client=httpx.Client(transport=httpx.MockTransport(ok_handler)),
    )
    res = ok_gen.run(messages=[ChatMessage.from_user("Verify me")])
    assert res["replies"][0].meta["idemcore_verified"] is True

    tampered = dict(receipt)
    tampered["output_tokens"] = 999

    def bad_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=make_api_response(
                model_id="qwen3-30b-a3b-fp8",
                content=answer,
                receipt=tampered,
                salt=salt,
            ),
        )

    bad_gen = IdemcoreChatGenerator(
        api_key=Secret.from_token(TEST_BEARER_TOKEN),
        verify_receipts=True,
        trusted_keys=[pub_jwk],
        http_client=httpx.Client(transport=httpx.MockTransport(bad_handler)),
    )
    with pytest.raises(IdemcoreReceiptError):
        bad_gen.run(messages=[ChatMessage.from_user("Verify me")])


def test_missing_api_key_raises_value_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("IDEMCORE_API_KEY", raising=False)
    gen = IdemcoreChatGenerator()
    with pytest.raises(ValueError, match="IDEMCORE_API_KEY"):
        gen.run(messages=[ChatMessage.from_user("Hello")])


def test_http_error_raises_idemcore_api_error() -> None:
    def err_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": {"message": "Invalid API key"}})

    gen = IdemcoreChatGenerator(
        api_key=Secret.from_token(TEST_BEARER_TOKEN),
        http_client=httpx.Client(transport=httpx.MockTransport(err_handler)),
    )
    with pytest.raises(IdemcoreAPIError) as exc_info:
        gen.run(messages=[ChatMessage.from_user("Hello")])
    assert exc_info.value.status_code == 401


def test_sampling_validation_rejects_nonzero_temperature_and_top_p() -> None:
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, json={})))
    gen = IdemcoreChatGenerator(api_key=Secret.from_token(TEST_BEARER_TOKEN), http_client=client)
    with pytest.raises(ValueError, match="temperature"):
        gen.run(messages=[ChatMessage.from_user("hi")], generation_kwargs={"temperature": 0.7})
    with pytest.raises(ValueError, match="top_p"):
        gen.run(messages=[ChatMessage.from_user("hi")], generation_kwargs={"top_p": 0.9})


def test_haystack_serialization_round_trip(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("IDEMCORE_API_KEY", TEST_BEARER_TOKEN)
    gen = IdemcoreChatGenerator(
        model="qwen3-vl-30b-a3b-fp8",
        api_base_url="https://api.idemcore.net/v1",
        generation_kwargs={"max_tokens": 100},
        privacy="hash_only",
        verify_receipts=True,
    )
    data = gen.to_dict()
    restored = IdemcoreChatGenerator.from_dict(data)
    assert restored.model == "qwen3-vl-30b-a3b-fp8"
    assert restored.api_base_url == "https://api.idemcore.net/v1"
    assert restored.generation_kwargs == {"max_tokens": 100}
    assert restored.privacy == "hash_only"
    assert restored.verify_receipts is True
    assert restored.api_key.resolve_value() == TEST_BEARER_TOKEN
