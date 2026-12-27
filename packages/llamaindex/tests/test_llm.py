# SPDX-License-Identifier: Apache-2.0
"""Unit tests for IdemcoreLLM (complete, stream_complete, chat, stream_chat, errors)."""

from __future__ import annotations

import base64
import json
from typing import Any

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from llama_index.core.llms import ChatMessage, MessageRole

from idemcore_llamaindex import (
    DEFAULT_API_BASE_URL,
    LIVE_MODELS,
    IdemcoreAPIError,
    IdemcoreLLM,
    canonical_json_bytes,
    verify_receipt,
)


def _make_signed_receipt(
    priv_key: Ed25519PrivateKey,
    *,
    receipt_id: str = "rcpt_test_001",
    model_id: str = "qwen3-30b-a3b-fp8",
    key_id: str = "key-2026-01",
) -> dict[str, Any]:
    body = {
        "receipt_version": "r1",
        "receipt_id": receipt_id,
        "model_id": model_id,
        "key_id": key_id,
        "privacy": "private",
    }
    sig = priv_key.sign(canonical_json_bytes(body))
    return {
        **body,
        "signature": base64.b64encode(sig).decode("ascii"),
    }


def _mock_client(handler: Any) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_metadata_and_defaults() -> None:
    llm = IdemcoreLLM(
        model="qwen3-vl-30b-a3b-fp8",
        api_key="ic_test_key",
        context_window=65536,
        num_output=4096,
    )
    meta = llm.metadata
    assert llm.class_name() == "idemcore_llm"
    assert meta.model_name == "qwen3-vl-30b-a3b-fp8"
    assert meta.context_window == 65536
    assert meta.num_output == 4096
    assert meta.is_chat_model is True
    assert meta.system_role == MessageRole.SYSTEM
    assert llm.last_receipt is None
    assert llm.base_url == DEFAULT_API_BASE_URL
    assert "qwen3-30b-a3b-fp8" in LIVE_MODELS
    assert "qwen3-coder-30b-a3b-fp8" in LIVE_MODELS
    assert "qwen3-vl-30b-a3b-fp8" in LIVE_MODELS


def test_complete_captures_receipt_and_updates_last_receipt() -> None:
    priv = Ed25519PrivateKey.generate()
    pub = priv.public_key()
    signed_receipt = _make_signed_receipt(priv, receipt_id="rcpt_complete_1")
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("Authorization")
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-101",
                "model": "qwen3-30b-a3b-fp8",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Verified answer."},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 8, "completion_tokens": 3, "total_tokens": 11},
                "idemcore": {
                    "receipt_id": "rcpt_complete_1",
                    "receipt": signed_receipt,
                    "salt": "salt-abc",
                },
            },
        )

    llm = IdemcoreLLM(
        model="qwen3-30b-a3b-fp8",
        api_key="ic_secret_123",
        http_client=_mock_client(handler),
    )
    resp = llm.complete("Hello Idemcore", max_tokens=64, stop=["\n"])

    assert captured["url"] == "https://api.idemcore.net/v1/chat/completions"
    assert captured["auth"] == "Bearer ic_secret_123"
    assert captured["body"] == {
        "model": "qwen3-30b-a3b-fp8",
        "messages": [{"role": "user", "content": "Hello Idemcore"}],
        "temperature": 0,
        "stream": False,
        "max_tokens": 64,
        "stop": ["\n"],
    }

    assert resp.text == "Verified answer."
    assert resp.additional_kwargs["idemcore_receipt"] == signed_receipt
    assert resp.additional_kwargs["idemcore_receipt_id"] == "rcpt_complete_1"
    assert resp.additional_kwargs["idemcore_salt"] == "salt-abc"
    assert resp.additional_kwargs["usage"]["total_tokens"] == 11
    assert llm.last_receipt == signed_receipt

    # Defensive copy check on last_receipt
    copy_rec = llm.last_receipt
    assert copy_rec is not None
    copy_rec["receipt_id"] = "mutated"
    assert llm.last_receipt["receipt_id"] == "rcpt_complete_1"

    # End-to-end offline verification directly on CompletionResponse and LLM
    assert verify_receipt(resp, public_key=pub).ok is True
    assert verify_receipt(llm, public_key=pub).ok is True


def test_complete_uses_env_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("IDEMCORE_API_KEY", "ic_from_env")
    seen_auth: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_auth.append(request.headers.get("Authorization"))
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-env",
                "model": "qwen3-vl-30b-a3b-fp8",
                "choices": [{"message": {"role": "assistant", "content": "ok"}}],
            },
        )

    llm = IdemcoreLLM(model="qwen3-vl-30b-a3b-fp8", http_client=_mock_client(handler))
    resp = llm.complete("ping")
    assert resp.text == "ok"
    assert seen_auth == ["Bearer ic_from_env"]


def test_chat_sends_structured_messages_and_attaches_receipt() -> None:
    priv = Ed25519PrivateKey.generate()
    pub = priv.public_key()
    signed_receipt = _make_signed_receipt(
        priv,
        receipt_id="rcpt_chat_1",
        model_id="qwen3-coder-30b-a3b-fp8",
    )
    sent_messages: list[dict[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        sent_messages.extend(payload["messages"])
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-chat",
                "model": "qwen3-coder-30b-a3b-fp8",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "4"}}],
                "idemcore_receipt": signed_receipt,
            },
        )

    llm = IdemcoreLLM(
        model="qwen3-coder-30b-a3b-fp8",
        api_key="ic_test",
        http_client=_mock_client(handler),
    )
    reply = llm.chat(
        [
            ChatMessage(role=MessageRole.SYSTEM, content="Be brief."),
            ChatMessage(role=MessageRole.USER, content="2 + 2?"),
        ]
    )

    assert sent_messages == [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "2 + 2?"},
    ]
    assert reply.message.role == MessageRole.ASSISTANT
    assert reply.message.content == "4"
    assert reply.additional_kwargs["idemcore_receipt"] == signed_receipt
    assert reply.message.additional_kwargs["idemcore_receipt"] == signed_receipt
    assert llm.last_receipt == signed_receipt
    assert verify_receipt(reply, public_key=pub).ok is True
    assert verify_receipt(reply.message, public_key=pub).ok is True


def test_stream_complete_accumulates_deltas_and_captures_receipt() -> None:
    priv = Ed25519PrivateKey.generate()
    pub = priv.public_key()
    signed_receipt = _make_signed_receipt(priv, receipt_id="rcpt_stream_c")

    sse_body = "".join(
        [
            ": keep-alive\n\n",
            "data: "
            + json.dumps(
                {
                    "id": "chatcmpl-s1",
                    "model": "qwen3-30b-a3b-fp8",
                    "choices": [{"index": 0, "delta": {"content": "Hello "}}],
                }
            )
            + "\n\n",
            "data: "
            + json.dumps(
                {
                    "id": "chatcmpl-s1",
                    "model": "qwen3-30b-a3b-fp8",
                    "choices": [{"index": 0, "delta": {"content": "world!"}}],
                    "idemcore": {"receipt": signed_receipt},
                }
            )
            + "\n\n",
            "data: [DONE]\n\n",
        ]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        assert body["stream"] is True
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=sse_body.encode("utf-8"),
        )

    llm = IdemcoreLLM(api_key="ic_stream", http_client=_mock_client(handler))
    chunks = list(llm.stream_complete("Say hi"))

    assert len(chunks) == 2
    assert [c.delta for c in chunks] == ["Hello ", "world!"]
    assert chunks[-1].text == "Hello world!"
    assert chunks[-1].additional_kwargs["idemcore_receipt"] == signed_receipt
    assert llm.last_receipt == signed_receipt
    assert verify_receipt(chunks[-1], public_key=pub).ok is True


def test_stream_chat_accumulates_deltas_and_captures_receipt() -> None:
    priv = Ed25519PrivateKey.generate()
    pub = priv.public_key()
    signed_receipt = _make_signed_receipt(priv, receipt_id="rcpt_stream_chat")

    sse_body = "".join(
        [
            "data: "
            + json.dumps(
                {
                    "id": "chatcmpl-sc1",
                    "choices": [{"index": 0, "delta": {"content": "Part 1, "}}],
                }
            )
            + "\n\n",
            "data: "
            + json.dumps(
                {
                    "id": "chatcmpl-sc1",
                    "choices": [{"index": 0, "delta": {"content": "Part 2."}}],
                    "receipt": signed_receipt,
                }
            )
            + "\n\n",
            "data: [DONE]\n\n",
        ]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=sse_body.encode("utf-8"),
        )

    llm = IdemcoreLLM(api_key="ic_stream_chat", http_client=_mock_client(handler))
    chunks = list(llm.stream_chat([ChatMessage(role=MessageRole.USER, content="Go")]))

    assert len(chunks) == 2
    assert chunks[0].delta == "Part 1, "
    assert chunks[1].delta == "Part 2."
    assert chunks[1].message.content == "Part 1, Part 2."
    assert chunks[1].additional_kwargs["idemcore_receipt"] == signed_receipt
    assert chunks[1].message.additional_kwargs["idemcore_receipt"] == signed_receipt
    assert llm.last_receipt == signed_receipt
    assert verify_receipt(chunks[-1], public_key=pub).ok is True


def test_missing_api_key_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("IDEMCORE_API_KEY", raising=False)
    llm = IdemcoreLLM(api_key=None)
    with pytest.raises(ValueError, match="API key"):
        llm.complete("hi")


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"temperature": 0.7},
        {"top_p": 0.9},
        {"top_k": 40},
        {"presence_penalty": 0.5},
        {"frequency_penalty": 0.2},
        {"n": 2},
        {"max_tokens": 0},
        {"max_tokens": True},
    ],
)
def test_invalid_generation_kwargs_rejected(bad_kwargs: dict[str, Any]) -> None:
    llm = IdemcoreLLM(api_key="ic_test")
    with pytest.raises(ValueError):
        llm.complete("hi", **bad_kwargs)


def test_empty_chat_messages_rejected() -> None:
    llm = IdemcoreLLM(api_key="ic_test")
    with pytest.raises(ValueError, match="at least one ChatMessage"):
        llm.chat([])


def test_http_error_raises_idemcore_api_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, text="rate limit exceeded")

    llm = IdemcoreLLM(api_key="ic_test", http_client=_mock_client(handler))
    with pytest.raises(IdemcoreAPIError) as exc_info:
        llm.complete("hi")
    assert exc_info.value.status_code == 429
    assert "rate limit exceeded" in (exc_info.value.body or "")


def test_stream_http_error_raises_idemcore_api_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="service unavailable")

    llm = IdemcoreLLM(api_key="ic_test", http_client=_mock_client(handler))
    with pytest.raises(IdemcoreAPIError) as exc_info:
        list(llm.stream_complete("hi"))
    assert exc_info.value.status_code == 503


def test_network_error_raises_idemcore_api_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    llm = IdemcoreLLM(api_key="ic_test", http_client=_mock_client(handler))
    with pytest.raises(IdemcoreAPIError, match="request failed"):
        llm.complete("hi")


def test_malformed_json_and_missing_choices_raise() -> None:
    def bad_json_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="not-json")

    llm1 = IdemcoreLLM(api_key="ic_test", http_client=_mock_client(bad_json_handler))
    with pytest.raises(IdemcoreAPIError, match="invalid JSON"):
        llm1.complete("hi")

    def empty_choices_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"id": "x", "choices": []})

    llm2 = IdemcoreLLM(api_key="ic_test", http_client=_mock_client(empty_choices_handler))
    with pytest.raises(IdemcoreAPIError, match="missing choices"):
        llm2.complete("hi")


def test_malformed_sse_json_raises() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=b"data: {bad-json\n\n",
        )

    llm = IdemcoreLLM(api_key="ic_test", http_client=_mock_client(handler))
    with pytest.raises(IdemcoreAPIError, match="Malformed JSON"):
        list(llm.stream_complete("hi"))
