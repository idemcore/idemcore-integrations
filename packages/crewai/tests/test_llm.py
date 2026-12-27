# SPDX-License-Identifier: Apache-2.0
"""Unit tests for IdemcoreLLM (CrewAI BaseLLM wrapper)."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
import pytest
from crewai import Agent, BaseLLM
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from pydantic import BaseModel

from idemcore_crewai import (
    DEFAULT_API_BASE_URL,
    DEFAULT_MODEL,
    LIVE_MODELS,
    IdemcoreAPIError,
    IdemcoreLLM,
    canonical_json_bytes,
    verify_receipt,
)


def _signed_receipt(receipt_id: str = "rcpt_turn_1") -> tuple[dict[str, Any], Ed25519PrivateKey]:
    priv = Ed25519PrivateKey.generate()
    unsigned = {
        "receipt_id": receipt_id,
        "receipt_version": "r1",
        "model": DEFAULT_MODEL,
        "key_id": "kid_1",
    }
    sig = priv.sign(canonical_json_bytes(unsigned))
    receipt = dict(unsigned)
    receipt["signature"] = sig.hex()
    return receipt, priv


def _completion_response(
    content: str = "Verified answer.",
    *,
    receipt: dict[str, Any] | None = None,
    tool_calls: list[dict[str, Any]] | None = None,
    model: str = DEFAULT_MODEL,
    response_id: str = "chatcmpl_test_1",
) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    payload: dict[str, Any] = {
        "id": response_id,
        "object": "chat.completion",
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": "tool_calls" if tool_calls else "stop",
            }
        ],
        "usage": {"prompt_tokens": 12, "completion_tokens": 6, "total_tokens": 18},
    }
    if receipt is not None:
        payload["idemcore"] = {"receipt": receipt, "receipt_id": receipt["receipt_id"]}
    return payload


def test_defaults_models_and_temperature_enforcement() -> None:
    llm = IdemcoreLLM(api_key="test-key")
    assert isinstance(llm, BaseLLM)
    assert llm.model == DEFAULT_MODEL
    assert llm.base_url == DEFAULT_API_BASE_URL
    assert llm.temperature == 0.0
    assert llm.supports_function_calling() is True
    assert llm.supports_stop_words() is True
    assert llm.get_context_window_size() == int(131072 * 0.85)
    assert set(LIVE_MODELS) == {"qwen3-30b-a3b-fp8", "qwen3-coder-30b-a3b-fp8", "qwen3-vl-30b-a3b-fp8"}

    with pytest.raises(ValueError, match="temperature=0.0"):
        IdemcoreLLM(api_key="test-key", temperature=0.7)


def test_sync_call_captures_and_verifies_receipt() -> None:
    receipt, priv = _signed_receipt("rcpt_sync_1")
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("authorization")
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200, json=_completion_response("Hello from Idemcore", receipt=receipt)
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    llm = IdemcoreLLM(
        model="qwen3-coder-30b-a3b-fp8",
        api_key="test-key",
        http_client=client,
    )

    out = llm.call("Say hello")
    assert out == "Hello from Idemcore"
    assert captured["url"] == "https://api.idemcore.net/v1/chat/completions"
    assert captured["auth"] == "Bearer test-key"
    assert captured["body"]["model"] == "qwen3-coder-30b-a3b-fp8"
    assert captured["body"]["temperature"] == 0.0
    assert captured["body"]["messages"] == [{"role": "user", "content": "Say hello"}]

    assert llm.last_receipt == receipt
    assert len(llm.receipts) == 1
    assert llm.last_receipt_entry is not None
    assert llm.last_receipt_entry.receipt_id == "rcpt_sync_1"

    check = verify_receipt(
        llm,
        public_key=priv.public_key(),
        expected_sha256=llm.last_receipt_entry.receipt_sha256,
    )
    assert check.ok is True

    usage = llm.get_token_usage_summary()
    assert usage.total_tokens == 18

    llm.clear_receipts()
    assert llm.receipts == []
    assert llm.last_receipt is None


def test_sync_streaming_accumulates_text_and_receipt() -> None:
    receipt, priv = _signed_receipt("rcpt_stream_sync")
    c1 = {
        "id": "cmpl_s1",
        "model": "qwen3-vl-30b-a3b-fp8",
        "choices": [
            {
                "index": 0,
                "delta": {"role": "assistant", "content": "Part A "},
                "finish_reason": None,
            }
        ],
    }
    c2 = {
        "id": "cmpl_s1",
        "model": "qwen3-vl-30b-a3b-fp8",
        "choices": [{"index": 0, "delta": {"content": "Part B"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 4, "total_tokens": 9},
        "idemcore": {"receipt": receipt, "receipt_id": "rcpt_stream_sync"},
    }
    sse_body = f"data: {json.dumps(c1)}\n\ndata: {json.dumps(c2)}\n\ndata: [DONE]\n\n".encode()

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        assert body["stream"] is True
        assert body["temperature"] == 0.0
        return httpx.Response(200, content=sse_body, headers={"content-type": "text/event-stream"})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    llm = IdemcoreLLM(model="qwen3-vl-30b-a3b-fp8", api_key="test-key", stream=True, http_client=client)

    out = llm.call([{"role": "user", "content": "Stream it"}])
    assert out == "Part A Part B"
    assert llm.last_receipt == receipt
    assert verify_receipt(llm, public_key=priv.public_key()).ok is True


def test_async_call_and_async_streaming() -> None:
    receipt, priv = _signed_receipt("rcpt_async_1")

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if body.get("stream"):
            c1 = {
                "id": "cmpl_as1",
                "model": "qwen3-30b-a3b-fp8",
                "choices": [{"index": 0, "delta": {"content": "Async "}, "finish_reason": None}],
            }
            c2 = {
                "id": "cmpl_as1",
                "model": "qwen3-30b-a3b-fp8",
                "choices": [{"index": 0, "delta": {"content": "Stream"}, "finish_reason": "stop"}],
                "idemcore": {"receipt": receipt},
            }
            sse = f"data: {json.dumps(c1)}\n\ndata: {json.dumps(c2)}\n\ndata: [DONE]\n\n"
            return httpx.Response(200, content=sse.encode())
        return httpx.Response(200, json=_completion_response("Async OK", receipt=receipt))

    async def _run() -> None:
        async_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        try:
            llm_plain = IdemcoreLLM(api_key="test-key", async_http_client=async_client)
            res_plain = await llm_plain.acall("Hi async")
            assert res_plain == "Async OK"
            assert verify_receipt(llm_plain, public_key=priv.public_key()).ok is True

            llm_stream = IdemcoreLLM(
                api_key="test-key", stream=True, async_http_client=async_client
            )
            res_stream = await llm_stream.acall("Stream async")
            assert res_stream == "Async Stream"
            assert verify_receipt(llm_stream, public_key=priv.public_key()).ok is True
        finally:
            await async_client.aclose()

    asyncio.run(_run())


def test_tool_calling_with_and_without_available_functions() -> None:
    receipt, _ = _signed_receipt("rcpt_tool_1")
    tool_calls = [
        {
            "id": "call_1",
            "type": "function",
            "function": {"name": "add_numbers", "arguments": '{"a": 3, "b": 4}'},
        }
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json=_completion_response("", receipt=receipt, tool_calls=tool_calls)
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    llm = IdemcoreLLM(api_key="test-key", http_client=client)

    # Without available_functions: returns raw tool_calls list
    raw = llm.call("Add 3 and 4")
    assert isinstance(raw, list)
    assert raw[0]["function"]["name"] == "add_numbers"

    # With available_functions: executes tool and returns result
    executed = llm.call(
        "Add 3 and 4",
        available_functions={"add_numbers": lambda a, b: str(a + b)},
    )
    assert executed == "7"
    assert len(llm.receipts) == 2


def test_stop_words_and_structured_response_model() -> None:
    class Summary(BaseModel):
        topic: str
        score: int

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if "response_format" in body:
            return httpx.Response(200, json=_completion_response('{"topic": "audit", "score": 9}'))
        return httpx.Response(200, json=_completion_response("Alpha STOP ignored tail"))

    client = httpx.Client(transport=httpx.MockTransport(handler))
    llm = IdemcoreLLM(api_key="test-key", stop=["STOP"], http_client=client)
    assert llm.call("Test stop") == "Alpha"

    llm_struct = IdemcoreLLM(api_key="test-key", http_client=client)
    parsed = llm_struct.call("Return JSON", response_model=Summary)
    assert isinstance(parsed, Summary)
    assert parsed.topic == "audit"
    assert parsed.score == 9


def test_error_handling_missing_key_http_status_and_transport() -> None:
    llm_no_key = IdemcoreLLM(api_key=None)
    with pytest.raises(IdemcoreAPIError, match="Missing Idemcore API key"):
        llm_no_key.call("hello")

    def error_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"error": {"message": "Rate limit exceeded"}})

    client_429 = httpx.Client(transport=httpx.MockTransport(error_handler))
    llm_429 = IdemcoreLLM(api_key="test-key", http_client=client_429)
    with pytest.raises(IdemcoreAPIError, match="Rate limit exceeded") as exc_info:
        llm_429.call("hello")
    assert exc_info.value.status_code == 429

    def transport_err(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused")

    client_net = httpx.Client(transport=httpx.MockTransport(transport_err))
    llm_net = IdemcoreLLM(api_key="test-key", http_client=client_net)
    with pytest.raises(IdemcoreAPIError, match="HTTP transport error"):
        llm_net.call("hello")


def test_crewai_agent_accepts_idemcore_llm() -> None:
    llm = IdemcoreLLM(api_key="test-key")
    agent = Agent(
        role="Auditor",
        goal="Produce verifiable summaries.",
        backstory="Checks public records.",
        llm=llm,
    )
    assert agent.llm is llm


def test_streaming_tool_call_accumulation() -> None:
    receipt, _ = _signed_receipt("rcpt_stream_tool")
    chunk1 = {
        "id": "cmpl_st1",
        "model": "qwen3-30b-a3b-fp8",
        "choices": [
            {
                "index": 0,
                "delta": {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "call_s1",
                            "type": "function",
                            "function": {"name": "mul", "arguments": '{"x": 6'},
                        }
                    ]
                },
                "finish_reason": None,
            }
        ],
    }
    chunk2 = {
        "id": "cmpl_st1",
        "model": "qwen3-30b-a3b-fp8",
        "choices": [
            {
                "index": 0,
                "delta": {"tool_calls": [{"index": 0, "function": {"arguments": ', "y": 7}'}}]},
                "finish_reason": "tool_calls",
            }
        ],
        "idemcore": {"receipt": receipt},
    }
    sse_body = (
        f"data: {json.dumps(chunk1)}\n\ndata: {json.dumps(chunk2)}\n\ndata: [DONE]\n\n"
    ).encode()

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=sse_body)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    llm = IdemcoreLLM(api_key="test-key", stream=True, http_client=client)
    out = llm.call("Multiply 6 and 7", available_functions={"mul": lambda x, y: str(x * y)})
    assert out == "42"
    assert llm.last_receipt == receipt


def test_env_var_api_key_and_shared_ledger(monkeypatch: pytest.MonkeyPatch) -> None:
    from idemcore_crewai import ReceiptLedger

    monkeypatch.setenv("IDEMCORE_API_KEY", "ic_from_env")
    receipt1, _ = _signed_receipt("rcpt_shared_1")
    receipt2, _ = _signed_receipt("rcpt_shared_2")
    responses = iter([receipt1, receipt2])

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("authorization") == "Bearer ic_from_env"
        return httpx.Response(200, json=_completion_response("ok", receipt=next(responses)))

    client = httpx.Client(transport=httpx.MockTransport(handler))
    ledger = ReceiptLedger()
    llm_a = IdemcoreLLM(model="qwen3-30b-a3b-fp8", receipt_ledger=ledger, http_client=client)
    llm_b = IdemcoreLLM(model="qwen3-vl-30b-a3b-fp8", receipt_ledger=ledger, http_client=client)

    assert llm_a.call("one") == "ok"
    assert llm_b.call("two") == "ok"
    assert len(ledger) == 2
    assert [r["receipt_id"] for r in ledger.receipts] == ["rcpt_shared_1", "rcpt_shared_2"]
