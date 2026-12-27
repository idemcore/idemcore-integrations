# SPDX-License-Identifier: Apache-2.0
"""Unit tests for IdemcoreModelProvider and IdemcoreModel with mocked HTTP."""

from __future__ import annotations

import asyncio
import base64
import json
from typing import Any

import httpx
import pytest
from agents import Agent, ModelSettings, RunConfig, Runner, function_tool
from agents.models.interface import ModelTracing
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from idemcore_openai_agents import (
    DEFAULT_API_BASE_URL,
    DEFAULT_MODEL,
    LIVE_MODELS,
    IdemcoreAPIError,
    IdemcoreModel,
    IdemcoreModelProvider,
    canonical_json_bytes,
    verify_receipt,
)


def _signed_receipt(
    priv: Ed25519PrivateKey,
    receipt_id: str,
    model: str = DEFAULT_MODEL,
) -> dict[str, Any]:
    unsigned: dict[str, Any] = {
        "receipt_id": receipt_id,
        "receipt_version": "r1",
        "model": model,
        "key_id": "idemcore-k1",
    }
    sig = priv.sign(canonical_json_bytes(unsigned))
    return {**unsigned, "signature": base64.b64encode(sig).decode("ascii")}


def _encode_sse(events: list[dict[str, Any]]) -> bytes:
    return ("".join(f"data: {json.dumps(ev)}\n\n" for ev in events) + "data: [DONE]\n\n").encode(
        "utf-8"
    )


def test_provider_get_model_defaults_and_live_models() -> None:
    provider = IdemcoreModelProvider(api_key="ic_test_key")
    assert provider.base_url == DEFAULT_API_BASE_URL
    assert provider.default_model == DEFAULT_MODEL

    default_model = provider.get_model(None)
    assert isinstance(default_model, IdemcoreModel)
    assert default_model.model == DEFAULT_MODEL
    assert default_model.receipt_ledger is provider.receipt_ledger

    for model_id in LIVE_MODELS:
        m = provider.get_model(model_id)
        assert m.model == model_id
        assert m.receipt_ledger is provider.receipt_ledger


def test_get_response_captures_receipt_and_verifies_offline() -> None:
    priv = Ed25519PrivateKey.generate()
    receipt = _signed_receipt(priv, "rcpt_turn_1")
    captured_requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url == httpx.URL("https://api.idemcore.net/v1/chat/completions")
        assert request.headers["authorization"] == "Bearer ic_test_key"
        body = json.loads(request.content.decode("utf-8"))
        captured_requests.append(body)
        return httpx.Response(
            200,
            headers={"x-request-id": "req_001"},
            json={
                "id": "chatcmpl_001",
                "model": DEFAULT_MODEL,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Hello from Idemcore."},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                "idemcore": {"receipt": receipt, "salt": "salt_abc", "privacy": "private"},
            },
        )

    provider = IdemcoreModelProvider(
        api_key="ic_test_key",
        transport=httpx.MockTransport(handler),
    )
    model = provider.get_model(None)
    resp = asyncio.run(
        model.get_response(
            system_instructions="Be concise.",
            input="Say hello",
            model_settings=ModelSettings(),
            tools=[],
            output_schema=None,
            handoffs=[],
            tracing=ModelTracing.DISABLED,
        )
    )

    assert resp.response_id == "chatcmpl_001"
    assert resp.request_id == "req_001"
    assert resp.usage.input_tokens == 10
    assert resp.usage.output_tokens == 5
    assert resp.usage.total_tokens == 15
    assert len(resp.output) == 1
    assert resp.output[0].content[0].text == "Hello from Idemcore."

    assert captured_requests[0]["temperature"] == 0
    assert captured_requests[0]["stream"] is False
    assert captured_requests[0]["messages"][0] == {"role": "system", "content": "Be concise."}

    assert provider.last_receipt == receipt
    assert len(provider.receipts) == 1
    assert provider.receipt_entries[0].salt == "salt_abc"

    check = verify_receipt(provider, public_key=priv.public_key())
    assert check.ok is True
    assert check.receipt_id == "rcpt_turn_1"


def test_stream_response_emits_deltas_and_captures_receipt() -> None:
    priv = Ed25519PrivateKey.generate()
    receipt = _signed_receipt(priv, "rcpt_stream_1", model="qwen3-coder-30b-a3b-fp8")

    sse_events = [
        {
            "id": "chatcmpl_stream_1",
            "model": "qwen3-coder-30b-a3b-fp8",
            "created": 1700000000,
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Hello "}}],
        },
        {
            "id": "chatcmpl_stream_1",
            "model": "qwen3-coder-30b-a3b-fp8",
            "created": 1700000000,
            "choices": [{"index": 0, "delta": {"content": "world!"}}],
        },
        {
            "id": "chatcmpl_stream_1",
            "model": "qwen3-coder-30b-a3b-fp8",
            "created": 1700000000,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 8, "completion_tokens": 2, "total_tokens": 10},
            "idemcore": {"receipt": receipt},
        },
    ]
    sse_body = _encode_sse(sse_events)

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        assert body["stream"] is True
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=sse_body,
        )

    provider = IdemcoreModelProvider(
        api_key="ic_test_key",
        default_model="qwen3-coder-30b-a3b-fp8",
        transport=httpx.MockTransport(handler),
    )

    async def _run() -> tuple[list[str], str]:
        agent = Agent(name="streamer", instructions="Answer concisely.")
        streamed = Runner.run_streamed(
            agent,
            "Greet me",
            run_config=RunConfig(model_provider=provider, tracing_disabled=True),
        )
        deltas: list[str] = []
        async for ev in streamed.stream_events():
            if ev.type == "raw_response_event" and ev.data.type == "response.output_text.delta":
                deltas.append(ev.data.delta)
        return deltas, str(streamed.final_output)

    deltas, final_output = asyncio.run(_run())
    assert deltas == ["Hello ", "world!"]
    assert final_output == "Hello world!"
    assert provider.last_receipt == receipt
    assert verify_receipt(provider.last_receipt, public_key=priv.public_key()).ok is True


def test_runner_tool_call_passthrough_and_multi_turn_receipts() -> None:
    priv = Ed25519PrivateKey.generate()
    rcpt1 = _signed_receipt(priv, "rcpt_tool_turn_1")
    rcpt2 = _signed_receipt(priv, "rcpt_tool_turn_2")
    turn = 0
    seen_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal turn
        turn += 1
        payload = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(payload)
        if turn == 1:
            assert "tools" in payload
            tool_names = [t["function"]["name"] for t in payload["tools"]]
            assert "add_numbers" in tool_names
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl_t1",
                    "model": DEFAULT_MODEL,
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call_add_1",
                                        "type": "function",
                                        "function": {
                                            "name": "add_numbers",
                                            "arguments": '{"a":19,"b":23}',
                                        },
                                    }
                                ],
                            },
                            "finish_reason": "tool_calls",
                        }
                    ],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
                    "idemcore": {"receipt": rcpt1},
                },
            )
        tool_msgs = [m for m in payload["messages"] if m.get("role") == "tool"]
        assert len(tool_msgs) == 1
        assert "42" in str(tool_msgs[0].get("content"))
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl_t2",
                "model": DEFAULT_MODEL,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "The answer is 42."},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 35, "completion_tokens": 6, "total_tokens": 41},
                "idemcore": {"receipt": rcpt2},
            },
        )

    @function_tool
    def add_numbers(a: int, b: int) -> int:
        """Add two numbers."""
        return a + b

    provider = IdemcoreModelProvider(
        api_key="ic_test_key",
        transport=httpx.MockTransport(handler),
    )
    agent = Agent(
        name="math-agent",
        instructions="Use add_numbers to sum numbers.",
        tools=[add_numbers],
    )

    result = asyncio.run(
        Runner.run(
            agent,
            "What is 19 + 23?",
            run_config=RunConfig(model_provider=provider, tracing_disabled=True),
        )
    )

    assert result.final_output == "The answer is 42."
    assert len(seen_payloads) == 2
    assert len(provider.receipts) == 2
    assert [r["receipt_id"] for r in provider.receipts] == ["rcpt_tool_turn_1", "rcpt_tool_turn_2"]
    assert provider.last_receipt == rcpt2
    for r in provider.receipts:
        assert verify_receipt(r, public_key=priv.public_key()).ok is True


def test_stream_tool_call_passthrough() -> None:
    priv = Ed25519PrivateKey.generate()
    rcpt1 = _signed_receipt(priv, "rcpt_stream_tc_1")
    rcpt2 = _signed_receipt(priv, "rcpt_stream_tc_2")
    turn = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal turn
        turn += 1
        if turn == 1:
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_encode_sse(
                    [
                        {
                            "id": "chatcmpl_st1",
                            "model": DEFAULT_MODEL,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {
                                        "role": "assistant",
                                        "tool_calls": [
                                            {
                                                "index": 0,
                                                "id": "call_s1",
                                                "type": "function",
                                                "function": {"name": "double_val", "arguments": ""},
                                            }
                                        ],
                                    },
                                }
                            ],
                        },
                        {
                            "id": "chatcmpl_st1",
                            "model": DEFAULT_MODEL,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {
                                        "tool_calls": [
                                            {"index": 0, "function": {"arguments": '{"x": 21}'}}
                                        ]
                                    },
                                }
                            ],
                        },
                        {
                            "id": "chatcmpl_st1",
                            "model": DEFAULT_MODEL,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
                            "idemcore": {"receipt": rcpt1},
                        },
                    ]
                ),
            )
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_encode_sse(
                [
                    {
                        "id": "chatcmpl_st2",
                        "model": DEFAULT_MODEL,
                        "choices": [{"index": 0, "delta": {"content": "Doubled is 42."}}],
                    },
                    {
                        "id": "chatcmpl_st2",
                        "model": DEFAULT_MODEL,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                        "idemcore": {"receipt": rcpt2},
                    },
                ]
            ),
        )

    @function_tool
    def double_val(x: int) -> int:
        """Double a value."""
        return x * 2

    provider = IdemcoreModelProvider(
        api_key="ic_test_key",
        transport=httpx.MockTransport(handler),
    )

    async def _run() -> str:
        agent = Agent(name="stream-tool", instructions="Use double_val.", tools=[double_val])
        streamed = Runner.run_streamed(
            agent,
            "Double 21",
            run_config=RunConfig(model_provider=provider, tracing_disabled=True),
        )
        async for _ in streamed.stream_events():
            pass
        return str(streamed.final_output)

    output = asyncio.run(_run())
    assert output == "Doubled is 42."
    assert [r["receipt_id"] for r in provider.receipts] == ["rcpt_stream_tc_1", "rcpt_stream_tc_2"]


def test_sampling_validation_rejects_non_greedy() -> None:
    model = IdemcoreModel(api_key="ic_test_key")

    for bad_settings in (
        ModelSettings(temperature=0.7),
        ModelSettings(top_p=0.9),
        ModelSettings(frequency_penalty=0.5),
        ModelSettings(presence_penalty=0.2),
    ):
        with pytest.raises(ValueError):
            asyncio.run(
                model.get_response(
                    system_instructions=None,
                    input="hi",
                    model_settings=bad_settings,
                    tools=[],
                    output_schema=None,
                    handoffs=[],
                    tracing=ModelTracing.DISABLED,
                )
            )


def test_error_handling_http_network_and_malformed_payloads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("IDEMCORE_API_KEY", raising=False)
    no_key_model = IdemcoreModel()
    with pytest.raises(IdemcoreAPIError, match="API key"):
        asyncio.run(
            no_key_model.get_response(
                system_instructions=None,
                input="hi",
                model_settings=ModelSettings(),
                tools=[],
                output_schema=None,
                handoffs=[],
                tracing=ModelTracing.DISABLED,
            )
        )

    def http_err(_: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"error": {"message": "Rate limit exceeded"}})

    err_model = IdemcoreModel(api_key="ic_test_key", transport=httpx.MockTransport(http_err))
    with pytest.raises(IdemcoreAPIError, match="Rate limit exceeded") as exc_info:
        asyncio.run(
            err_model.get_response(
                system_instructions=None,
                input="hi",
                model_settings=ModelSettings(),
                tools=[],
                output_schema=None,
                handoffs=[],
                tracing=ModelTracing.DISABLED,
            )
        )
    assert exc_info.value.status_code == 429

    def net_err(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    net_model = IdemcoreModel(api_key="ic_test_key", transport=httpx.MockTransport(net_err))
    with pytest.raises(IdemcoreAPIError, match="HTTP request failed"):
        asyncio.run(
            net_model.get_response(
                system_instructions=None,
                input="hi",
                model_settings=ModelSettings(),
                tools=[],
                output_schema=None,
                handoffs=[],
                tracing=ModelTracing.DISABLED,
            )
        )

    def empty_choices(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"id": "chatcmpl_empty", "choices": []})

    empty_model = IdemcoreModel(api_key="ic_test_key", transport=httpx.MockTransport(empty_choices))
    with pytest.raises(IdemcoreAPIError, match="no choices"):
        asyncio.run(
            empty_model.get_response(
                system_instructions=None,
                input="hi",
                model_settings=ModelSettings(),
                tools=[],
                output_schema=None,
                handoffs=[],
                tracing=ModelTracing.DISABLED,
            )
        )

    def bad_sse(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=b"data: {not-valid-json}\n\n",
        )

    sse_model = IdemcoreModel(api_key="ic_test_key", transport=httpx.MockTransport(bad_sse))

    async def _drain_bad_sse() -> None:
        async for _ in sse_model.stream_response(
            system_instructions=None,
            input="hi",
            model_settings=ModelSettings(),
            tools=[],
            output_schema=None,
            handoffs=[],
            tracing=ModelTracing.DISABLED,
        ):
            pass

    with pytest.raises(IdemcoreAPIError, match="Malformed JSON"):
        asyncio.run(_drain_bad_sse())
