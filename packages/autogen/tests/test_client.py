# SPDX-License-Identifier: Apache-2.0
"""Unit tests for IdemcoreChatCompletionClient (AutoGen ChatCompletionClient)."""

from __future__ import annotations

import asyncio
import base64
import json
from typing import Any

import httpx
import pytest
from autogen_core import CancellationToken, FunctionCall
from autogen_core.models import (
    AssistantMessage,
    ChatCompletionClient,
    CreateResult,
    FunctionExecutionResult,
    FunctionExecutionResultMessage,
    SystemMessage,
    UserMessage,
)
from autogen_core.tools import ToolSchema
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
from pydantic import BaseModel

from idemcore_autogen import (
    DEFAULT_MODEL,
    SUPPORTED_MODELS,
    IdemcoreAPIError,
    IdemcoreChatCompletionClient,
    canonical_json_bytes,
    verify_receipt,
)


def _make_signed_receipt(
    private_key: Ed25519PrivateKey,
    *,
    receipt_id: str = "rcpt_test_001",
    model: str = DEFAULT_MODEL,
) -> dict[str, Any]:
    unsigned: dict[str, Any] = {
        "receipt_version": "r1",
        "receipt_id": receipt_id,
        "model": model,
        "key_id": "idemcore-test-key",
        "output_sha256": "a" * 64,
    }
    sig = private_key.sign(canonical_json_bytes(unsigned))
    signed = dict(unsigned)
    signed["signature"] = base64.urlsafe_b64encode(sig).decode("ascii").rstrip("=")
    return signed


def _raw_public_key(private_key: Ed25519PrivateKey) -> bytes:
    return private_key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)


class _StructuredAnswer(BaseModel):
    summary: str
    score: float


@pytest.mark.parametrize("model_name", SUPPORTED_MODELS)
async def test_create_basic_completion_and_receipt_capture(model_name: str) -> None:
    priv = Ed25519PrivateKey.generate()
    receipt = _make_signed_receipt(priv, receipt_id=f"rcpt_{model_name}", model=model_name)
    captured_requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_requests.append(request)
        body = json.loads(request.content.decode("utf-8"))
        assert body["model"] == model_name
        assert body["temperature"] == 0.0
        assert body["stream"] is False
        assert request.headers["authorization"] == "Bearer test-key-123"
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-001",
                "model": model_name,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Deterministic reply."},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 12, "completion_tokens": 4, "total_tokens": 16},
                "idemcore": {"receipt": receipt, "receipt_id": receipt["receipt_id"]},
            },
        )

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as http_client:
        client = IdemcoreChatCompletionClient(
            model=model_name,
            api_key="test-key-123",
            http_client=http_client,
        )
        assert isinstance(client, ChatCompletionClient)
        result = await client.create(
            [
                SystemMessage(content="Be concise."),
                UserMessage(content="Hello", source="user"),
            ]
        )

    assert len(captured_requests) == 1
    assert str(captured_requests[0].url) == "https://api.idemcore.net/v1/chat/completions"
    assert isinstance(result, CreateResult)
    assert result.content == "Deterministic reply."
    assert result.finish_reason == "stop"
    assert result.usage.prompt_tokens == 12
    assert result.usage.completion_tokens == 4
    assert result.cached is False
    assert client.total_usage().prompt_tokens == 12
    assert client.actual_usage().completion_tokens == 4

    assert client.last_receipt == receipt
    assert client.last_receipt_entry is not None
    assert client.last_receipt_entry.receipt_id == receipt["receipt_id"]
    check = verify_receipt(
        client,
        public_key=_raw_public_key(priv),
        expected_sha256=client.last_receipt_entry.receipt_sha256,
    )
    assert check.ok


async def test_create_stream_text_and_receipt_capture() -> None:
    priv = Ed25519PrivateKey.generate()
    receipt = _make_signed_receipt(priv, receipt_id="rcpt_stream_01")

    sse_events = [
        {
            "id": "chatcmpl-stream-1",
            "model": DEFAULT_MODEL,
            "choices": [{"index": 0, "delta": {"content": "Hello "}, "finish_reason": None}],
        },
        {
            "id": "chatcmpl-stream-1",
            "model": DEFAULT_MODEL,
            "choices": [{"index": 0, "delta": {"content": "AutoGen!"}, "finish_reason": "stop"}],
        },
        {
            "id": "chatcmpl-stream-1",
            "model": DEFAULT_MODEL,
            "choices": [],
            "usage": {"prompt_tokens": 9, "completion_tokens": 3},
            "idemcore": {"receipt": receipt},
        },
    ]
    sse_payload = "".join(f"data: {json.dumps(ev)}\n\n" for ev in sse_events) + "data: [DONE]\n\n"

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        assert body["stream"] is True
        assert body["temperature"] == 0.0
        assert body["stream_options"] == {"include_usage": True}
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=sse_payload.encode("utf-8"),
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        client = IdemcoreChatCompletionClient(api_key="test-key", http_client=http_client)
        chunks: list[str] = []
        final_result: CreateResult | None = None
        async for item in client.create_stream([UserMessage(content="Hi", source="user")]):
            if isinstance(item, CreateResult):
                final_result = item
            else:
                chunks.append(item)

    assert chunks == ["Hello ", "AutoGen!"]
    assert final_result is not None
    assert final_result.content == "Hello AutoGen!"
    assert final_result.finish_reason == "stop"
    assert final_result.usage.prompt_tokens == 9
    assert final_result.usage.completion_tokens == 3
    assert client.total_usage().completion_tokens == 3
    assert verify_receipt(client, public_key=_raw_public_key(priv)).ok


async def test_tool_calling_round_trip_create() -> None:
    tool_schema: ToolSchema = {
        "name": "get_weather",
        "description": "Look up weather by city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    }
    seen_bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_bodies.append(body)
        if len(seen_bodies) == 1:
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl-tool-1",
                    "model": DEFAULT_MODEL,
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call_weather_1",
                                        "type": "function",
                                        "function": {
                                            "name": "get_weather",
                                            "arguments": '{"city":"Hanoi"}',
                                        },
                                    }
                                ],
                            },
                            "finish_reason": "tool_calls",
                        }
                    ],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 8},
                },
            )
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-tool-2",
                "model": DEFAULT_MODEL,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Hanoi is sunny at 26C."},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 35, "completion_tokens": 7},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        client = IdemcoreChatCompletionClient(api_key="test-key", http_client=http_client)
        turn1 = await client.create(
            [UserMessage(content="Weather in Hanoi?", source="user")],
            tools=[tool_schema],
            tool_choice="auto",
        )
        assert turn1.finish_reason == "function_calls"
        assert isinstance(turn1.content, list)
        assert turn1.content == [
            FunctionCall(id="call_weather_1", name="get_weather", arguments='{"city":"Hanoi"}')
        ]

        turn2 = await client.create(
            [
                UserMessage(content="Weather in Hanoi?", source="user"),
                AssistantMessage(content=turn1.content, source="assistant"),
                FunctionExecutionResultMessage(
                    content=[
                        FunctionExecutionResult(
                            content='{"temp_c": 26, "condition": "sunny"}',
                            name="get_weather",
                            call_id="call_weather_1",
                        )
                    ]
                ),
            ],
            tools=[tool_schema],
        )

    assert turn2.finish_reason == "stop"
    assert turn2.content == "Hanoi is sunny at 26C."
    assert seen_bodies[0]["tools"][0]["function"]["name"] == "get_weather"
    assert seen_bodies[0]["tool_choice"] == "auto"
    assert seen_bodies[1]["messages"][1]["role"] == "assistant"
    assert seen_bodies[1]["messages"][1]["tool_calls"][0]["id"] == "call_weather_1"
    assert seen_bodies[1]["messages"][2]["role"] == "tool"
    assert seen_bodies[1]["messages"][2]["tool_call_id"] == "call_weather_1"
    assert client.total_usage().prompt_tokens == 55
    assert client.total_usage().completion_tokens == 15


async def test_create_stream_tool_calls_accumulation() -> None:
    sse_events = [
        {
            "id": "chatcmpl-tc-stream",
            "model": DEFAULT_MODEL,
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_sum_1",
                                "type": "function",
                                "function": {"name": "add", "arguments": '{"a":'},
                            }
                        ]
                    },
                    "finish_reason": None,
                }
            ],
        },
        {
            "id": "chatcmpl-tc-stream",
            "model": DEFAULT_MODEL,
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "function": {"arguments": ' 2, "b": 3}'},
                            }
                        ]
                    },
                    "finish_reason": "tool_calls",
                }
            ],
        },
    ]
    sse_payload = "".join(f"data: {json.dumps(ev)}\n\n" for ev in sse_events) + "data: [DONE]\n\n"

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=sse_payload.encode("utf-8"),
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        client = IdemcoreChatCompletionClient(api_key="test-key", http_client=http_client)
        items = [
            item
            async for item in client.create_stream(
                [UserMessage(content="Add 2 and 3", source="user")]
            )
        ]

    assert len(items) == 1
    result = items[0]
    assert isinstance(result, CreateResult)
    assert result.finish_reason == "function_calls"
    assert result.content == [
        FunctionCall(id="call_sum_1", name="add", arguments='{"a": 2, "b": 3}')
    ]


async def test_json_output_and_structured_schema() -> None:
    seen_formats: list[Any] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_formats.append(body.get("response_format"))
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-json",
                "model": DEFAULT_MODEL,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": '{"summary":"ok","score":1.0}'},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 5, "completion_tokens": 5},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        client = IdemcoreChatCompletionClient(api_key="test-key", http_client=http_client)
        await client.create([UserMessage(content="JSON", source="user")], json_output=True)
        await client.create(
            [UserMessage(content="Structured", source="user")],
            json_output=_StructuredAnswer,
        )

    assert seen_formats[0] == {"type": "json_object"}
    assert seen_formats[1]["type"] == "json_schema"
    assert seen_formats[1]["json_schema"]["name"] == "_StructuredAnswer"
    assert seen_formats[1]["json_schema"]["strict"] is True


async def test_greedy_decoding_enforced() -> None:
    with pytest.raises(ValueError, match="temperature=0.0"):
        IdemcoreChatCompletionClient(api_key="test-key", temperature=0.7)

    client = IdemcoreChatCompletionClient(api_key="test-key")
    with pytest.raises(ValueError, match="temperature=0.0"):
        await client.create(
            [UserMessage(content="Hi", source="user")],
            extra_create_args={"temperature": 0.5},
        )
    await client.close()


async def test_cancellation_token_pre_cancelled() -> None:
    token = CancellationToken()
    token.cancel()
    client = IdemcoreChatCompletionClient(api_key="test-key")
    with pytest.raises(asyncio.CancelledError):
        await client.create(
            [UserMessage(content="Hi", source="user")],
            cancellation_token=token,
        )
    with pytest.raises(asyncio.CancelledError):
        async for _ in client.create_stream(
            [UserMessage(content="Hi", source="user")],
            cancellation_token=token,
        ):
            pass
    await client.close()


async def test_error_handling_and_token_helpers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("IDEMCORE_API_KEY", raising=False)
    no_key_client = IdemcoreChatCompletionClient()
    with pytest.raises(IdemcoreAPIError, match="Missing Idemcore API key"):
        await no_key_client.create([UserMessage(content="Hi", source="user")])
    await no_key_client.close()

    def error_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": {"message": "Invalid API key."}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(error_handler)) as http_client:
        client = IdemcoreChatCompletionClient(api_key="bad-key", http_client=http_client)
        with pytest.raises(IdemcoreAPIError) as exc_info:
            await client.create([UserMessage(content="Hi", source="user")])
        assert exc_info.value.status_code == 401
        assert "Invalid API key." in str(exc_info.value)

        with pytest.raises(IdemcoreAPIError) as stream_exc:
            async for _ in client.create_stream([UserMessage(content="Hi", source="user")]):
                pass
        assert stream_exc.value.status_code == 401

        msgs = [UserMessage(content="Count these tokens", source="user")]
        tokens = client.count_tokens(msgs)
        remaining = client.remaining_tokens(msgs)
        assert tokens > 0
        assert remaining == 131072 - tokens
        assert client.model_info["function_calling"] is True
        assert client.capabilities["json_output"] is True
