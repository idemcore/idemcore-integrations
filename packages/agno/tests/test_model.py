"""Unit tests for idemcore-agno."""

from __future__ import annotations

import asyncio
import base64
import json
import threading
from typing import Any

import httpx
import pytest
from agno.agent import Agent
from agno.exceptions import ModelProviderError
from agno.models.base import Model
from agno.models.message import Message
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from pydantic import BaseModel

from idemcore_agno import (
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    SUPPORTED_MODELS,
    IdemcoreConfigError,
    IdemcoreModel,
    ReceiptLedger,
    canonical_receipt_bytes,
    merge_stream_tool_calls,
    messages_to_openai,
    verify_receipt,
)

TEST_KEY = "ic_test_key"


def _make_signed_receipt(model: str = DEFAULT_MODEL) -> tuple[dict[str, Any], bytes]:
    private_key = Ed25519PrivateKey.generate()
    public_raw = private_key.public_key().public_bytes(
        encoding=serialization.Encoding.Raw, format=serialization.PublicFormat.Raw
    )
    receipt: dict[str, Any] = {
        "schema_version": "r1",
        "key_id": "ed25519-test-key",
        "request_id": "req_001",
        "model": model,
        "output_preview": "hello",
        "public_key": base64.urlsafe_b64encode(public_raw).decode("ascii").rstrip("="),
    }
    sig = private_key.sign(canonical_receipt_bytes(receipt))
    receipt["signature"] = base64.urlsafe_b64encode(sig).decode("ascii").rstrip("=")
    return receipt, public_raw


def _completion(
    content: str | None = "Hello",
    *,
    tool_calls: list[dict[str, Any]] | None = None,
    receipt: dict[str, Any] | None = None,
    model: str = DEFAULT_MODEL,
    usage: dict[str, Any] | None = None,
) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
    body: dict[str, Any] = {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": "tool_calls" if tool_calls else "stop",
            }
        ],
        "usage": usage
        if usage is not None
        else {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
    }
    if receipt is not None:
        body["idemcore_receipt"] = receipt
    return body


def _sse(chunks: list[dict[str, Any]]) -> bytes:
    text = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
    return text.encode("utf-8")


def _chunk(delta: dict[str, Any], finish: str | None = None, **extra: Any) -> dict[str, Any]:
    chunk = {
        "id": "chatcmpl-s",
        "object": "chat.completion.chunk",
        "model": DEFAULT_MODEL,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }
    chunk.update(extra)
    return chunk


class Recorder:
    """MockTransport handler that records requests and returns queued responses."""

    def __init__(self, responses: list[httpx.Response]) -> None:
        self.responses = list(responses)
        self.requests: list[httpx.Request] = []
        self.lock = threading.Lock()

    def __call__(self, request: httpx.Request) -> httpx.Response:
        with self.lock:
            self.requests.append(request)
            if len(self.responses) > 1:
                return self.responses.pop(0)
            return self.responses[0]

    def bodies(self) -> list[dict[str, Any]]:
        return [json.loads(r.content) for r in self.requests]


def _json(body: dict[str, Any], status: int = 200, headers: dict[str, str] | None = None):
    return httpx.Response(status, json=body, headers=headers)


def _model(recorder: Recorder, model_id: str = DEFAULT_MODEL, **kwargs: Any) -> IdemcoreModel:
    transport = httpx.MockTransport(recorder)
    return IdemcoreModel(
        id=model_id,
        api_key=TEST_KEY,
        http_client=httpx.Client(transport=transport),
        async_http_client=httpx.AsyncClient(transport=transport),
        **kwargs,
    )


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("IDEMCORE_API_KEY", raising=False)
    monkeypatch.delenv("IDEMCORE_BASE_URL", raising=False)


# ---------------------------------------------------------------------- basics
def test_is_agno_model_and_defaults():
    model = IdemcoreModel(api_key=TEST_KEY)
    assert isinstance(model, Model)
    assert model.id == DEFAULT_MODEL == "qwen3-30b-a3b-fp8"
    assert model.get_provider() == "Idemcore"
    assert model.endpoint == DEFAULT_BASE_URL + "/chat/completions"
    assert SUPPORTED_MODELS == ("qwen3-30b-a3b-fp8", "qwen3-coder-30b-a3b-fp8", "qwen3-vl-30b-a3b-fp8")


def test_missing_api_key_raises():
    model = IdemcoreModel()
    with pytest.raises(IdemcoreConfigError):
        model._headers()


def test_api_key_from_env(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("IDEMCORE_API_KEY", "env-key")
    assert IdemcoreModel()._headers()["Authorization"] == "Bearer env-key"


def test_base_url_overrides(monkeypatch: pytest.MonkeyPatch):
    assert IdemcoreModel(base_url="https://example.test/v1/").endpoint == (
        "https://example.test/v1/chat/completions"
    )
    monkeypatch.setenv("IDEMCORE_BASE_URL", "https://env.test/v1")
    assert IdemcoreModel().endpoint == "https://env.test/v1/chat/completions"
    assert IdemcoreModel(base_url="https://x.test/v1/chat/completions").endpoint == (
        "https://x.test/v1/chat/completions"
    )


def test_empty_base_url_rejected():
    with pytest.raises(IdemcoreConfigError):
        _ = IdemcoreModel(base_url="  ").endpoint


@pytest.mark.parametrize("model_id", list(SUPPORTED_MODELS))
def test_invoke_temperature_zero_for_each_model(model_id: str):
    rec = Recorder([_json(_completion())])
    model = _model(rec, model_id, temperature=0.9, request_params={"temperature": 1.5, "top_k": 3})
    out = model.invoke([Message(role="user", content="hi")], Message(role="assistant"))
    body = rec.bodies()[0]
    assert body["temperature"] == 0.0
    assert body["model"] == model_id
    assert body["stream"] is False
    assert body["top_k"] == 3
    assert rec.requests[0].headers["authorization"] == f"Bearer {TEST_KEY}"
    assert str(rec.requests[0].url) == DEFAULT_BASE_URL + "/chat/completions"
    assert out.content == "Hello"


def test_extra_body_temperature_dropped():
    model = IdemcoreModel(api_key=TEST_KEY, extra_body={"temperature": 0.7, "seed_tag": "a"})
    body = model.build_request([Message(role="user", content="x")])
    assert body["temperature"] == 0.0
    assert body["seed_tag"] == "a"


# ---------------------------------------------------------------------- messages / tools
def test_message_conversion_roles_and_tool_round_trip():
    msgs = [
        Message(role="system", content="sys"),
        Message(
            role="user", content=[{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]
        ),
        Message(
            role="assistant",
            content=None,
            tool_calls=[
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": '{"city": "Hue"}'},
                }
            ],
        ),
        Message(role="tool", content="sunny", tool_call_id="call_1"),
    ]
    out = messages_to_openai(msgs)
    assert out[0] == {"role": "system", "content": "sys"}
    assert out[1] == {"role": "user", "content": "a\nb"}
    assert out[2]["role"] == "assistant" and out[2]["content"] is None
    assert out[2]["tool_calls"][0]["function"]["name"] == "get_weather"
    assert out[3] == {"role": "tool", "content": "sunny", "tool_call_id": "call_1"}


def test_tools_and_tool_choice_and_response_format():
    class Answer(BaseModel):
        value: int

    tools = [
        {
            "type": "function",
            "function": {"name": "get_weather", "parameters": {"type": "object"}},
        }
    ]
    model = IdemcoreModel(api_key=TEST_KEY, max_tokens=64)
    body = model.build_request(
        [Message(role="user", content="x")],
        tools=tools,
        tool_choice="auto",
        response_format=Answer,
    )
    assert body["tools"] == tools
    assert body["tool_choice"] == "auto"
    assert body["max_tokens"] == 64
    assert body["response_format"]["type"] == "json_schema"
    assert body["response_format"]["json_schema"]["name"] == "Answer"
    stream_body = model.build_request([Message(role="user", content="x")], stream=True)
    assert stream_body["stream"] is True
    assert stream_body["stream_options"] == {"include_usage": True}


def test_tool_call_response_and_usage_mapping():
    receipt, _ = _make_signed_receipt()
    rec = Recorder(
        [
            _json(
                _completion(
                    None,
                    tool_calls=[
                        {
                            "id": "call_9",
                            "type": "function",
                            "function": {"name": "get_weather", "arguments": '{"city":"Hue"}'},
                        }
                    ],
                    receipt=receipt,
                    usage={
                        "prompt_tokens": 20,
                        "completion_tokens": 5,
                        "total_tokens": 25,
                        "prompt_tokens_details": {"cached_tokens": 4},
                        "completion_tokens_details": {"reasoning_tokens": 2},
                    },
                )
            )
        ]
    )
    model = _model(rec)
    out = model.invoke([Message(role="user", content="weather?")], Message(role="assistant"))
    assert out.tool_calls == [
        {
            "id": "call_9",
            "type": "function",
            "function": {"name": "get_weather", "arguments": '{"city":"Hue"}'},
        }
    ]
    assert out.response_usage is not None
    assert out.response_usage.input_tokens == 20
    assert out.response_usage.output_tokens == 5
    assert out.response_usage.total_tokens == 25
    assert out.response_usage.cache_read_tokens == 4
    assert out.response_usage.reasoning_tokens == 2
    assert out.provider_data["finish_reason"] == "tool_calls"
    attached = out.provider_data["idemcore_receipt"]
    assert attached["receipt"] == receipt
    assert verify_receipt(attached["receipt"], expected_sha256=attached["receipt_sha256"]).valid


def test_reasoning_content_is_kept():
    body = _completion("answer")
    body["choices"][0]["message"]["reasoning_content"] = "thinking"
    out = _model(Recorder([_json(body)])).invoke(
        [Message(role="user", content="q")], Message(role="assistant")
    )
    assert out.reasoning_content == "thinking"
    assert out.content == "answer"


# ---------------------------------------------------------------------- async
async def test_ainvoke():
    rec = Recorder([_json(_completion("async hi"))])
    model = _model(rec, temperature=0.8)
    out = await model.ainvoke([Message(role="user", content="hi")], Message(role="assistant"))
    assert out.content == "async hi"
    assert rec.bodies()[0]["temperature"] == 0.0


# ---------------------------------------------------------------------- streaming
def _text_stream(receipt: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    chunks = [
        _chunk({"role": "assistant", "content": ""}),
        _chunk({"content": "Hel"}),
        _chunk({"content": "lo"}),
        _chunk({}, finish="stop"),
        {
            "id": "chatcmpl-s",
            "model": DEFAULT_MODEL,
            "choices": [],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
        },
    ]
    if receipt is not None:
        chunks[-1]["idemcore_receipt"] = receipt
    return chunks


def test_invoke_stream():
    receipt, _ = _make_signed_receipt()
    rec = Recorder([httpx.Response(200, content=_sse(_text_stream(receipt)))])
    model = _model(rec)
    deltas = list(
        model.invoke_stream([Message(role="user", content="hi")], Message(role="assistant"))
    )
    assert "".join(d.content or "" for d in deltas) == "Hello"
    usage = [d.response_usage for d in deltas if d.response_usage is not None]
    assert usage and usage[-1].total_tokens == 5
    body = rec.bodies()[0]
    assert body["stream"] is True and body["temperature"] == 0.0
    assert len(model.receipts) == 1
    assert model.last_receipt == receipt


async def test_ainvoke_stream():
    rec = Recorder([httpx.Response(200, content=_sse(_text_stream()))])
    model = _model(rec)
    parts = []
    async for d in model.ainvoke_stream(
        [Message(role="user", content="hi")], Message(role="assistant")
    ):
        parts.append(d.content or "")
    assert "".join(parts) == "Hello"
    assert rec.bodies()[0]["stream"] is True


def test_merge_stream_tool_calls():
    deltas = [
        {
            "index": 0,
            "id": "call_a",
            "type": "function",
            "function": {"name": "get_weather", "arguments": ""},
        },
        {"index": 0, "function": {"arguments": '{"city":'}},
        {"index": 0, "function": {"arguments": ' "Hue"}'}},
        {
            "index": 1,
            "id": "call_b",
            "type": "function",
            "function": {"name": "f", "arguments": ""},
        },
    ]
    merged = merge_stream_tool_calls(deltas)
    assert [m["id"] for m in merged] == ["call_a", "call_b"]
    assert merged[0]["function"] == {"name": "get_weather", "arguments": '{"city": "Hue"}'}


def _tool_stream() -> list[dict[str, Any]]:
    return [
        _chunk({"role": "assistant"}),
        _chunk(
            {
                "tool_calls": [
                    {
                        "index": 0,
                        "id": "call_s1",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": ""},
                    }
                ]
            }
        ),
        _chunk({"tool_calls": [{"index": 0, "function": {"arguments": '{"city": "Hue"}'}}]}),
        _chunk({}, finish="tool_calls"),
    ]


# ---------------------------------------------------------------------- Agent end-to-end
WEATHER_CALLS: list[str] = []


def get_weather(city: str) -> str:
    """Return a short weather summary for a city."""
    WEATHER_CALLS.append(city)
    return f"{city}: sunny"


def _tool_call_body() -> dict[str, Any]:
    return _completion(
        None,
        tool_calls=[
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "get_weather", "arguments": '{"city": "Hue"}'},
            }
        ],
    )


def test_agent_run_with_tool():
    WEATHER_CALLS.clear()
    receipt, _ = _make_signed_receipt()
    rec = Recorder([_json(_tool_call_body()), _json(_completion("Hue is sunny.", receipt=receipt))])
    model = _model(rec)
    agent = Agent(model=model, tools=[get_weather], telemetry=False)
    result = agent.run("Weather in Hue?")
    assert result.content == "Hue is sunny."
    assert WEATHER_CALLS == ["Hue"]
    bodies = rec.bodies()
    assert len(bodies) == 2
    assert all(b["temperature"] == 0.0 for b in bodies)
    assert bodies[0]["tools"][0]["function"]["name"] == "get_weather"
    second = bodies[1]["messages"]
    assert any(m["role"] == "assistant" and m.get("tool_calls") for m in second)
    tool_msgs = [m for m in second if m["role"] == "tool"]
    assert tool_msgs and tool_msgs[0]["tool_call_id"] == "call_1"
    assert "sunny" in tool_msgs[0]["content"]
    assert result.metrics is not None and result.metrics.total_tokens > 0
    assert len(model.receipts) == 1


async def test_agent_arun_with_tool():
    WEATHER_CALLS.clear()
    rec = Recorder([_json(_tool_call_body()), _json(_completion("Hue is sunny."))])
    model = _model(rec)
    agent = Agent(model=model, tools=[get_weather], telemetry=False)
    result = await agent.arun("Weather in Hue?")
    assert result.content == "Hue is sunny."
    assert WEATHER_CALLS == ["Hue"]
    assert all(b["temperature"] == 0.0 for b in rec.bodies())


def test_agent_run_stream_with_tool():
    WEATHER_CALLS.clear()
    receipt, _ = _make_signed_receipt()
    rec = Recorder(
        [
            httpx.Response(200, content=_sse(_tool_stream())),
            httpx.Response(200, content=_sse(_text_stream(receipt))),
        ]
    )
    model = _model(rec)
    agent = Agent(model=model, tools=[get_weather], telemetry=False)
    events = list(agent.run("Weather in Hue?", stream=True))
    assert events
    assert WEATHER_CALLS == ["Hue"]
    bodies = rec.bodies()
    assert len(bodies) == 2 and all(b["stream"] is True for b in bodies)
    second = bodies[1]["messages"]
    assistant = [m for m in second if m["role"] == "assistant" and m.get("tool_calls")]
    assert assistant
    assert assistant[0]["tool_calls"][0]["function"]["arguments"] == '{"city": "Hue"}'
    assert len(model.receipts) == 1


async def test_agent_arun_stream_with_tool():
    WEATHER_CALLS.clear()
    rec = Recorder(
        [
            httpx.Response(200, content=_sse(_tool_stream())),
            httpx.Response(200, content=_sse(_text_stream())),
        ]
    )
    model = _model(rec)
    agent = Agent(model=model, tools=[get_weather], telemetry=False)
    events = [e async for e in agent.arun("Weather in Hue?", stream=True)]
    assert events
    assert WEATHER_CALLS == ["Hue"]
    assert len(rec.bodies()) == 2


def test_model_response_metrics_via_response():
    rec = Recorder([_json(_completion("Hello"))])
    model = _model(rec)
    out = model.response([Message(role="user", content="hi")])
    assert out.content == "Hello"
    assert out.response_usage is not None and out.response_usage.input_tokens == 11


# ---------------------------------------------------------------------- receipts
def test_receipt_from_response_header():
    receipt, _ = _make_signed_receipt()
    header = base64.urlsafe_b64encode(json.dumps(receipt).encode()).decode().rstrip("=")
    rec = Recorder([_json(_completion(), headers={"x-idemcore-receipt": header})])
    model = _model(rec)
    model.invoke([Message(role="user", content="hi")], Message(role="assistant"))
    assert model.last_receipt == receipt


def test_no_receipt_means_empty_ledger():
    model = _model(Recorder([_json(_completion())]))
    out = model.invoke([Message(role="user", content="hi")], Message(role="assistant"))
    assert model.receipts == []
    assert model.last_receipt is None and model.last_receipt_entry is None
    assert "idemcore_receipt" not in (out.provider_data or {})


def test_ledger_thread_safe_concurrency():
    ledger = ReceiptLedger()

    def worker(n: int) -> None:
        for i in range(50):
            ledger.record({"n": n, "i": i})

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(ledger) == 400
    assert len(ledger.receipt_entries) == 400


def test_ledger_returns_copies_and_clears():
    receipt, _ = _make_signed_receipt()
    model = _model(Recorder([_json(_completion(receipt=receipt))]))
    model.invoke([Message(role="user", content="hi")], Message(role="assistant"))
    got = model.last_receipt
    assert got is not None
    got["model"] = "changed"
    assert model.last_receipt["model"] == DEFAULT_MODEL
    entry = model.last_receipt_entry
    assert entry is not None and entry.response_id == "chatcmpl-1"
    assert model.receipt_entries[0].receipt_sha256 == entry.receipt_sha256
    model.clear_receipts()
    assert model.receipts == []


def test_verify_receipt_valid():
    receipt, pub = _make_signed_receipt()
    result = verify_receipt(receipt, public_key=pub)
    assert result.valid and result.reason == "ok" and result.signature_verified


def test_verify_receipt_tampered_payload():
    receipt, _ = _make_signed_receipt()
    receipt["output_preview"] = "tampered"
    result = verify_receipt(receipt)
    assert not result.valid and result.reason == "invalid_signature"


def test_verify_receipt_sha_mismatch():
    receipt, _ = _make_signed_receipt()
    result = verify_receipt(receipt, expected_sha256="00" * 32)
    assert not result.valid and result.reason == "sha256_mismatch"


def test_verify_receipt_missing():
    assert verify_receipt(None).reason == "missing_receipt"
    assert verify_receipt({}).reason == "missing_receipt"


def test_verify_receipt_missing_signature():
    receipt, _ = _make_signed_receipt()
    receipt.pop("signature")
    assert verify_receipt(receipt).reason == "missing_signature"


def test_verify_receipt_wrong_key():
    receipt, _ = _make_signed_receipt()
    _, other_pub = _make_signed_receipt()
    result = verify_receipt(receipt, public_key=other_pub)
    assert not result.valid and result.reason == "invalid_signature"


# ---------------------------------------------------------------------- errors
def test_http_error_raises():
    rec = Recorder([_json({"error": {"message": "bad key"}}, status=401)])
    with pytest.raises(ModelProviderError) as exc:
        _model(rec).invoke([Message(role="user", content="hi")], Message(role="assistant"))
    assert exc.value.status_code == 401
    assert "bad key" in str(exc.value)


async def test_async_http_error_raises():
    rec = Recorder([_json({"error": {"message": "limited"}}, status=429)])
    with pytest.raises(ModelProviderError):
        await _model(rec).ainvoke([Message(role="user", content="hi")], Message(role="assistant"))


def test_stream_http_error_raises():
    rec = Recorder([_json({"error": {"message": "oops"}}, status=500)])
    with pytest.raises(ModelProviderError):
        list(_model(rec).invoke_stream([Message(role="user", content="x")], Message(role="a")))


def test_invalid_json_raises():
    rec = Recorder([httpx.Response(200, content=b"not json")])
    with pytest.raises(ModelProviderError):
        _model(rec).invoke([Message(role="user", content="hi")], Message(role="assistant"))


def test_missing_choices_raises():
    rec = Recorder([_json({"id": "x", "choices": []})])
    with pytest.raises(ModelProviderError):
        _model(rec).invoke([Message(role="user", content="hi")], Message(role="assistant"))


def test_error_object_in_200_raises():
    rec = Recorder([_json({"error": "failed"})])
    with pytest.raises(ModelProviderError):
        _model(rec).invoke([Message(role="user", content="hi")], Message(role="assistant"))


def test_transport_error_raises():
    def boom(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down", request=request)

    model = IdemcoreModel(
        api_key=TEST_KEY, http_client=httpx.Client(transport=httpx.MockTransport(boom))
    )
    with pytest.raises(ModelProviderError):
        model.invoke([Message(role="user", content="hi")], Message(role="assistant"))


def test_close_helpers():
    model = _model(Recorder([_json(_completion())]))
    model.close()
    assert model.http_client is None
    asyncio.run(model.aclose())
    assert model.async_http_client is None
