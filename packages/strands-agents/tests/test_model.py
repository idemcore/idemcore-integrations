"""Unit tests for idemcore-strands."""

from __future__ import annotations

import base64
import json
import threading
from typing import Any

import httpx
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from pydantic import BaseModel
from strands import Agent, tool
from strands.models import Model

from idemcore_strands import (
    DEFAULT_MODEL,
    SUPPORTED_MODELS,
    IdemcoreAPIError,
    IdemcoreConfigError,
    IdemcoreModel,
    IdemcoreStructuredOutputError,
    ReceiptLedger,
    aiter_sse_events,
    canonical_receipt_bytes,
    compute_receipt_sha256,
    messages_to_openai,
    tools_to_openai,
    verify_receipt,
)

TEST_KEY = "ic_test_key"


def _make_signed_receipt(
    *,
    model: str = DEFAULT_MODEL,
    request_id: str = "req_001",
    output_text: str = "hello",
) -> tuple[dict[str, Any], Ed25519PrivateKey, bytes]:
    private_key = Ed25519PrivateKey.generate()
    public_raw = private_key.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    receipt: dict[str, Any] = {
        "schema_version": "r1",
        "key_id": "ed25519-test-key",
        "request_id": request_id,
        "model": model,
        "output_preview": output_text,
        "public_key": base64.urlsafe_b64encode(public_raw).decode("ascii").rstrip("="),
    }
    canonical = canonical_receipt_bytes(receipt)
    sig = private_key.sign(canonical)
    receipt["signature"] = base64.urlsafe_b64encode(sig).decode("ascii").rstrip("=")
    return receipt, private_key, public_raw


def _completion(
    content: str | None,
    *,
    receipt: dict[str, Any] | None = None,
    tool_calls: list[dict[str, Any]] | None = None,
    response_id: str = "chatcmpl_1",
    model: str = DEFAULT_MODEL,
    finish_reason: str = "stop",
) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    body: dict[str, Any] = {
        "id": response_id,
        "model": model,
        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
        "usage": {"prompt_tokens": 12, "completion_tokens": 5, "total_tokens": 17},
    }
    if receipt is not None:
        body["idemcore_receipt"] = receipt
        body["receipt_sha256"] = compute_receipt_sha256(receipt)
    return body


def _tool_call(name: str, args: dict[str, Any], call_id: str) -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args)},
    }


def _chunk(delta: dict[str, Any], finish: str | None = None, **extra: Any) -> dict[str, Any]:
    event: dict[str, Any] = {
        "id": "chatcmpl_s",
        "model": DEFAULT_MODEL,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }
    event.update(extra)
    return event


def _sse(events: list[dict[str, Any]]) -> bytes:
    text = "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"
    return text.encode("utf-8")


class Recorder:
    """Mock transport handler that records request bodies and returns scripted responses."""

    def __init__(self, responses: list[Any]) -> None:
        self.responses = list(responses)
        self.requests: list[dict[str, Any]] = []
        self.headers: list[httpx.Headers] = []
        self.urls: list[str] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.urls.append(str(request.url))
        self.headers.append(request.headers)
        self.requests.append(json.loads(request.content.decode("utf-8")))
        item = self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]
        if callable(item):
            item = item(len(self.requests))
        if isinstance(item, httpx.Response):
            return item
        if isinstance(item, bytes):
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=item)
        return httpx.Response(200, json=item)


def _model(recorder: Recorder, model_id: str = DEFAULT_MODEL, **kwargs: Any) -> IdemcoreModel:
    client = httpx.AsyncClient(transport=httpx.MockTransport(recorder))
    return IdemcoreModel(model_id, api_key=TEST_KEY, http_client=client, **kwargs)


USER: list[dict[str, Any]] = [{"role": "user", "content": [{"text": "Say hello"}]}]


async def _collect(model: IdemcoreModel, messages: Any = None, **kwargs: Any) -> list[Any]:
    return [e async for e in model.stream(messages if messages is not None else USER, **kwargs)]


def _text_of(events: list[Any]) -> str:
    return "".join(
        e["contentBlockDelta"]["delta"]["text"]
        for e in events
        if "contentBlockDelta" in e and "text" in e["contentBlockDelta"]["delta"]
    )


@tool
def multiply(a: int, b: int) -> int:
    """Multiply two whole numbers."""
    return a * b


class City(BaseModel):
    """A city and its country."""

    name: str
    country: str


# ---------------------------------------------------------------------- config
def test_is_strands_model_and_defaults():
    model = IdemcoreModel(api_key=TEST_KEY)
    assert isinstance(model, Model)
    assert model.get_config()["model_id"] == "qwen3-30b-a3b-fp8"
    assert model.get_config()["temperature"] == 0.0
    assert SUPPORTED_MODELS == ("qwen3-30b-a3b-fp8", "qwen3-coder-30b-a3b-fp8", "qwen3-vl-30b-a3b-fp8")
    assert model.base_url == "https://api.idemcore.net/v1"


def test_missing_api_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("IDEMCORE_API_KEY", raising=False)
    with pytest.raises(IdemcoreConfigError):
        IdemcoreModel()


def test_api_key_from_env(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("IDEMCORE_API_KEY", TEST_KEY)
    assert IdemcoreModel().get_config()["model_id"] == DEFAULT_MODEL


def test_empty_base_url_rejected():
    with pytest.raises(IdemcoreConfigError):
        IdemcoreModel(api_key=TEST_KEY, base_url="")


def test_temperature_cannot_be_overridden():
    model = IdemcoreModel(
        api_key=TEST_KEY, temperature=0.9, params={"temperature": 0.7, "top_p": 1}
    )
    model.update_config(temperature=0.5, params={"temperature": 0.3, "top_p": 0.5})
    assert model.get_config()["temperature"] == 0.0
    assert "temperature" not in model.config
    assert "temperature" not in model.config["params"]


@pytest.mark.parametrize("model_id", list(SUPPORTED_MODELS))
async def test_greedy_decoding_enforced_for_each_model(model_id: str):
    recorder = Recorder([_sse([_chunk({"content": "ok"}), _chunk({}, "stop")])])
    model = _model(recorder, model_id, params={"temperature": 0.8})
    await _collect(model)
    body = recorder.requests[0]
    assert body["model"] == model_id
    assert body["temperature"] == 0.0
    assert body["stream"] is True
    assert recorder.urls[0] == "https://api.idemcore.net/v1/chat/completions"
    assert recorder.headers[0]["authorization"] == f"Bearer {TEST_KEY}"


# ---------------------------------------------------------------------- conversion
def test_messages_to_openai_tool_round_trip():
    messages = [
        {"role": "user", "content": [{"text": "What is 19 times 23?"}]},
        {
            "role": "assistant",
            "content": [
                {
                    "toolUse": {
                        "toolUseId": "call_1",
                        "name": "multiply",
                        "input": {"a": 19, "b": 23},
                    }
                }
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "toolResult": {
                        "toolUseId": "call_1",
                        "status": "success",
                        "content": [{"text": "437"}, {"json": {"value": 437}}],
                    }
                }
            ],
        },
    ]
    out = messages_to_openai(messages, system_prompt="You are helpful.")
    assert out[0] == {"role": "system", "content": "You are helpful."}
    assert out[1] == {"role": "user", "content": "What is 19 times 23?"}
    assert out[2]["tool_calls"][0]["function"]["name"] == "multiply"
    assert json.loads(out[2]["tool_calls"][0]["function"]["arguments"]) == {"a": 19, "b": 23}
    assert out[3] == {"role": "tool", "tool_call_id": "call_1", "content": '437\n{"value": 437}'}
    assert len(out) == 4


def test_tools_to_openai():
    specs = [
        {
            "name": "multiply",
            "description": "Multiply",
            "inputSchema": {"json": {"type": "object", "properties": {"a": {"type": "number"}}}},
        }
    ]
    tools = tools_to_openai(specs)  # type: ignore[arg-type]
    assert tools[0]["type"] == "function"
    assert tools[0]["function"]["parameters"]["properties"] == {"a": {"type": "number"}}


# ---------------------------------------------------------------------- streaming
async def test_stream_text_events_and_receipt():
    receipt, _, _ = _make_signed_receipt()
    recorder = Recorder(
        [
            _sse(
                [
                    _chunk({"role": "assistant", "content": ""}),
                    _chunk({"content": "Hel"}),
                    _chunk({"content": "lo"}),
                    _chunk({}, "stop"),
                    {
                        "id": "chatcmpl_s",
                        "choices": [],
                        "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
                        "idemcore_receipt": receipt,
                    },
                ]
            )
        ]
    )
    model = _model(recorder)
    events = await _collect(model, system_prompt="Be brief.")
    assert events[0] == {"messageStart": {"role": "assistant"}}
    assert _text_of(events) == "Hello"
    assert sum("contentBlockStart" in e for e in events) == 1
    assert sum("contentBlockStop" in e for e in events) == 1
    stops = [e["messageStop"]["stopReason"] for e in events if "messageStop" in e]
    assert stops == ["end_turn"]
    meta = [e["metadata"] for e in events if "metadata" in e]
    assert meta[0]["usage"] == {"inputTokens": 3, "outputTokens": 2, "totalTokens": 5}
    assert recorder.requests[0]["messages"][0] == {"role": "system", "content": "Be brief."}
    assert model.last_receipt == receipt
    assert verify_receipt(model.last_receipt).valid


async def test_stream_tool_call_events():
    recorder = Recorder(
        [
            _sse(
                [
                    _chunk(
                        {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_9",
                                    "type": "function",
                                    "function": {"name": "multiply", "arguments": ""},
                                }
                            ]
                        }
                    ),
                    _chunk({"tool_calls": [{"index": 0, "function": {"arguments": '{"a": 19,'}}]}),
                    _chunk({"tool_calls": [{"index": 0, "function": {"arguments": ' "b": 23}'}}]}),
                    _chunk({}, "tool_calls"),
                ]
            )
        ]
    )
    model = _model(recorder)
    events = await _collect(
        model,
        tool_specs=[
            {"name": "multiply", "description": "Multiply", "inputSchema": {"type": "object"}}
        ],
    )
    starts = [
        e["contentBlockStart"]["start"]["toolUse"] for e in events if "contentBlockStart" in e
    ]
    assert starts == [{"name": "multiply", "toolUseId": "call_9"}]
    args = "".join(
        e["contentBlockDelta"]["delta"]["toolUse"]["input"]
        for e in events
        if "contentBlockDelta" in e and "toolUse" in e["contentBlockDelta"]["delta"]
    )
    assert json.loads(args) == {"a": 19, "b": 23}
    assert [e["messageStop"]["stopReason"] for e in events if "messageStop" in e] == ["tool_use"]
    assert recorder.requests[0]["tools"][0]["function"]["name"] == "multiply"


async def test_stream_length_finish_maps_to_max_tokens():
    recorder = Recorder([_sse([_chunk({"content": "cut"}), _chunk({}, "length")])])
    events = await _collect(_model(recorder))
    assert [e["messageStop"]["stopReason"] for e in events if "messageStop" in e] == ["max_tokens"]


async def test_non_streaming_mode_events():
    receipt, _, _ = _make_signed_receipt()
    recorder = Recorder([_completion("Hello there", receipt=receipt)])
    model = _model(recorder, stream=False)
    events = await _collect(model)
    assert recorder.requests[0]["stream"] is False
    assert recorder.requests[0]["temperature"] == 0.0
    assert _text_of(events) == "Hello there"
    assert [e["messageStop"]["stopReason"] for e in events if "messageStop" in e] == ["end_turn"]
    assert model.last_receipt == receipt


async def test_non_streaming_tool_calls():
    recorder = Recorder(
        [
            _completion(
                None,
                tool_calls=[_tool_call("multiply", {"a": 2, "b": 3}, "call_2")],
                finish_reason="tool_calls",
            )
        ]
    )
    events = await _collect(_model(recorder, stream=False))
    starts = [
        e["contentBlockStart"]["start"]["toolUse"] for e in events if "contentBlockStart" in e
    ]
    assert starts == [{"name": "multiply", "toolUseId": "call_2"}]
    assert [e["messageStop"]["stopReason"] for e in events if "messageStop" in e] == ["tool_use"]


async def test_receipt_from_response_header():
    receipt, _, _ = _make_signed_receipt()
    header = base64.urlsafe_b64encode(json.dumps(receipt).encode()).decode()
    response = httpx.Response(
        200,
        headers={"content-type": "text/event-stream", "x-idemcore-receipt": header},
        content=_sse([_chunk({"content": "hi"}), _chunk({}, "stop")]),
    )
    model = _model(Recorder([response]))
    await _collect(model)
    assert model.last_receipt == receipt


# ---------------------------------------------------------------------- errors
async def test_http_error_raises_api_error():
    recorder = Recorder([httpx.Response(401, json={"error": {"message": "bad key"}})])
    with pytest.raises(IdemcoreAPIError) as info:
        await _collect(_model(recorder, stream=False))
    assert info.value.status_code == 401


async def test_stream_http_error_raises_api_error():
    recorder = Recorder([httpx.Response(429, json={"error": {"message": "slow down"}})])
    with pytest.raises(IdemcoreAPIError) as info:
        await _collect(_model(recorder))
    assert info.value.status_code == 429


async def test_stream_error_event_raises():
    recorder = Recorder([_sse([{"error": {"message": "upstream failed"}}])])
    with pytest.raises(IdemcoreAPIError, match="upstream failed"):
        await _collect(_model(recorder))


async def test_non_streaming_missing_choices():
    recorder = Recorder([{"id": "x", "choices": []}])
    with pytest.raises(IdemcoreAPIError, match="choices"):
        await _collect(_model(recorder, stream=False))


async def test_non_streaming_invalid_json():
    recorder = Recorder([httpx.Response(200, content=b"not json")])
    with pytest.raises(IdemcoreAPIError, match="JSON"):
        await _collect(_model(recorder, stream=False))


async def test_sse_parser_skips_comments_and_bad_json():
    async def lines():
        for line in [": keepalive", "data: {bad", "", 'data: {"a": 1}', "", "data: [DONE]", ""]:
            yield line

    assert [e async for e in aiter_sse_events(lines())] == [{"a": 1}]


# ---------------------------------------------------------------------- Agent end-to-end
def _agent_tool_script(streaming: bool) -> list[Any]:
    if streaming:
        turn1 = _sse(
            [
                _chunk(
                    {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "multiply",
                                    "arguments": '{"a": 19, "b": 23}',
                                },
                            }
                        ]
                    }
                ),
                _chunk({}, "tool_calls"),
            ]
        )
        turn2 = _sse([_chunk({"content": "19 times 23 is 437."}), _chunk({}, "stop")])
        return [turn1, turn2]
    return [
        _completion(
            None,
            tool_calls=[_tool_call("multiply", {"a": 19, "b": 23}, "call_1")],
            finish_reason="tool_calls",
        ),
        _completion("19 times 23 is 437."),
    ]


@pytest.mark.parametrize("streaming", [True, False])
def test_agent_with_tool_end_to_end(streaming: bool):
    recorder = Recorder(_agent_tool_script(streaming))
    model = _model(recorder, stream=streaming)
    agent = Agent(model=model, tools=[multiply], callback_handler=None)
    result = agent("What is 19 times 23?")
    assert "437" in str(result)
    assert len(recorder.requests) == 2
    second = recorder.requests[1]["messages"]
    assert any(m["role"] == "tool" and m["tool_call_id"] == "call_1" for m in second)
    assert any(
        m["role"] == "assistant" and m.get("tool_calls", [{}])[0].get("id") == "call_1"
        for m in second
    )
    assert all(r["temperature"] == 0.0 for r in recorder.requests)


def test_agent_records_receipt_per_turn():
    receipt, _, _ = _make_signed_receipt()
    recorder = Recorder([_completion("Hello!", receipt=receipt)])
    model = _model(recorder, stream=False)
    agent = Agent(model=model, callback_handler=None)
    assert "Hello!" in str(agent("Hi"))
    assert model.last_receipt == receipt
    assert len(model.receipts) == 1


def test_agent_streaming_records_receipt():
    receipt, _, _ = _make_signed_receipt()
    recorder = Recorder(
        [_sse([_chunk({"content": "Hello!"}, idemcore_receipt=receipt), _chunk({}, "stop")])]
    )
    model = _model(recorder)
    agent = Agent(model=model, callback_handler=None)
    assert "Hello!" in str(agent("Hi"))
    assert model.last_receipt == receipt


# ---------------------------------------------------------------------- structured output
async def test_structured_output_from_tool_call():
    receipt, _, _ = _make_signed_receipt()
    recorder = Recorder(
        [
            _completion(
                None,
                tool_calls=[_tool_call("City", {"name": "Hanoi", "country": "Vietnam"}, "c1")],
                finish_reason="tool_calls",
                receipt=receipt,
            )
        ]
    )
    model = _model(recorder)
    events = [e async for e in model.structured_output(City, USER)]
    out = events[-1]["output"]
    assert isinstance(out, City) and out.name == "Hanoi"
    body = recorder.requests[0]
    assert body["stream"] is False
    assert body["temperature"] == 0.0
    assert body["tool_choice"] == {"type": "function", "function": {"name": "City"}}
    assert body["tools"][0]["function"]["parameters"]["properties"].keys() >= {"name", "country"}
    assert model.last_receipt == receipt


async def test_structured_output_from_json_text():
    fence = chr(96) * 3
    recorder = Recorder(
        [_completion(fence + 'json\n{"name": "Hue", "country": "Vietnam"}\n' + fence)]
    )
    model = _model(recorder)
    events = [e async for e in model.structured_output(City, USER)]
    assert events[-1]["output"].name == "Hue"


async def test_structured_output_invalid_raises():
    recorder = Recorder([_completion('{"name": "Hue"}')])
    with pytest.raises(IdemcoreStructuredOutputError):
        [e async for e in _model(recorder).structured_output(City, USER)]


async def test_structured_output_not_json_raises():
    recorder = Recorder([_completion("I cannot answer.")])
    with pytest.raises(IdemcoreStructuredOutputError):
        [e async for e in _model(recorder).structured_output(City, USER)]


async def test_structured_output_empty_raises():
    recorder = Recorder([_completion(None)])
    with pytest.raises(IdemcoreStructuredOutputError):
        [e async for e in _model(recorder).structured_output(City, USER)]


def test_agent_structured_output():
    recorder = Recorder(
        [
            _completion(
                None,
                tool_calls=[_tool_call("City", {"name": "Da Nang", "country": "Vietnam"}, "c1")],
                finish_reason="tool_calls",
            )
        ]
    )
    agent = Agent(model=_model(recorder), callback_handler=None)
    city = agent.structured_output(City, "Which city?")
    assert isinstance(city, City) and city.name == "Da Nang"


# ---------------------------------------------------------------------- ledger
def test_ledger_thread_safe_concurrency():
    ledger = ReceiptLedger()
    threads_count, per_thread = 8, 50

    def worker(n: int) -> None:
        for i in range(per_thread):
            ledger.record({"request_id": f"{n}-{i}"})

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(threads_count)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(ledger) == threads_count * per_thread
    assert len(ledger.receipts) == threads_count * per_thread
    assert ledger.last_receipt is not None
    assert ledger.last_receipt_entry is not None
    assert len(ledger.receipt_entries) == threads_count * per_thread
    ledger.clear_receipts()
    assert len(ledger) == 0 and ledger.last_receipt is None


def test_ledger_returns_copies():
    ledger = ReceiptLedger()
    ledger.record({"a": {"b": 1}})
    snapshot = ledger.last_receipt
    assert snapshot is not None
    snapshot["a"]["b"] = 99
    assert ledger.last_receipt == {"a": {"b": 1}}


async def test_model_without_receipt_records_nothing():
    recorder = Recorder([_sse([_chunk({"content": "x"}), _chunk({}, "stop")])])
    model = _model(recorder)
    await _collect(model)
    assert model.last_receipt is None and model.receipts == []


# ---------------------------------------------------------------------- verification
def test_verify_receipt_valid():
    receipt, _, _ = _make_signed_receipt()
    result = verify_receipt(receipt, expected_sha256=compute_receipt_sha256(receipt))
    assert result.valid and result.signature_verified and result.hash_verified
    assert result.reason == "ok"


def test_verify_receipt_tampered_payload():
    receipt, _, _ = _make_signed_receipt()
    tampered = dict(receipt, output_preview="changed")
    result = verify_receipt(tampered)
    assert not result.valid and result.reason == "invalid_signature"


def test_verify_receipt_sha_mismatch():
    receipt, _, _ = _make_signed_receipt()
    result = verify_receipt(receipt, expected_sha256="00" * 32)
    assert not result.valid and result.reason == "sha256_mismatch"


def test_verify_receipt_missing():
    assert verify_receipt(None).reason == "missing_receipt"
    assert verify_receipt({}).reason == "missing_receipt"


def test_verify_receipt_missing_signature():
    receipt, _, _ = _make_signed_receipt()
    unsigned = {k: v for k, v in receipt.items() if k != "signature"}
    assert verify_receipt(unsigned).reason == "missing_signature"


def test_verify_receipt_wrong_key():
    receipt, _, _ = _make_signed_receipt()
    other = Ed25519PrivateKey.generate().public_key()
    assert not verify_receipt(receipt, public_key=other).valid
