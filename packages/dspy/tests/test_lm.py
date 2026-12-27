# SPDX-License-Identifier: Apache-2.0
"""Unit tests for IdemcoreLM (DSPy BaseLM wrapper)."""

from __future__ import annotations

import base64
import concurrent.futures
import json
from typing import Any

import dspy
import dspy.lm15 as lm15
import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from idemcore_dspy import (
    DEFAULT_API_BASE_URL,
    DEFAULT_MODEL,
    LIVE_MODELS,
    IdemcoreAPIError,
    IdemcoreLM,
    canonical_json_bytes,
    compute_receipt_sha256,
    verify_receipt,
)


def _signed_receipt(
    receipt_id: str = "rcpt_dspy_001",
    model: str = DEFAULT_MODEL,
) -> tuple[dict[str, Any], str, str]:
    private_key = Ed25519PrivateKey.generate()
    pub_pem = (
        private_key.public_key()
        .public_bytes(Encoding.PEM, PublicFormat.SubjectPublicKeyInfo)
        .decode("ascii")
    )
    payload: dict[str, Any] = {
        "receipt_id": receipt_id,
        "model": model,
        "key_id": "idemcore-test-k1",
        "output_sha256": "a" * 64,
    }
    sig = base64.b64encode(private_key.sign(canonical_json_bytes(payload))).decode("ascii")
    signed = {**payload, "signature": sig}
    digest = compute_receipt_sha256(signed)
    return signed, digest, pub_pem


def _chat_completion_body(
    content: str,
    *,
    model: str = DEFAULT_MODEL,
    receipt: dict[str, Any] | None = None,
    receipt_sha256: str | None = None,
    response_id: str = "chatcmpl-dspy-1",
    tool_calls: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    body: dict[str, Any] = {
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
        body["idemcore_receipt"] = receipt
    if receipt_sha256 is not None:
        body["idemcore_receipt_sha256"] = receipt_sha256
    return body


def test_defaults_and_live_models() -> None:
    assert DEFAULT_API_BASE_URL == "https://api.idemcore.net/v1"
    assert DEFAULT_MODEL == "qwen3-30b-a3b-fp8"
    assert set(LIVE_MODELS) == {
        "qwen3-30b-a3b-fp8",
        "qwen3-coder-30b-a3b-fp8",
        "qwen3-vl-30b-a3b-fp8",
    }
    for model_id in LIVE_MODELS:
        lm = IdemcoreLM(model=model_id, api_key="ic_test_key")
        assert isinstance(lm, dspy.BaseLM)
        assert lm.model == model_id
        assert lm.kwargs["temperature"] == 0.0


def test_greedy_decoding_enforced() -> None:
    with pytest.raises(ValueError, match="temperature=0.0"):
        IdemcoreLM(api_key="ic_test_key", temperature=0.7)

    lm = IdemcoreLM(api_key="ic_test_key")
    with pytest.raises(ValueError, match="temperature=0.0"):
        lm.copy(temperature=0.5)

    copied = lm.copy(max_tokens=128)
    assert copied.kwargs["temperature"] == 0.0
    assert copied.kwargs["max_tokens"] == 128

    with pytest.raises(ValueError, match="temperature=0.0"):
        lm.forward(prompt="hi", temperature=0.3)


def test_dspy_predict_end_to_end_with_signed_receipt() -> None:
    receipt, digest, pub_pem = _signed_receipt("rcpt_predict_01")
    captured_requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url == httpx.URL("https://api.idemcore.net/v1/chat/completions")
        assert request.headers["Authorization"] == "Bearer ic_test_predict"
        body = json.loads(request.content.decode("utf-8"))
        captured_requests.append(body)
        return httpx.Response(
            200,
            json=_chat_completion_body(
                "<answer>Paris</answer>",
                receipt=receipt,
                receipt_sha256=digest,
                response_id="chatcmpl-predict-1",
            ),
            headers={"X-Idemcore-Receipt-Id": "rcpt_predict_01"},
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    lm = IdemcoreLM(
        model="qwen3-30b-a3b-fp8",
        api_key="ic_test_predict",
        http_client=client,
    )

    with dspy.context(lm=lm):
        predictor = dspy.Predict("question -> answer")
        pred = predictor(question="What is the capital of France?")

    assert pred.answer == "Paris"
    assert len(captured_requests) == 1
    assert captured_requests[0]["model"] == "qwen3-30b-a3b-fp8"
    assert captured_requests[0]["temperature"] == 0.0
    assert lm.last_receipt == receipt
    assert lm.last_receipt_entry is not None
    assert lm.last_receipt_entry.receipt_sha256 == digest
    assert lm.last_receipt_entry.receipt_id == "rcpt_predict_01"

    verification = verify_receipt(
        lm.last_receipt,
        public_key=pub_pem,
        expected_sha256=lm.last_receipt_entry.receipt_sha256,
    )
    assert verification.ok is True


def test_direct_call_and_forward_helpers() -> None:
    receipt, digest, _ = _signed_receipt("rcpt_fwd_01", model="qwen3-vl-30b-a3b-fp8")
    seen_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_payloads.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json=_chat_completion_body(
                "Hello from Idemcore",
                model="qwen3-vl-30b-a3b-fp8",
                receipt=receipt,
                receipt_sha256=digest,
            ),
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with IdemcoreLM(model="qwen3-vl-30b-a3b-fp8", api_key="ic_key", http_client=client) as lm:
        outputs = lm("Say hello")
        assert outputs == ["Hello from Idemcore"]

        resp = lm.forward(
            messages=[
                {"role": "system", "content": "Be concise."},
                {"role": "user", "content": "Say hello"},
            ],
            max_tokens=32,
        )
        assert isinstance(resp, lm15.Response)
        assert resp.text == "Hello from Idemcore"
        assert len(lm.receipts) == 2

        with pytest.raises(ValueError, match="Either prompt or messages"):
            lm.forward()

    assert seen_payloads[1]["messages"][0] == {"role": "system", "content": "Be concise."}
    assert seen_payloads[1]["max_tokens"] == 32
    assert seen_payloads[1]["temperature"] == 0.0


@pytest.mark.asyncio
async def test_async_acall_and_aforward() -> None:
    receipt, digest, pub_pem = _signed_receipt("rcpt_async_01", model="qwen3-coder-30b-a3b-fp8")

    async def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        assert payload["temperature"] == 0.0
        assert payload["model"] == "qwen3-coder-30b-a3b-fp8"
        return httpx.Response(
            200,
            json=_chat_completion_body(
                "Async reply",
                model="qwen3-coder-30b-a3b-fp8",
                receipt=receipt,
                receipt_sha256=digest,
                response_id="chatcmpl-async-1",
            ),
        )

    async_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    async with IdemcoreLM(
        model="qwen3-coder-30b-a3b-fp8",
        api_key="ic_async_key",
        async_http_client=async_client,
    ) as lm:
        outputs = await lm.acall("Hello async")
        assert outputs == ["Async reply"]

        resp = await lm.aforward(prompt="Hello async again")
        assert resp.text == "Async reply"
        assert len(lm.receipts) == 2
        assert verify_receipt(lm.last_receipt, public_key=pub_pem).ok

        with pytest.raises(ValueError, match="temperature=0.0"):
            await lm.aforward(prompt="bad", temperature=0.9)


def test_sync_streaming_captures_receipt() -> None:
    receipt, digest, pub_pem = _signed_receipt("rcpt_stream_sync")
    sse_lines = [
        "data: "
        + json.dumps(
            {
                "id": "chatcmpl-stream-1",
                "model": DEFAULT_MODEL,
                "choices": [{"index": 0, "delta": {"content": "Hello "}, "finish_reason": None}],
            }
        ),
        "",
        "data: "
        + json.dumps(
            {
                "id": "chatcmpl-stream-1",
                "model": DEFAULT_MODEL,
                "choices": [{"index": 0, "delta": {"content": "DSPy!"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 2},
                "idemcore_receipt": receipt,
                "idemcore_receipt_sha256": digest,
            }
        ),
        "",
        "data: [DONE]",
        "",
    ]
    sse_body = "\n".join(sse_lines).encode("utf-8")

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        assert payload["stream"] is True
        assert payload["temperature"] == 0.0
        return httpx.Response(
            200,
            content=sse_body,
            headers={"Content-Type": "text/event-stream"},
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    lm = IdemcoreLM(api_key="ic_stream_key", http_client=client)
    req = lm15.Request(
        model=DEFAULT_MODEL,
        messages=(lm15.Message(role="user", parts=(lm15.TextPart(text="Stream please"),)),),
        config=lm15.Config(temperature=0.0),
    )

    events = list(lm.engine.stream(req))
    assert isinstance(events[0], lm15.StreamStartEvent)
    deltas = [
        ev.delta.text
        for ev in events
        if isinstance(ev, lm15.StreamDeltaEvent) and isinstance(ev.delta, lm15.TextDelta)
    ]
    assert "".join(deltas) == "Hello DSPy!"
    assert isinstance(events[-1], lm15.StreamEndEvent)
    assert events[-1].finish_reason == "stop"
    assert lm.last_receipt == receipt
    assert verify_receipt(lm.last_receipt, public_key=pub_pem, expected_sha256=digest).ok


@pytest.mark.asyncio
async def test_async_streaming_captures_receipt() -> None:
    receipt, digest, pub_pem = _signed_receipt("rcpt_stream_async")
    sse_body = (
        "data: "
        + json.dumps(
            {
                "id": "chatcmpl-astream-1",
                "model": DEFAULT_MODEL,
                "choices": [{"index": 0, "delta": {"content": "Async "}, "finish_reason": None}],
            }
        )
        + "\n\n"
        + "data: "
        + json.dumps(
            {
                "id": "chatcmpl-astream-1",
                "model": DEFAULT_MODEL,
                "choices": [{"index": 0, "delta": {"content": "stream"}, "finish_reason": "stop"}],
                "idemcore_receipt": receipt,
                "idemcore_receipt_sha256": digest,
            }
        )
        + "\n\n"
        + "data: [DONE]\n\n"
    ).encode("utf-8")

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=sse_body,
            headers={"Content-Type": "text/event-stream"},
        )

    async_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    lm = IdemcoreLM(api_key="ic_astream_key", async_http_client=async_client)
    req = lm15.Request(
        model=DEFAULT_MODEL,
        messages=(lm15.Message(role="user", parts=(lm15.TextPart(text="Stream"),)),),
        config=lm15.Config(temperature=0.0),
    )

    events = [ev async for ev in lm.async_engine.stream(req)]
    deltas = [
        ev.delta.text
        for ev in events
        if isinstance(ev, lm15.StreamDeltaEvent) and isinstance(ev.delta, lm15.TextDelta)
    ]
    assert "".join(deltas) == "Async stream"
    assert lm.last_receipt == receipt
    assert verify_receipt(lm.last_receipt, public_key=pub_pem, expected_sha256=digest).ok


def test_tool_call_passthrough() -> None:
    receipt, digest, _ = _signed_receipt("rcpt_tool_01")
    seen_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_payloads.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json=_chat_completion_body(
                "",
                receipt=receipt,
                receipt_sha256=digest,
                tool_calls=[
                    {
                        "id": "call_weather_1",
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": json.dumps({"city": "Hanoi"}),
                        },
                    }
                ],
            ),
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    lm = IdemcoreLM(api_key="ic_tool_key", http_client=client)
    tool = lm15.FunctionTool(
        name="get_weather",
        description="Look up current weather.",
        parameters={
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    )
    req = lm15.Request(
        model=DEFAULT_MODEL,
        messages=(
            lm15.Message(role="user", parts=(lm15.TextPart(text="Weather in Hanoi?"),)),
            lm15.Message(
                role="assistant",
                parts=(lm15.ToolCallPart(id="call_0", name="get_weather", input={"city": "Hue"}),),
            ),
            lm15.Message(
                role="tool",
                parts=(
                    lm15.ToolResultPart(
                        id="call_0",
                        name="get_weather",
                        content=(lm15.TextPart(text="Sunny"),),
                    ),
                ),
            ),
        ),
        tools=(tool,),
        config=lm15.Config(temperature=0.0),
    )

    resp = lm(req)
    assert isinstance(resp, lm15.Response)
    tool_parts = [p for p in resp.message.parts if isinstance(p, lm15.ToolCallPart)]
    assert len(tool_parts) == 1
    assert tool_parts[0].name == "get_weather"
    assert tool_parts[0].input == {"city": "Hanoi"}
    assert seen_payloads[0]["tools"][0]["function"]["name"] == "get_weather"
    assert seen_payloads[0]["messages"][2]["role"] == "tool"
    assert seen_payloads[0]["messages"][2]["tool_call_id"] == "call_0"


def test_error_handling_and_dump_state(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("IDEMCORE_API_KEY", raising=False)
    lm_no_key = IdemcoreLM()
    with pytest.raises(IdemcoreAPIError, match="Missing Idemcore API key"):
        lm_no_key.forward(prompt="hi")

    def error_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": {"message": "Invalid API key"}})

    client_401 = httpx.Client(transport=httpx.MockTransport(error_handler))
    lm_401 = IdemcoreLM(api_key="ic_bad", http_client=client_401)
    with pytest.raises(IdemcoreAPIError) as exc_info:
        lm_401.forward(prompt="hi")
    assert exc_info.value.status_code == 401
    assert "Invalid API key" in str(exc_info.value)

    def bad_json_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"not-json")

    client_bad = httpx.Client(transport=httpx.MockTransport(bad_json_handler))
    lm_bad = IdemcoreLM(api_key="ic_key", http_client=client_bad)
    with pytest.raises(IdemcoreAPIError, match="Invalid JSON"):
        lm_bad.forward(prompt="hi")

    state = lm_401.dump_state()
    assert "api_key" not in state
    assert state["model"] == DEFAULT_MODEL
    assert state["temperature"] == 0.0


def test_thread_safe_receipt_ledger() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        prompt_text = payload["messages"][-1]["content"]
        receipt = {"receipt_id": f"rcpt_{prompt_text}", "model": DEFAULT_MODEL}
        return httpx.Response(
            200,
            json=_chat_completion_body(
                f"ack:{prompt_text}",
                receipt=receipt,
                receipt_sha256=compute_receipt_sha256(receipt),
                response_id=f"resp_{prompt_text}",
            ),
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    lm = IdemcoreLM(api_key="ic_thread_key", http_client=client)

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(lm.forward, f"turn-{i}") for i in range(8)]
        responses = [f.result() for f in futures]

    assert len(responses) == 8
    assert len(lm.receipts) == 8
    assert len(lm.receipt_entries) == 8
    recorded_ids = {r["receipt_id"] for r in lm.receipts}
    assert recorded_ids == {f"rcpt_turn-{i}" for i in range(8)}

    lm.clear_receipts()
    assert lm.receipts == []
    assert lm.last_receipt is None
