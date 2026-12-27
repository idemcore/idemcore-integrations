"""Unit tests for idemcore-adk."""

from __future__ import annotations

import base64
import json
import threading
from typing import Any

import httpx
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from google.adk.agents import LlmAgent
from google.adk.models import BaseLlm, LlmRequest, LlmResponse
from google.adk.runners import InMemoryRunner, RunConfig
from google.genai import types

from idemcore_adk import (
    DEFAULT_MODEL,
    SUPPORTED_MODELS,
    IdemcoreAPIError,
    IdemcoreConfigError,
    IdemcoreLlm,
    ReceiptLedger,
    aiter_sse_events,
    canonical_receipt_bytes,
    compute_receipt_sha256,
    contents_to_messages,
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


def _llm(recorder: Recorder, model: str = DEFAULT_MODEL, **kwargs: Any) -> IdemcoreLlm:
    client = httpx.AsyncClient(transport=httpx.MockTransport(recorder))
    return IdemcoreLlm(model, api_key=TEST_KEY, http_client=client, **kwargs)


def _user_request(text: str = "Say hello", **config: Any) -> LlmRequest:
    return LlmRequest(
        contents=[types.Content(role="user", parts=[types.Part(text=text)])],
        config=types.GenerateContentConfig(**config),
    )


async def _collect(
    llm: IdemcoreLlm, request: LlmRequest, stream: bool = False
) -> list[LlmResponse]:
    return [r async for r in llm.generate_content_async(request, stream=stream)]


def multiply(a: int, b: int) -> int:
    """Multiply two whole numbers.

    Args:
        a: The left operand.
        b: The right operand.
    """
    return a * b


# ---------------------------------------------------------------- configuration
def test_missing_api_key_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("IDEMCORE_API_KEY", raising=False)
    with pytest.raises(IdemcoreConfigError):
        IdemcoreLlm()


def test_empty_base_url_raises() -> None:
    with pytest.raises(IdemcoreConfigError):
        IdemcoreLlm(api_key=TEST_KEY, base_url="")


def test_env_api_key_default_model_and_supported_models(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("IDEMCORE_API_KEY", "ic_test_env_key")
    assert SUPPORTED_MODELS == ("qwen3-30b-a3b-fp8", "qwen3-coder-30b-a3b-fp8", "qwen3-vl-30b-a3b-fp8")
    llm = IdemcoreLlm()
    assert isinstance(llm, BaseLlm)
    assert llm.model == "qwen3-30b-a3b-fp8"
    for model in SUPPORTED_MODELS:
        assert IdemcoreLlm(model).model == model
    assert len(IdemcoreLlm.supported_models()) == 3


def test_repr_does_not_leak_api_key() -> None:
    llm = IdemcoreLlm(api_key="ic_secret_value_not_shown")
    assert "ic_secret_value_not_shown" not in repr(llm)
    assert "ic_secret_value_not_shown" not in str(llm.model_dump())


# ---------------------------------------------------------------- non-streaming
async def test_generate_text_and_receipt_capture() -> None:
    receipt, _, pub_raw = _make_signed_receipt(output_text="Deterministic reply")
    expected_sha = compute_receipt_sha256(receipt)
    rec = Recorder(
        [_completion("Deterministic reply", receipt=receipt, response_id="chatcmpl_123")]
    )
    llm = _llm(rec)

    responses = await _collect(llm, _user_request("Say hello"))

    assert len(responses) == 1
    out = responses[0]
    assert out.content is not None and out.content.role == "model"
    assert [p.text for p in out.content.parts or []] == ["Deterministic reply"]
    assert out.partial is False
    assert out.finish_reason == types.FinishReason.STOP
    assert out.usage_metadata is not None
    assert out.usage_metadata.prompt_token_count == 12
    assert out.usage_metadata.candidates_token_count == 5
    assert out.usage_metadata.total_token_count == 17
    assert rec.urls == ["https://api.idemcore.net/v1/chat/completions"]
    assert rec.headers[0]["authorization"] == f"Bearer {TEST_KEY}"
    body = rec.requests[0]
    assert body["model"] == "qwen3-30b-a3b-fp8"
    assert body["temperature"] == 0.0
    assert body["stream"] is False
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]

    assert llm.last_receipt == receipt
    entry = llm.last_receipt_entry
    assert entry is not None
    assert entry.receipt_sha256 == expected_sha
    assert entry.response_id == "chatcmpl_123"
    assert out.custom_metadata is not None
    assert out.custom_metadata["idemcore"]["receipt"] == receipt
    assert out.custom_metadata["idemcore"]["receipt_sha256"] == expected_sha
    check = verify_receipt(llm.last_receipt, public_key=pub_raw, expected_sha256=expected_sha)
    assert check.valid is True
    assert check.signature_verified is True
    assert check.hash_verified is True


@pytest.mark.parametrize("model", SUPPORTED_MODELS)
async def test_greedy_decoding_enforced_for_every_model(model: str) -> None:
    rec = Recorder([_completion("ok", model=model)])
    llm = _llm(rec, model, temperature=0.9)
    request = _user_request(temperature=0.8)
    await _collect(llm, request)
    assert rec.requests[0]["temperature"] == 0.0
    assert rec.requests[0]["model"] == model


async def test_request_config_passthrough_and_system_instruction() -> None:
    rec = Recorder([_completion("ok")])
    llm = _llm(rec)
    request = _user_request(
        system_instruction="You are concise.", max_output_tokens=64, stop_sequences=["END"]
    )
    request.contents.append(types.Content(role="model", parts=[types.Part(text="Earlier answer")]))
    request.contents.append(types.Content(role="user", parts=[types.Part(text="Follow up")]))
    await _collect(llm, request)
    body = rec.requests[0]
    assert body["messages"] == [
        {"role": "system", "content": "You are concise."},
        {"role": "user", "content": "Say hello"},
        {"role": "assistant", "content": "Earlier answer"},
        {"role": "user", "content": "Follow up"},
    ]
    assert body["max_tokens"] == 64
    assert body["stop"] == ["END"]


async def test_receipt_from_response_header() -> None:
    receipt, _, pub_raw = _make_signed_receipt(request_id="req_hdr")
    encoded = base64.urlsafe_b64encode(json.dumps(receipt).encode()).decode().rstrip("=")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_completion("hdr"), headers={"x-idemcore-receipt": encoded})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    llm = IdemcoreLlm(api_key=TEST_KEY, http_client=client)
    await _collect(llm, _user_request())
    assert llm.last_receipt == receipt
    assert verify_receipt(llm.last_receipt, public_key=pub_raw).valid is True


async def test_response_without_receipt_records_nothing() -> None:
    rec = Recorder([_completion("no receipt")])
    llm = _llm(rec)
    out = (await _collect(llm, _user_request()))[0]
    assert llm.last_receipt is None
    assert llm.receipts == []
    assert out.custom_metadata is None


async def test_custom_base_url() -> None:
    rec = Recorder([_completion("x")])
    llm = _llm(rec, base_url="https://api.idemcore.net/v1/")
    await _collect(llm, _user_request())
    assert rec.urls == ["https://api.idemcore.net/v1/chat/completions"]


# ---------------------------------------------------------------- tool calling
def test_tools_to_openai_converts_declarations() -> None:
    tool = types.Tool(
        function_declarations=[
            types.FunctionDeclaration(
                name="multiply",
                description="Multiply two whole numbers.",
                parameters=types.Schema(
                    type="OBJECT",
                    properties={
                        "a": types.Schema(type="INT" + "EGER"),
                        "b": types.Schema(type="INT" + "EGER"),
                    },
                    required=["a", "b"],
                ),
            ),
            types.FunctionDeclaration(
                name="noop",
                parameters_json_schema={"type": "object", "properties": {}},
            ),
            types.FunctionDeclaration(name="bare"),
        ]
    )
    converted = tools_to_openai([tool])
    assert [c["function"]["name"] for c in converted] == ["multiply", "noop", "bare"]
    params = converted[0]["function"]["parameters"]
    assert params["type"] == "object"
    assert params["properties"]["a"]["type"] == ("INT" + "EGER").lower()
    assert params["required"] == ["a", "b"]
    assert converted[2]["function"]["parameters"] == {"type": "object", "properties": {}}


def test_contents_to_messages_function_call_round_trip() -> None:
    request = LlmRequest(
        contents=[
            types.Content(role="user", parts=[types.Part(text="6 times 7?")]),
            types.Content(
                role="model",
                parts=[
                    types.Part(
                        function_call=types.FunctionCall(
                            id="call_mul", name="multiply", args={"a": 6, "b": 7}
                        )
                    )
                ],
            ),
            types.Content(
                role="user",
                parts=[
                    types.Part(
                        function_response=types.FunctionResponse(
                            id="call_mul", name="multiply", response={"result": 42}
                        )
                    )
                ],
            ),
        ]
    )
    messages = contents_to_messages(request)
    assert messages[0] == {"role": "user", "content": "6 times 7?"}
    assert messages[1]["role"] == "assistant"
    assert messages[1]["tool_calls"] == [
        {
            "id": "call_mul",
            "type": "function",
            "function": {"name": "multiply", "arguments": json.dumps({"a": 6, "b": 7})},
        }
    ]
    assert messages[2] == {
        "role": "tool",
        "tool_call_id": "call_mul",
        "content": json.dumps({"result": 42}),
    }


async def test_generate_tool_declarations_and_function_calls() -> None:
    receipt, _, _ = _make_signed_receipt(request_id="req_tool")
    rec = Recorder(
        [
            _completion(
                None,
                tool_calls=[_tool_call("multiply", {"a": 6, "b": 7}, "call_mul")],
                receipt=receipt,
                finish_reason="tool_calls",
            )
        ]
    )
    llm = _llm(rec)
    request = _user_request(
        "What is 6 times 7?",
        tools=[
            types.Tool(
                function_declarations=[
                    types.FunctionDeclaration(
                        name="multiply",
                        parameters=types.Schema(
                            type="OBJECT", properties={"a": types.Schema(type="INT" + "EGER")}
                        ),
                    )
                ]
            )
        ],
    )
    out = (await _collect(llm, request))[0]
    assert rec.requests[0]["tools"][0]["function"]["name"] == "multiply"
    calls = out.get_function_calls()
    assert len(calls) == 1
    assert calls[0].name == "multiply"
    assert calls[0].args == {"a": 6, "b": 7}
    assert calls[0].id == "call_mul"
    assert llm.last_receipt == receipt


# ---------------------------------------------------------------- streaming
async def test_stream_sse_text_and_receipt() -> None:
    receipt, _, pub_raw = _make_signed_receipt(request_id="req_stream")
    events = [
        {"id": "chatcmpl_s", "model": DEFAULT_MODEL, "choices": [{"delta": {"content": "Hello"}}]},
        {"id": "chatcmpl_s", "choices": [{"delta": {"content": ", world"}}]},
        {
            "id": "chatcmpl_s",
            "choices": [{"delta": {}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
            "idemcore_receipt": receipt,
        },
    ]
    rec = Recorder([_sse(events)])
    llm = _llm(rec)
    responses = await _collect(llm, _user_request(), stream=True)

    assert rec.requests[0]["stream"] is True
    assert rec.requests[0]["temperature"] == 0.0
    assert rec.headers[0]["accept"] == "text/event-stream"
    partials = [r for r in responses if r.partial]
    assert [p.content.parts[0].text for p in partials if p.content and p.content.parts] == [
        "Hello",
        ", world",
    ]
    final = responses[-1]
    assert final.partial is False
    assert final.content is not None and final.content.parts is not None
    assert "".join(p.text or "" for p in final.content.parts) == "Hello, world"
    assert final.finish_reason == types.FinishReason.STOP
    assert final.usage_metadata is not None and final.usage_metadata.total_token_count == 5
    assert llm.last_receipt == receipt
    assert final.custom_metadata is not None
    assert final.custom_metadata["idemcore"]["receipt"] == receipt
    assert verify_receipt(llm.last_receipt, public_key=pub_raw).valid is True


async def test_stream_tool_call_deltas() -> None:
    events = [
        {
            "id": "chatcmpl_t",
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_mul",
                                "type": "function",
                                "function": {"name": "multiply", "arguments": '{"a": 6,'},
                            }
                        ]
                    }
                }
            ],
        },
        {
            "id": "chatcmpl_t",
            "choices": [
                {"delta": {"tool_calls": [{"index": 0, "function": {"arguments": ' "b": 7}'}}]}}
            ],
        },
        {"id": "chatcmpl_t", "choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
    ]
    rec = Recorder([_sse(events)])
    llm = _llm(rec)
    responses = await _collect(llm, _user_request("6 times 7?"), stream=True)
    final = responses[-1]
    assert final.partial is False
    calls = final.get_function_calls()
    assert len(calls) == 1
    assert calls[0].name == "multiply"
    assert calls[0].args == {"a": 6, "b": 7}
    assert calls[0].id == "call_mul"


async def test_aiter_sse_events_handles_comments_and_done() -> None:
    async def lines():
        for line in [": ping", 'data: {"a": 1}', "", "data: [DONE]", "", 'data: {"a": 2}', ""]:
            yield line

    events = [e async for e in aiter_sse_events(lines())]
    assert events == [{"a": 1}]


async def test_stream_http_error_raises() -> None:
    rec = Recorder([httpx.Response(503, json={"error": {"message": "busy"}})])
    llm = _llm(rec)
    with pytest.raises(IdemcoreAPIError) as exc:
        await _collect(llm, _user_request(), stream=True)
    assert exc.value.status_code == 503


async def test_stream_error_event_raises() -> None:
    rec = Recorder([_sse([{"error": {"message": "upstream failed"}}])])
    llm = _llm(rec)
    with pytest.raises(IdemcoreAPIError, match="upstream failed"):
        await _collect(llm, _user_request(), stream=True)


# ---------------------------------------------------------------- ADK runner end-to-end
async def _run_agent(llm: IdemcoreLlm, prompt: str, *, streaming: bool = False) -> list[Any]:
    agent = LlmAgent(
        name="calc_agent", model=llm, instruction="Use tools when helpful.", tools=[multiply]
    )
    runner = InMemoryRunner(agent=agent, app_name="idemcore_adk_test")
    session = await runner.session_service.create_session(
        app_name="idemcore_adk_test", user_id="u1"
    )
    run_config = None
    if streaming:
        from google.adk.agents.run_config import StreamingMode

        run_config = RunConfig(streaming_mode=StreamingMode.SSE)
    events = []
    async for event in runner.run_async(
        user_id="u1",
        session_id=session.id,
        new_message=types.Content(role="user", parts=[types.Part(text=prompt)]),
        run_config=run_config,
    ):
        events.append(event)
    await runner.close()
    return events


def _final_text(events: list[Any]) -> str:
    texts = []
    for event in events:
        if event.is_final_response() and event.content and event.content.parts:
            texts.append("".join(p.text or "" for p in event.content.parts))
    return "".join(texts)


async def test_llm_agent_runner_tool_calling_end_to_end() -> None:
    r1, _, _ = _make_signed_receipt(request_id="req_adk_1")
    r2, _, pub_raw = _make_signed_receipt(request_id="req_adk_2")
    rec = Recorder(
        [
            _completion(
                None,
                tool_calls=[_tool_call("multiply", {"a": 6, "b": 7}, "call_mul")],
                receipt=r1,
                finish_reason="tool_calls",
            ),
            _completion("42", receipt=r2),
        ]
    )
    llm = _llm(rec)
    events = await _run_agent(llm, "What is 6 times 7?")
    assert _final_text(events) == "42"
    assert len(rec.requests) == 2
    assert {t["function"]["name"] for t in rec.requests[0]["tools"]} == {"multiply"}
    second = rec.requests[1]["messages"]
    assert any(m["role"] == "assistant" and m.get("tool_calls") for m in second)
    tool_msgs = [m for m in second if m["role"] == "tool"]
    assert tool_msgs and tool_msgs[0]["tool_call_id"] == "call_mul"
    assert "42" in tool_msgs[0]["content"]
    assert all(r["temperature"] == 0.0 for r in rec.requests)
    assert [r["request_id"] for r in llm.receipts] == ["req_adk_1", "req_adk_2"]
    assert verify_receipt(llm.last_receipt, public_key=pub_raw).valid is True


async def test_llm_agent_runner_streaming_end_to_end() -> None:
    receipt, _, _ = _make_signed_receipt(request_id="req_adk_stream")
    events_sse = [
        {"id": "s1", "model": DEFAULT_MODEL, "choices": [{"delta": {"content": "Hello"}}]},
        {"id": "s1", "choices": [{"delta": {"content": " there"}}]},
        {
            "id": "s1",
            "choices": [{"delta": {}, "finish_reason": "stop"}],
            "idemcore_receipt": receipt,
        },
    ]
    rec = Recorder([_sse(events_sse)])
    llm = _llm(rec)
    events = await _run_agent(llm, "Say hello", streaming=True)
    assert rec.requests[0]["stream"] is True
    assert "Hello there" in _final_text(events)
    assert llm.last_receipt == receipt


# ---------------------------------------------------------------- ledger
async def test_ledger_clear_receipts() -> None:
    receipt, _, _ = _make_signed_receipt()
    rec = Recorder([_completion("x", receipt=receipt)])
    llm = _llm(rec)
    await _collect(llm, _user_request("a"))
    await _collect(llm, _user_request("b"))
    assert len(llm.receipts) == 2
    assert len(llm.receipt_entries) == 2
    llm.clear_receipts()
    assert llm.receipts == []
    assert llm.last_receipt is None
    assert llm.last_receipt_entry is None


def test_ledger_thread_safety() -> None:
    ledger = ReceiptLedger()
    threads_count = 8
    per_thread = 200

    def worker(tid: int) -> None:
        for i in range(per_thread):
            ledger.record({"thread": tid, "i": i})

    threads = [threading.Thread(target=worker, args=(t,)) for t in range(threads_count)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(ledger) == threads_count * per_thread
    assert len(ledger.receipts) == threads_count * per_thread


def test_ledger_returns_copies() -> None:
    ledger = ReceiptLedger()
    ledger.record({"a": 1})
    snapshot = ledger.last_receipt
    assert snapshot is not None
    snapshot["a"] = 99
    assert ledger.last_receipt == {"a": 1}


# ---------------------------------------------------------------- verification
def test_verify_receipt_valid() -> None:
    receipt, _, pub_raw = _make_signed_receipt()
    result = verify_receipt(
        receipt, public_key=pub_raw, expected_sha256=compute_receipt_sha256(receipt)
    )
    assert result.valid is True and result.reason == "ok"
    embedded = verify_receipt(receipt)
    assert embedded.valid is True


def test_verify_receipt_tampered_payload() -> None:
    receipt, _, pub_raw = _make_signed_receipt()
    tampered = dict(receipt)
    tampered["output_preview"] = "changed"
    result = verify_receipt(tampered, public_key=pub_raw)
    assert result.valid is False
    assert result.reason == "invalid_signature"


def test_verify_receipt_sha256_mismatch() -> None:
    receipt, _, pub_raw = _make_signed_receipt()
    result = verify_receipt(receipt, public_key=pub_raw, expected_sha256="00" * 32)
    assert result.valid is False
    assert result.reason == "sha256_mismatch"


def test_verify_receipt_wrong_key() -> None:
    receipt, _, _ = _make_signed_receipt()
    _, _, other_pub = _make_signed_receipt()
    result = verify_receipt(receipt, public_key=other_pub)
    assert result.valid is False
    assert result.reason == "invalid_signature"


def test_verify_receipt_missing() -> None:
    assert verify_receipt(None).reason == "missing_receipt"
    assert verify_receipt({}).valid is False
    receipt, _, pub_raw = _make_signed_receipt()
    unsigned = {k: v for k, v in receipt.items() if k != "signature"}
    result = verify_receipt(unsigned, public_key=pub_raw)
    assert result.valid is False
    assert result.reason == "missing_signature"


# ---------------------------------------------------------------- errors
@pytest.mark.parametrize("status", [400, 401, 429, 500, 503])
async def test_http_errors_raise(status: int) -> None:
    rec = Recorder([httpx.Response(status, json={"error": {"message": "bad"}})])
    llm = _llm(rec)
    with pytest.raises(IdemcoreAPIError) as exc:
        await _collect(llm, _user_request())
    assert exc.value.status_code == status
    assert llm.receipts == []


async def test_response_without_choices_raises() -> None:
    rec = Recorder([{"id": "x", "choices": []}])
    llm = _llm(rec)
    with pytest.raises(IdemcoreAPIError):
        await _collect(llm, _user_request())


async def test_invalid_json_response_raises() -> None:
    rec = Recorder([httpx.Response(200, content=b"not json")])
    llm = _llm(rec)
    with pytest.raises(IdemcoreAPIError):
        await _collect(llm, _user_request())
