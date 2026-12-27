"""Unit tests for idemcore-smolagents."""

from __future__ import annotations

import base64
import json
import threading
from typing import Any

import httpx
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from smolagents import (
    ChatMessage,
    CodeAgent,
    Model,
    ToolCallingAgent,
    agglomerate_stream_deltas,
    tool,
)
from smolagents.monitoring import LogLevel

from idemcore_smolagents import (
    DEFAULT_MODEL,
    SUPPORTED_MODELS,
    IdemcoreAPIError,
    IdemcoreConfigError,
    IdemcoreModel,
    ReceiptLedger,
    canonical_receipt_bytes,
    compute_receipt_sha256,
    iter_sse_events,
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
    client = httpx.Client(transport=httpx.MockTransport(recorder))
    return IdemcoreModel(model_id, api_key=TEST_KEY, http_client=client, **kwargs)


@tool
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
        IdemcoreModel()


def test_env_api_key_default_model_and_supported_models(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("IDEMCORE_API_KEY", "ic_test_env_key")
    assert SUPPORTED_MODELS == ("qwen3-30b-a3b-fp8", "qwen3-coder-30b-a3b-fp8", "qwen3-vl-30b-a3b-fp8")
    model = IdemcoreModel()
    assert isinstance(model, Model)
    assert model.model_id == "qwen3-30b-a3b-fp8"
    for model_id in SUPPORTED_MODELS:
        assert IdemcoreModel(model_id).model_id == model_id


def test_repr_does_not_leak_api_key() -> None:
    model = IdemcoreModel(api_key="ic_secret_value_not_shown")
    assert "ic_secret_value_not_shown" not in repr(model)


# ---------------------------------------------------------------- generate
def test_generate_text_and_receipt_capture() -> None:
    receipt, _, pub_raw = _make_signed_receipt(output_text="Deterministic reply")
    expected_sha = compute_receipt_sha256(receipt)
    rec = Recorder(
        [_completion("Deterministic reply", receipt=receipt, response_id="chatcmpl_123")]
    )
    model = _model(rec)

    out = model.generate([ChatMessage(role="user", content="Say hello")])

    assert isinstance(out, ChatMessage)
    assert out.content == "Deterministic reply"
    assert out.tool_calls is None
    assert out.token_usage is not None
    assert out.token_usage.input_tokens == 12
    assert out.token_usage.output_tokens == 5
    assert rec.urls == ["https://api.idemcore.net/v1/chat/completions"]
    assert rec.headers[0]["authorization"] == f"Bearer {TEST_KEY}"
    body = rec.requests[0]
    assert body["model"] == "qwen3-30b-a3b-fp8"
    assert body["temperature"] == 0.0
    assert body["stream"] is False
    assert body["messages"][-1]["role"] == "user"

    assert model.last_receipt == receipt
    entry = model.last_receipt_entry
    assert entry is not None
    assert entry.receipt_sha256 == expected_sha
    assert entry.response_id == "chatcmpl_123"
    assert out.raw["idemcore_receipt"] == receipt
    check = verify_receipt(model.last_receipt, public_key=pub_raw, expected_sha256=expected_sha)
    assert check.valid is True
    assert check.signature_verified is True
    assert check.hash_verified is True


def test_call_delegates_to_generate_and_enforces_greedy_decoding() -> None:
    rec = Recorder([_completion("ok")])
    model = _model(rec, "qwen3-vl-30b-a3b-fp8", temperature=0.9)
    out = model([{"role": "user", "content": "hi"}], temperature=0.7)
    assert out.content == "ok"
    assert rec.requests[0]["temperature"] == 0.0
    assert rec.requests[0]["model"] == "qwen3-vl-30b-a3b-fp8"


def test_generate_passes_stop_sequences() -> None:
    rec = Recorder([_completion("plan text")])
    model = _model(rec)
    model.generate([{"role": "user", "content": "plan"}], stop_sequences=["<end_plan>"])
    assert rec.requests[0]["stop"] == ["<end_plan>"]


def test_generate_tool_definitions_and_tool_calls() -> None:
    receipt, _, _ = _make_signed_receipt(request_id="req_tc")
    rec = Recorder(
        [
            _completion(
                None,
                receipt=receipt,
                finish_reason="tool_calls",
                tool_calls=[
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "multiply", "arguments": '{"a": 6, "b": 7}'},
                    }
                ],
            )
        ]
    )
    model = _model(rec)
    out = model.generate([{"role": "user", "content": "6*7"}], tools_to_call_from=[multiply])
    assert rec.requests[0]["tools"][0]["function"]["name"] == "multiply"
    assert out.tool_calls is not None and len(out.tool_calls) == 1
    assert out.tool_calls[0].function.name == "multiply"
    assert json.loads(out.tool_calls[0].function.arguments) == {"a": 6, "b": 7}
    assert out.tool_calls[0].id == "call_1"
    parsed = model.parse_tool_calls(out)
    assert parsed.tool_calls[0].function.arguments == {"a": 6, "b": 7}


def test_receipt_from_response_header() -> None:
    receipt, _, pub_raw = _make_signed_receipt(request_id="req_hdr")
    encoded = base64.urlsafe_b64encode(json.dumps(receipt).encode()).decode().rstrip("=")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_completion("hdr"), headers={"x-idemcore-receipt": encoded})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    model = IdemcoreModel(api_key=TEST_KEY, http_client=client)
    model.generate([{"role": "user", "content": "hi"}])
    assert model.last_receipt == receipt
    assert verify_receipt(model.last_receipt, public_key=pub_raw).valid is True


def test_response_without_receipt_records_nothing() -> None:
    rec = Recorder([_completion("no receipt")])
    model = _model(rec)
    model.generate([{"role": "user", "content": "hi"}])
    assert model.last_receipt is None
    assert model.receipts == []


# ---------------------------------------------------------------- streaming
def test_generate_stream_sse_text_and_receipt() -> None:
    receipt, _, pub_raw = _make_signed_receipt(output_text="Hello world")
    expected_sha = compute_receipt_sha256(receipt)
    events = [
        {
            "id": "s1",
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Hello "}}],
        },
        {"id": "s1", "choices": [{"index": 0, "delta": {"content": "world"}}]},
        {
            "id": "s1",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 8, "completion_tokens": 2, "total_tokens": 10},
            "idemcore_receipt": receipt,
            "receipt_sha256": expected_sha,
        },
    ]
    rec = Recorder([_sse(events)])
    model = _model(rec)
    deltas = list(model.generate_stream([{"role": "user", "content": "Greet"}]))
    assert rec.requests[0]["stream"] is True
    assert rec.requests[0]["temperature"] == 0.0
    assert rec.headers[0]["accept"] == "text/event-stream"
    merged = agglomerate_stream_deltas(deltas)
    assert merged.content == "Hello world"
    assert merged.token_usage is not None and merged.token_usage.output_tokens == 2
    assert model.last_receipt == receipt
    assert verify_receipt(
        model.last_receipt, public_key=pub_raw, expected_sha256=expected_sha
    ).valid


def test_generate_stream_tool_call_deltas() -> None:
    events = [
        {
            "id": "s2",
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_s1",
                                "type": "function",
                                "function": {"name": "multiply", "arguments": '{"a": 6,'},
                            }
                        ]
                    },
                }
            ],
        },
        {
            "id": "s2",
            "choices": [
                {
                    "index": 0,
                    "delta": {"tool_calls": [{"index": 0, "function": {"arguments": ' "b": 7}'}}]},
                }
            ],
        },
    ]
    rec = Recorder([_sse(events)])
    model = _model(rec)
    merged = agglomerate_stream_deltas(
        list(
            model.generate_stream([{"role": "user", "content": "x"}], tools_to_call_from=[multiply])
        )
    )
    assert merged.tool_calls is not None and len(merged.tool_calls) == 1
    assert merged.tool_calls[0].function.name == "multiply"
    assert json.loads(merged.tool_calls[0].function.arguments) == {"a": 6, "b": 7}


def test_iter_sse_events_handles_comments_and_done() -> None:
    lines = [": keepalive", 'data: {"a": 1}', "", "data: [DONE]", "", 'data: {"a": 2}', ""]
    assert list(iter_sse_events(lines)) == [{"a": 1}]


def test_stream_http_error_raises() -> None:
    rec = Recorder([httpx.Response(503, json={"error": {"message": "warming"}})])
    model = _model(rec)
    with pytest.raises(IdemcoreAPIError) as exc:
        list(model.generate_stream([{"role": "user", "content": "hi"}]))
    assert exc.value.status_code == 503


# ---------------------------------------------------------------- agents
def _tool_call_response(name: str, arguments: dict[str, Any], call_id: str, receipt: dict) -> dict:
    return _completion(
        None,
        receipt=receipt,
        finish_reason="tool_calls",
        tool_calls=[
            {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments)},
            }
        ],
    )


def test_tool_calling_agent_integration() -> None:
    r1, _, _ = _make_signed_receipt(request_id="req_tca_1")
    r2, _, pub_raw = _make_signed_receipt(request_id="req_tca_2")
    rec = Recorder(
        [
            _tool_call_response("multiply", {"a": 6, "b": 7}, "call_mul", r1),
            _tool_call_response("final_answer", {"answer": "42"}, "call_final", r2),
        ]
    )
    model = _model(rec)
    agent = ToolCallingAgent(tools=[multiply], model=model, verbosity_level=LogLevel.ERROR)
    result = agent.run("What is 6 times 7?")
    assert str(result) == "42"
    assert rec.requests[0]["tools"]
    names = {t["function"]["name"] for t in rec.requests[0]["tools"]}
    assert "multiply" in names
    assert all(r["temperature"] == 0.0 for r in rec.requests)
    assert [r["request_id"] for r in model.receipts] == ["req_tca_1", "req_tca_2"]
    assert verify_receipt(model.last_receipt, public_key=pub_raw).valid is True


def test_tool_calling_agent_streaming_integration() -> None:
    receipt, _, _ = _make_signed_receipt(request_id="req_tca_stream")
    events = [
        {
            "id": "s3",
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_final",
                                "type": "function",
                                "function": {
                                    "name": "final_answer",
                                    "arguments": json.dumps({"answer": "done"}),
                                },
                            }
                        ]
                    },
                }
            ],
        }
    ]
    final = events[0]
    final["idemcore_receipt"] = receipt
    rec = Recorder([_sse(events)])
    model = _model(rec)
    agent = ToolCallingAgent(
        tools=[multiply], model=model, stream_outputs=True, verbosity_level=LogLevel.ERROR
    )
    assert str(agent.run("Finish")) == "done"
    assert rec.requests[0]["stream"] is True
    assert model.last_receipt == receipt


def test_code_agent_integration() -> None:
    r1, _, _ = _make_signed_receipt(request_id="req_code_1")
    r2, _, _ = _make_signed_receipt(request_id="req_code_2")
    rec = Recorder(
        [
            _completion(
                "Thought: multiply.\n<code>\nresult = multiply(a=19, b=23)\n</code>", receipt=r1
            ),
            _completion("Thought: answer.\n<code>\nfinal_answer(result)\n</code>", receipt=r2),
        ]
    )
    model = _model(rec, "qwen3-coder-30b-a3b-fp8")
    agent = CodeAgent(tools=[multiply], model=model, verbosity_level=LogLevel.ERROR)
    result = agent.run("What is 19 times 23?")
    assert result == 437
    assert rec.requests[0]["model"] == "qwen3-coder-30b-a3b-fp8"
    assert "</code>" in rec.requests[0].get("stop", [])
    assert len(model.receipts) == 2


def test_code_agent_streaming_integration() -> None:
    receipt, _, _ = _make_signed_receipt(request_id="req_code_stream")
    text = "Thought: answer.\n<code>\nfinal_answer(5)\n</code>"
    events = [
        {"id": "s4", "choices": [{"index": 0, "delta": {"content": text}}]},
        {"id": "s4", "choices": [], "idemcore_receipt": receipt},
    ]
    rec = Recorder([_sse(events)])
    model = _model(rec)
    agent = CodeAgent(
        tools=[multiply], model=model, stream_outputs=True, verbosity_level=LogLevel.ERROR
    )
    assert agent.run("Return five") == 5
    assert rec.requests[0]["stream"] is True
    assert model.last_receipt == receipt


# ---------------------------------------------------------------- ledger
def test_ledger_clear_receipts() -> None:
    receipt, _, _ = _make_signed_receipt()
    rec = Recorder([_completion("x", receipt=receipt)])
    model = _model(rec)
    model.generate([{"role": "user", "content": "a"}])
    model.generate([{"role": "user", "content": "b"}])
    assert len(model.receipts) == 2
    assert len(model.receipt_entries) == 2
    model.clear_receipts()
    assert model.receipts == []
    assert model.last_receipt is None
    assert model.last_receipt_entry is None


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
def test_http_errors_raise(status: int) -> None:
    rec = Recorder([httpx.Response(status, json={"error": {"message": "bad"}})])
    model = _model(rec)
    with pytest.raises(IdemcoreAPIError) as exc:
        model.generate([{"role": "user", "content": "hi"}])
    assert exc.value.status_code == status
    assert model.receipts == []


def test_response_without_choices_raises() -> None:
    rec = Recorder([{"id": "x", "choices": []}])
    model = _model(rec)
    with pytest.raises(IdemcoreAPIError):
        model.generate([{"role": "user", "content": "hi"}])


def test_custom_base_url() -> None:
    rec = Recorder([_completion("x")])
    model = _model(rec, base_url="https://api.idemcore.net/v1/")
    model.generate([{"role": "user", "content": "hi"}])
    assert rec.urls == ["https://api.idemcore.net/v1/chat/completions"]
