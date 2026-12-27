"""Unit tests for idemcore-pydantic-ai."""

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
from pydantic_ai import Agent
from pydantic_ai.messages import ModelRequest, ToolCallPart, UserPromptPart
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.settings import ModelSettings

from idemcore_pydantic_ai import (
    DEFAULT_MODEL,
    SUPPORTED_MODELS,
    IdemcoreAPIError,
    IdemcoreConfigError,
    IdemcoreModel,
    ReceiptLedger,
    canonical_receipt_bytes,
    compute_receipt_sha256,
    verify_receipt,
)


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


def test_missing_api_key_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("IDEMCORE_API_KEY", raising=False)
    with pytest.raises(IdemcoreConfigError):
        IdemcoreModel()


def test_env_api_key_and_supported_models(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("IDEMCORE_API_KEY", "ic_test_env_key")
    assert SUPPORTED_MODELS == (
        "qwen3-30b-a3b-fp8",
        "qwen3-coder-30b-a3b-fp8",
        "qwen3-vl-30b-a3b-fp8",
    )
    for model_id in SUPPORTED_MODELS:
        model = IdemcoreModel(model_id)
        assert model.model_name == model_id
        assert model.system == "idemcore"


async def test_agent_run_text_and_receipt_capture() -> None:
    receipt, _, pub_raw = _make_signed_receipt(output_text="Deterministic reply")
    expected_sha = compute_receipt_sha256(receipt)
    captured_requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url == httpx.URL("https://api.idemcore.net/v1/chat/completions")
        assert request.headers["authorization"] == "Bearer ic_test_key"
        body = json.loads(request.content.decode("utf-8"))
        captured_requests.append(body)
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl_123",
                "model": "qwen3-30b-a3b-fp8",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Deterministic reply"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 12, "completion_tokens": 5, "total_tokens": 17},
                "idemcore_receipt": receipt,
                "receipt_sha256": expected_sha,
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    model = IdemcoreModel("qwen3-30b-a3b-fp8", api_key="ic_test_key", http_client=client)
    agent = Agent(model, instructions="Be concise.")

    result = await agent.run("Say hello")
    assert result.output == "Deterministic reply"
    assert len(captured_requests) == 1
    assert captured_requests[0]["temperature"] == 0.0
    assert captured_requests[0]["stream"] is False
    assert captured_requests[0]["model"] == "qwen3-30b-a3b-fp8"

    assert model.last_receipt is not None
    entry = model.last_receipt_entry
    assert entry is not None
    assert entry.receipt_sha256 == expected_sha
    assert entry.response_id == "chatcmpl_123"

    verification = verify_receipt(
        model.last_receipt,
        public_key=pub_raw,
        expected_sha256=expected_sha,
    )
    assert verification.valid is True
    assert verification.signature_verified is True
    assert verification.hash_verified is True
    await client.aclose()


async def test_agent_run_stream_text_and_receipt() -> None:
    receipt, _, pub_raw = _make_signed_receipt(
        model="qwen3-coder-30b-a3b-fp8",
        output_text="Hello world",
    )
    expected_sha = compute_receipt_sha256(receipt)

    sse_lines = [
        "data: "
        + json.dumps(
            {
                "id": "chatcmpl_stream_1",
                "model": "qwen3-coder-30b-a3b-fp8",
                "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Hello "}}],
            }
        ),
        "",
        "data: "
        + json.dumps(
            {
                "id": "chatcmpl_stream_1",
                "model": "qwen3-coder-30b-a3b-fp8",
                "choices": [{"index": 0, "delta": {"content": "world"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 8, "completion_tokens": 2},
                "idemcore_receipt": receipt,
                "receipt_sha256": expected_sha,
            }
        ),
        "",
        "data: [DONE]",
        "",
    ]
    sse_body = "\n".join(sse_lines).encode("utf-8")

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        assert body["stream"] is True
        assert body["temperature"] == 0.0
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=sse_body,
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    model = IdemcoreModel("qwen3-coder-30b-a3b-fp8", api_key="ic_test_key", http_client=client)
    agent = Agent(model)

    chunks: list[str] = []
    async with agent.run_stream("Greet") as stream:
        async for delta in stream.stream_text(delta=True):
            chunks.append(delta)
        final_output = await stream.get_output()

    assert "".join(chunks) == "Hello world"
    assert final_output == "Hello world"
    assert model.last_receipt is not None
    check = verify_receipt(model.last_receipt, public_key=pub_raw, expected_sha256=expected_sha)
    assert check.valid is True
    await client.aclose()


async def test_agent_tool_call_round_trip() -> None:
    receipt_1, _, _ = _make_signed_receipt(request_id="req_tool_1")
    receipt_2, _, _ = _make_signed_receipt(request_id="req_tool_2")
    call_count = 0
    seen_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        payload = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(payload)
        if call_count == 1:
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl_t1",
                    "model": "qwen3-vl-30b-a3b-fp8",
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
                                            "arguments": json.dumps({"a": 19, "b": 23}),
                                        },
                                    }
                                ],
                            },
                            "finish_reason": "tool_calls",
                        }
                    ],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 10},
                    "idemcore_receipt": receipt_1,
                },
            )
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl_t2",
                "model": "qwen3-vl-30b-a3b-fp8",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "The sum is 42."},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 35, "completion_tokens": 6},
                "idemcore_receipt": receipt_2,
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    model = IdemcoreModel("qwen3-vl-30b-a3b-fp8", api_key="ic_test_key", http_client=client)
    agent = Agent(model)

    @agent.tool_plain
    def add_numbers(a: int, b: int) -> int:
        """Add two numbers."""
        return a + b

    result = await agent.run("What is 19 + 23?")
    assert result.output == "The sum is 42."
    assert call_count == 2
    assert any(t["function"]["name"] == "add_numbers" for t in seen_payloads[0]["tools"])
    tool_msgs = [m for m in seen_payloads[1]["messages"] if m["role"] == "tool"]
    assert len(tool_msgs) == 1
    assert tool_msgs[0]["tool_call_id"] == "call_add_1"
    assert tool_msgs[0]["content"] == "42"
    assert len(model.receipts) == 2
    assert [r["request_id"] for r in model.receipts] == ["req_tool_1", "req_tool_2"]
    await client.aclose()


async def test_agent_structured_output_pydantic_model() -> None:
    class CityInfo(BaseModel):
        city: str
        country: str

    receipt, _, pub_raw = _make_signed_receipt(request_id="req_struct")
    captured_payload: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        captured_payload.update(payload)
        output_tool_name = payload["tools"][0]["function"]["name"]
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl_struct",
                "model": DEFAULT_MODEL,
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_out_1",
                                    "type": "function",
                                    "function": {
                                        "name": output_tool_name,
                                        "arguments": json.dumps(
                                            {"city": "Hanoi", "country": "Vietnam"}
                                        ),
                                    },
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
                "usage": {"prompt_tokens": 25, "completion_tokens": 12},
                "idemcore_receipt": receipt,
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    model = IdemcoreModel(DEFAULT_MODEL, api_key="ic_test_key", http_client=client)
    agent = Agent(model, output_type=CityInfo)

    result = await agent.run("Give info about Hanoi.")
    assert isinstance(result.output, CityInfo)
    assert result.output.city == "Hanoi"
    assert result.output.country == "Vietnam"
    assert captured_payload.get("tool_choice") == "required"
    assert verify_receipt(model.last_receipt, public_key=pub_raw).valid is True
    await client.aclose()


async def test_streaming_tool_calls_and_header_receipt() -> None:
    receipt, _, pub_raw = _make_signed_receipt(request_id="req_hdr_stream")
    encoded_hdr = (
        base64.urlsafe_b64encode(json.dumps(receipt).encode("utf-8")).decode("ascii").rstrip("=")
    )

    sse_chunks = [
        {
            "id": "chatcmpl_tc_stream",
            "model": DEFAULT_MODEL,
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_s1",
                                "type": "function",
                                "function": {"name": "lookup", "arguments": '{"q":'},
                            }
                        ]
                    },
                }
            ],
        },
        {
            "id": "chatcmpl_tc_stream",
            "model": DEFAULT_MODEL,
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "function": {"arguments": ' "idemcore"}'},
                            }
                        ]
                    },
                    "finish_reason": "tool_calls",
                }
            ],
        },
    ]
    sse_text = "\n\n".join(f"data: {json.dumps(c)}" for c in sse_chunks) + "\n\ndata: [DONE]\n\n"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={
                "content-type": "text/event-stream",
                "x-idemcore-receipt": encoded_hdr,
            },
            content=sse_text.encode("utf-8"),
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    model = IdemcoreModel(DEFAULT_MODEL, api_key="ic_test_key", http_client=client)
    msgs = [ModelRequest(parts=[UserPromptPart(content="Search")])]

    async with model.request_stream(msgs, None, ModelRequestParameters()) as stream:
        async for _ in stream:
            pass
        response = stream.get()

    tool_parts = [p for p in response.parts if isinstance(p, ToolCallPart)]
    assert len(tool_parts) == 1
    assert tool_parts[0].tool_name == "lookup"
    assert tool_parts[0].args_as_dict() == {"q": "idemcore"}
    assert model.last_receipt is not None
    assert verify_receipt(model.last_receipt, public_key=pub_raw).valid is True
    await client.aclose()


async def test_non_zero_temperature_rejected() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("HTTP should not be called when temperature != 0.0")

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    model = IdemcoreModel(DEFAULT_MODEL, api_key="ic_test_key", http_client=client)
    agent = Agent(model)

    with pytest.raises(ValueError, match="temperature=0.0"):
        await agent.run("Hello", model_settings=ModelSettings(temperature=0.7))
    await client.aclose()


async def test_http_errors_raise_idemcore_api_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, text='{"error": "rate_limited"}')

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    model = IdemcoreModel(DEFAULT_MODEL, api_key="ic_test_key", http_client=client)
    msgs = [ModelRequest(parts=[UserPromptPart(content="Hi")])]

    with pytest.raises(IdemcoreAPIError) as exc_info:
        await model.request(msgs, None, ModelRequestParameters())
    assert exc_info.value.status_code == 429
    assert "rate_limited" in exc_info.value.body

    with pytest.raises(IdemcoreAPIError) as stream_exc:
        async with model.request_stream(msgs, None, ModelRequestParameters()):
            pass
    assert stream_exc.value.status_code == 429
    await client.aclose()


def test_verify_receipt_key_formats() -> None:
    receipt, private_key, pub_raw = _make_signed_receipt()
    expected_sha = compute_receipt_sha256(receipt)
    pem = private_key.public_key().public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )

    for key_candidate in (
        private_key.public_key(),
        pub_raw,
        pub_raw.hex(),
        base64.urlsafe_b64encode(pub_raw).decode("ascii").rstrip("="),
        pem,
        pem.decode("utf-8"),
    ):
        res = verify_receipt(receipt, public_key=key_candidate, expected_sha256=expected_sha)
        assert res.valid is True
        assert res.reason == "ok"


def test_verify_receipt_tampered_and_error_cases() -> None:
    receipt, _, pub_raw = _make_signed_receipt()
    expected_sha = compute_receipt_sha256(receipt)

    tampered = dict(receipt)
    tampered["output_preview"] = "tampered"
    res_tampered = verify_receipt(tampered, public_key=pub_raw)
    assert res_tampered.valid is False
    assert res_tampered.reason == "invalid_signature"

    res_sha = verify_receipt(receipt, public_key=pub_raw, expected_sha256="0" * 64)
    assert res_sha.valid is False
    assert res_sha.reason == "sha256_mismatch"
    assert res_sha.hash_verified is False

    assert verify_receipt(None).reason == "missing_receipt"
    assert verify_receipt({}).reason == "missing_receipt"

    no_sig = {k: v for k, v in receipt.items() if k != "signature"}
    assert verify_receipt(no_sig, public_key=pub_raw).reason == "missing_signature"

    bad_sig = dict(receipt, signature="not-valid-sig")
    assert verify_receipt(bad_sig, public_key=pub_raw).reason == "invalid_signature_encoding"

    no_pub = {k: v for k, v in receipt.items() if k != "public_key"}
    assert verify_receipt(no_pub).reason == "missing_public_key"
    assert verify_receipt(no_pub, public_key="bad-key").reason == "invalid_public_key"

    ok_embedded = verify_receipt(receipt, expected_sha256=expected_sha)
    assert ok_embedded.valid is True


def test_receipt_ledger_thread_safety_and_immutability() -> None:
    ledger = ReceiptLedger()
    errors: list[Exception] = []

    def worker(tid: int) -> None:
        try:
            for i in range(25):
                ledger.record({"request_id": f"t{tid}_{i}"}, response_id=f"r_{tid}_{i}")
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(t,)) for t in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    assert len(ledger) == 200
    assert len(ledger.receipt_entries) == 200

    latest = ledger.last_receipt
    assert latest is not None
    latest["request_id"] = "mutated"
    assert ledger.last_receipt is not None
    assert ledger.last_receipt["request_id"] != "mutated"

    ledger.clear()
    assert len(ledger) == 0
    assert ledger.last_receipt is None


async def test_context_manager_and_client_ownership() -> None:
    external_client = httpx.AsyncClient()
    async with IdemcoreModel(
        DEFAULT_MODEL, api_key="ic_test_key", http_client=external_client
    ) as model:
        assert model.model_name == DEFAULT_MODEL
    assert not external_client.is_closed
    await external_client.aclose()

    async with IdemcoreModel(DEFAULT_MODEL, api_key="ic_test_key") as owned_model:
        _ = owned_model._get_client()
    assert owned_model._client is None
