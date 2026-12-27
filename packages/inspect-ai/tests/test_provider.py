"""Unit tests for idemcore-inspect-ai."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import subprocess
import sys
import threading
from typing import Any

import httpx
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from inspect_ai.model import (
    ChatMessageAssistant,
    ChatMessageSystem,
    ChatMessageTool,
    ChatMessageUser,
    ContentImage,
    ContentText,
    GenerateConfig,
    ModelAPI,
    get_model,
)
from inspect_ai.tool import ToolCall, ToolFunction, ToolInfo, ToolParams

from idemcore_inspect_ai import (
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    SUPPORTED_MODELS,
    IdemcoreAPI,
    IdemcoreAPIError,
    IdemcoreConfigError,
    ReceiptLedger,
    canonical_receipt_bytes,
    compute_receipt_sha256,
    messages_to_openai,
    tool_choice_to_openai,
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


class Recorder:
    """MockTransport handler that records requests and returns queued responses."""

    def __init__(self, responses: list[httpx.Response]) -> None:
        self.responses = list(responses)
        self.requests: list[httpx.Request] = []
        self.bodies: list[dict[str, Any]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        self.bodies.append(json.loads(request.content.decode("utf-8")))
        return self.responses.pop(0)


def _completion(
    *,
    model: str = DEFAULT_MODEL,
    content: Any = "hello",
    finish_reason: str | None = "stop",
    tool_calls: list[dict[str, Any]] | None = None,
    usage: dict[str, Any] | None = None,
    receipt: dict[str, Any] | None = None,
    receipt_sha256: str | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    data: dict[str, Any] = {
        "id": "chatcmpl_001",
        "object": "chat.completion",
        "model": model,
        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
        "usage": usage
        if usage is not None
        else {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10},
    }
    if receipt is not None:
        data["idemcore_receipt"] = receipt
    if receipt_sha256 is not None:
        data["receipt_sha256"] = receipt_sha256
    if extra:
        data.update(extra)
    return data


def _provider(recorder: Recorder, model: str = DEFAULT_MODEL, **kwargs: Any) -> IdemcoreAPI:
    client = httpx.AsyncClient(transport=httpx.MockTransport(recorder))
    return IdemcoreAPI(model, api_key=TEST_KEY, http_client=client, **kwargs)


def _run(api: IdemcoreAPI, messages=None, tools=None, tool_choice="auto", config=None):
    return asyncio.run(
        api.generate(
            messages or [ChatMessageUser(content="Hi")],
            tools or [],
            tool_choice,
            config or GenerateConfig(),
        )
    )


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("IDEMCORE_API_KEY", raising=False)
    monkeypatch.delenv("IDEMCORE_BASE_URL", raising=False)


# ---------------------------------------------------------------------- discovery
def test_provider_is_model_api():
    api = IdemcoreAPI(api_key=TEST_KEY)
    assert isinstance(api, ModelAPI)
    assert api.model_name == DEFAULT_MODEL
    assert api.base_url == DEFAULT_BASE_URL
    assert api.endpoint == "https://api.idemcore.net/v1/chat/completions"


def test_entry_point_discovery_via_get_model():
    # Fresh interpreter: nothing imports idemcore_inspect_ai explicitly.
    code = (
        "import sys\n"
        "from inspect_ai.model import get_model\n"
        "assert 'idemcore_inspect_ai' not in sys.modules\n"
        "m = get_model('idemcore/qwen3-30b-a3b-fp8', memoize=False)\n"
        "print(type(m.api).__module__ + '.' + type(m.api).__name__, m.api.model_name)\n"
    )
    env = dict(os.environ, IDEMCORE_API_KEY=TEST_KEY)
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True
    )
    assert proc.stdout.strip() == "idemcore_inspect_ai.provider.IdemcoreAPI qwen3-30b-a3b-fp8"


def test_get_model_resolves_provider_and_ledger():
    model = get_model("idemcore/qwen3-vl-30b-a3b-fp8", api_key=TEST_KEY, memoize=False)
    assert type(model.api).__name__ == "IdemcoreAPI"
    assert model.api.model_name == "qwen3-vl-30b-a3b-fp8"
    assert isinstance(model.api.ledger, ReceiptLedger)


# ---------------------------------------------------------------------- config
def test_missing_api_key_raises():
    with pytest.raises(IdemcoreConfigError):
        IdemcoreAPI()


def test_api_key_from_env(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("IDEMCORE_API_KEY", TEST_KEY)
    assert IdemcoreAPI().model_name == DEFAULT_MODEL


def test_base_url_overrides(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("IDEMCORE_BASE_URL", "https://example.test/v1/")
    assert IdemcoreAPI(api_key=TEST_KEY).base_url == "https://example.test/v1"
    api = IdemcoreAPI(api_key=TEST_KEY, base_url="https://other.test/v1")
    assert api.endpoint == "https://other.test/v1/chat/completions"


def test_empty_base_url_rejected():
    with pytest.raises(IdemcoreConfigError):
        IdemcoreAPI(api_key=TEST_KEY, base_url="   ")


# ---------------------------------------------------------------------- temperature / models
@pytest.mark.parametrize("model_id", SUPPORTED_MODELS)
def test_temperature_zero_enforced_for_each_model(model_id: str):
    rec = Recorder([httpx.Response(200, json=_completion(model=model_id))])
    api = _provider(rec, model_id, temperature=0.9, extra_body={"temperature": 0.7})
    out = _run(api, config=GenerateConfig(temperature=0.8, max_tokens=32, top_p=0.5))
    body = rec.bodies[0]
    assert body["temperature"] == 0.0
    assert body["model"] == model_id
    assert body["max_tokens"] == 32
    assert body["top_p"] == 0.5
    assert body["stream"] is False
    assert str(rec.requests[0].url) == "https://api.idemcore.net/v1/chat/completions"
    assert rec.requests[0].headers["authorization"] == f"Bearer {TEST_KEY}"
    assert out.completion == "hello"
    assert out.stop_reason == "stop"


def test_build_request_drops_temperature_from_model_args():
    api = IdemcoreAPI(api_key=TEST_KEY, temperature=1.5)
    body = api.build_request(
        [ChatMessageUser(content="x")], [], "auto", GenerateConfig(temperature=1.0)
    )
    assert body["temperature"] == 0.0


# ---------------------------------------------------------------------- messages
def test_messages_to_openai_roles_images_and_tool_round_trip():
    messages = [
        ChatMessageSystem(content="You are helpful."),
        ChatMessageUser(
            content=[
                ContentText(text="What is here?"),
                ContentImage(image="data:image/png;base64,AAAA", detail="high"),
            ]
        ),
        ChatMessageAssistant(
            content="",
            tool_calls=[ToolCall(id="call_1", function="lookup", arguments={"q": "x"})],
        ),
        ChatMessageTool(content="found", tool_call_id="call_1", function="lookup"),
        ChatMessageUser(content="Thanks"),
    ]
    out = messages_to_openai(messages)
    assert out[0] == {"role": "system", "content": "You are helpful."}
    assert out[1]["role"] == "user"
    assert out[1]["content"][0] == {"type": "text", "text": "What is here?"}
    assert out[1]["content"][1] == {
        "type": "image_url",
        "image_url": {"url": "data:image/png;base64,AAAA", "detail": "high"},
    }
    assert out[2]["role"] == "assistant"
    assert out[2]["content"] is None
    assert out[2]["tool_calls"][0]["id"] == "call_1"
    assert out[2]["tool_calls"][0]["function"]["name"] == "lookup"
    assert json.loads(out[2]["tool_calls"][0]["function"]["arguments"]) == {"q": "x"}
    assert out[3] == {"role": "tool", "tool_call_id": "call_1", "content": "found"}
    assert out[4] == {"role": "user", "content": "Thanks"}


def test_text_only_content_list_is_joined():
    out = messages_to_openai(
        [ChatMessageUser(content=[ContentText(text="a"), ContentText(text="b")])]
    )
    assert out == [{"role": "user", "content": "a\nb"}]


# ---------------------------------------------------------------------- tools
def _lookup_tool() -> ToolInfo:
    return ToolInfo(
        name="lookup",
        description="Look something up.",
        parameters=ToolParams(
            properties={"q": {"type": "string"}},  # type: ignore[dict-item]
            required=["q"],
        ),
    )


def test_tools_to_openai():
    tools = tools_to_openai([_lookup_tool()])
    assert tools[0]["type"] == "function"
    fn = tools[0]["function"]
    assert fn["name"] == "lookup"
    assert fn["description"] == "Look something up."
    assert fn["parameters"]["required"] == ["q"]
    assert "options" not in fn


def test_tool_choice_mapping():
    assert tool_choice_to_openai("auto") == "auto"
    assert tool_choice_to_openai("any") == "required"
    assert tool_choice_to_openai("none") == "none"
    assert tool_choice_to_openai(ToolFunction(name="lookup")) == {
        "type": "function",
        "function": {"name": "lookup"},
    }


def test_tool_call_response_and_usage_mapping():
    rec = Recorder(
        [
            httpx.Response(
                200,
                json=_completion(
                    content=None,
                    finish_reason="tool_calls",
                    tool_calls=[
                        {
                            "id": "call_9",
                            "type": "function",
                            "function": {"name": "lookup", "arguments": '{"q": "idemcore"}'},
                        }
                    ],
                    usage={
                        "prompt_tokens": 20,
                        "completion_tokens": 5,
                        "total_tokens": 25,
                        "prompt_tokens_details": {"cached_tokens": 4},
                        "completion_tokens_details": {"reasoning_tokens": 2},
                    },
                ),
            )
        ]
    )
    api = _provider(rec)
    out = _run(api, tools=[_lookup_tool()], tool_choice=ToolFunction(name="lookup"))
    body = rec.bodies[0]
    assert body["tools"][0]["function"]["name"] == "lookup"
    assert body["tool_choice"] == {"type": "function", "function": {"name": "lookup"}}
    calls = out.choices[0].message.tool_calls
    assert calls is not None and len(calls) == 1
    assert calls[0].id == "call_9"
    assert calls[0].function == "lookup"
    assert calls[0].arguments == {"q": "idemcore"}
    assert out.stop_reason == "tool_calls"
    assert out.usage is not None
    assert out.usage.input_tokens == 20
    assert out.usage.output_tokens == 5
    assert out.usage.total_tokens == 25
    assert out.usage.input_tokens_cache_read == 4
    assert out.usage.reasoning_tokens == 2
    assert out.response_id == "chatcmpl_001"


def test_tool_call_with_invalid_arguments_sets_parse_error():
    rec = Recorder(
        [
            httpx.Response(
                200,
                json=_completion(
                    content=None,
                    finish_reason="tool_calls",
                    tool_calls=[{"id": "c", "function": {"name": "lookup", "arguments": "{bad"}}],
                ),
            )
        ]
    )
    out = _run(_provider(rec), tools=[_lookup_tool()])
    call = out.choices[0].message.tool_calls[0]
    assert call.arguments == {}
    assert call.parse_error


@pytest.mark.parametrize(
    ("finish", "expected"),
    [
        ("stop", "stop"),
        ("length", "max_tokens"),
        ("content_filter", "content_filter"),
        (None, "unknown"),
    ],
)
def test_stop_reason_mapping(finish, expected):
    rec = Recorder([httpx.Response(200, json=_completion(finish_reason=finish))])
    assert _run(_provider(rec)).stop_reason == expected


def test_reasoning_content_is_kept():
    data = _completion(content="answer")
    data["choices"][0]["message"]["reasoning_content"] = "thinking"
    rec = Recorder([httpx.Response(200, json=data)])
    out = _run(_provider(rec, "qwen3-vl-30b-a3b-fp8"))
    content = out.choices[0].message.content
    assert isinstance(content, list)
    assert content[0].type == "reasoning"


def test_model_generate_end_to_end_with_tools():
    rec = Recorder([httpx.Response(200, json=_completion(content="done"))])
    api = _provider(rec)
    from inspect_ai.model import Model

    m = Model(api, GenerateConfig())
    out = asyncio.run(m.generate([ChatMessageUser(content="Hi")], tools=[_lookup_tool()]))
    assert out.completion == "done"
    assert rec.bodies[0]["temperature"] == 0.0


# ---------------------------------------------------------------------- receipts
def test_receipt_attached_to_metadata_and_ledger():
    receipt, _, _ = _make_signed_receipt()
    digest = compute_receipt_sha256(receipt)
    rec = Recorder([httpx.Response(200, json=_completion(receipt=receipt, receipt_sha256=digest))])
    api = _provider(rec)
    out = _run(api)
    assert out.metadata is not None
    attached = out.metadata["idemcore_receipt"]
    assert attached["receipt_sha256"] == digest
    assert attached["receipt"] == receipt
    assert api.last_receipt == receipt
    assert api.last_receipt_entry is not None
    assert api.last_receipt_entry.receipt_sha256 == digest
    assert api.last_receipt_entry.response_id == "chatcmpl_001"
    assert len(api.receipts) == 1
    assert len(api.receipt_entries) == 1
    result = verify_receipt(attached["receipt"], expected_sha256=attached["receipt_sha256"])
    assert result.valid
    assert verify_receipt(api.last_receipt, expected_sha256=digest).valid
    api.clear_receipts()
    assert api.receipts == []
    assert api.last_receipt is None


def test_receipt_from_response_header():
    receipt, _, _ = _make_signed_receipt()
    encoded = base64.urlsafe_b64encode(json.dumps(receipt).encode()).decode().rstrip("=")
    rec = Recorder(
        [httpx.Response(200, json=_completion(), headers={"x-idemcore-receipt": encoded})]
    )
    api = _provider(rec)
    out = _run(api)
    assert out.metadata is not None
    assert out.metadata["idemcore_receipt"]["receipt"]["request_id"] == "req_001"
    assert len(api.receipts) == 1


def test_no_receipt_means_no_metadata_and_empty_ledger():
    rec = Recorder([httpx.Response(200, json=_completion())])
    api = _provider(rec)
    out = _run(api)
    assert not out.metadata or "idemcore_receipt" not in out.metadata
    assert api.receipts == []


def test_ledger_thread_safe_concurrency():
    ledger = ReceiptLedger()
    receipt, _, _ = _make_signed_receipt()

    def worker(n: int) -> None:
        for i in range(50):
            ledger.record(receipt, response_id=f"{n}-{i}")

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(ledger) == 400
    assert len({e.response_id for e in ledger.receipt_entries}) == 400


def test_ledger_returns_copies():
    ledger = ReceiptLedger()
    receipt, _, _ = _make_signed_receipt()
    ledger.record(receipt)
    got = ledger.last_receipt
    assert got is not None
    got["model"] = "changed"
    assert ledger.last_receipt["model"] == receipt["model"]
    ledger.receipts[0]["model"] = "changed"
    assert ledger.receipts[0]["model"] == receipt["model"]


def test_verify_receipt_valid():
    receipt, _, _ = _make_signed_receipt()
    result = verify_receipt(receipt, expected_sha256=compute_receipt_sha256(receipt))
    assert result.valid
    assert result.signature_verified and result.hash_verified


def test_verify_receipt_tampered_payload():
    receipt, _, _ = _make_signed_receipt()
    receipt["output_preview"] = "tampered"
    result = verify_receipt(receipt)
    assert not result.valid
    assert result.reason == "invalid_signature"


def test_verify_receipt_sha_mismatch():
    receipt, _, _ = _make_signed_receipt()
    result = verify_receipt(receipt, expected_sha256="00" * 32)
    assert not result.valid
    assert result.reason == "sha256_mismatch"


def test_verify_receipt_missing():
    assert verify_receipt(None).reason == "missing_receipt"
    assert verify_receipt({}).reason == "missing_receipt"


def test_verify_receipt_missing_signature():
    receipt, _, _ = _make_signed_receipt()
    del receipt["signature"]
    assert verify_receipt(receipt).reason == "missing_signature"


def test_verify_receipt_wrong_key():
    receipt, _, _ = _make_signed_receipt()
    other, _, other_pub = _make_signed_receipt()
    del other
    result = verify_receipt(receipt, public_key=other_pub)
    assert not result.valid
    assert result.reason == "invalid_signature"


# ---------------------------------------------------------------------- errors
def test_http_error_raises_api_error():
    rec = Recorder([httpx.Response(401, json={"error": {"message": "bad key"}})])
    with pytest.raises(IdemcoreAPIError) as info:
        _run(_provider(rec))
    assert info.value.status_code == 401
    assert "bad key" in str(info.value)


def test_invalid_json_raises():
    rec = Recorder([httpx.Response(200, content=b"not json")])
    with pytest.raises(IdemcoreAPIError, match="not valid JSON"):
        _run(_provider(rec))


def test_missing_choices_raises():
    rec = Recorder([httpx.Response(200, json={"id": "x", "choices": []})])
    with pytest.raises(IdemcoreAPIError, match="choices"):
        _run(_provider(rec))


def test_error_object_in_200_raises():
    rec = Recorder([httpx.Response(200, json={"error": "overloaded"})])
    with pytest.raises(IdemcoreAPIError, match="overloaded"):
        _run(_provider(rec))


def test_transport_error_raises():
    def boom(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    api = IdemcoreAPI(
        api_key=TEST_KEY, http_client=httpx.AsyncClient(transport=httpx.MockTransport(boom))
    )
    with pytest.raises(IdemcoreAPIError, match="HTTP request failed"):
        _run(api)
