"""Mocked unit tests for idemcore-ragas."""

from __future__ import annotations

import base64
import json
import threading
from typing import Any

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

import idemcore_ragas as ir
from idemcore_ragas import (
    IdemcoreAPIError,
    IdemcoreConfigError,
    IdemcoreRagasLLM,
    ReceiptLedger,
    ReceiptVerificationMetric,
    assert_valid_receipt,
    compute_receipt_sha256,
    verify_receipt,
)
from idemcore_ragas._compat import RAGAS_AVAILABLE, Generation, LLMResult, RagasLLMBase
from idemcore_ragas.receipts import canonical_receipt_bytes

KEY = Ed25519PrivateKey.generate()
PUB_B64 = base64.b64encode(KEY.public_key().public_bytes_raw()).decode()
OTHER_KEY = Ed25519PrivateKey.generate()


def make_receipt(n: int = 1, **extra: Any) -> dict[str, Any]:
    payload = {
        "model": "qwen3-30b-a3b-fp8",
        "seq": n,
        "output_sha256": f"{n:064x}",
        "public_key": PUB_B64,
        **extra,
    }
    sig = KEY.sign(canonical_receipt_bytes(payload))
    return {**payload, "signature": base64.b64encode(sig).decode()}


class Recorder:
    def __init__(
        self,
        receipt: dict[str, Any] | None = None,
        status: int = 200,
        finish_reason: str | None = "stop",
        header_receipt: bool = False,
    ) -> None:
        self.requests: list[dict[str, Any]] = []
        self.receipt = receipt
        self.status = status
        self.finish_reason = finish_reason
        self.header_receipt = header_receipt
        self.lock = threading.Lock()

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        with self.lock:
            self.requests.append(
                {"url": str(request.url), "body": body, "headers": request.headers}
            )
            index = len(self.requests)
        if self.status != 200:
            return httpx.Response(self.status, json={"error": {"message": "boom"}})
        content = body["messages"][-1]["content"]
        choice: dict[str, Any] = {
            "index": 0,
            "message": {"role": "assistant", "content": f"answer: {content}"},
        }
        if self.finish_reason is not None:
            choice["finish_reason"] = self.finish_reason
        payload: dict[str, Any] = {
            "id": f"chatcmpl-{index}",
            "model": body["model"],
            "choices": [choice],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
        }
        headers = {}
        if self.receipt is not None:
            if self.header_receipt:
                headers["x-idemcore-receipt"] = json.dumps(self.receipt)
            else:
                payload["idemcore_receipt"] = self.receipt
        return httpx.Response(200, json=payload, headers=headers)


def make_llm(recorder: Any, **kwargs: Any) -> IdemcoreRagasLLM:
    kwargs.setdefault("api_key", "test-key")
    kwargs.setdefault("max_retries", 0)
    if isinstance(recorder, Recorder):
        kwargs.setdefault("transport", httpx.MockTransport(recorder))
        kwargs.setdefault("async_transport", httpx.MockTransport(recorder))
    return IdemcoreRagasLLM(**kwargs)


class FakePromptValue:
    def __init__(self, text: str) -> None:
        self.text = text

    def to_string(self) -> str:
        return self.text


class FakeMessagesPromptValue:
    def to_messages(self) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Question?"},
        ]


class FakeHumanMessage:
    type = "human"
    content = "From a message object"


# ------------------------------------------------------------------ basics
def test_version_and_subclass():
    assert ir.__version__ == "0.1.1"
    llm = make_llm(Recorder())
    assert isinstance(llm, RagasLLMBase)
    if RAGAS_AVAILABLE:
        from ragas.llms import BaseRagasLLM

        assert isinstance(llm, BaseRagasLLM)


def test_defaults_and_endpoint():
    llm = make_llm(Recorder())
    assert llm.model_id == "qwen3-30b-a3b-fp8"
    assert llm.endpoint == "https://api.idemcore.net/v1/chat/completions"
    assert llm.temperature == 0.0
    assert llm.multiple_completion_supported is True


def test_base_url_override_and_env(monkeypatch):
    llm = make_llm(Recorder(), base_url="https://example.test/v1/")
    assert llm.endpoint == "https://example.test/v1/chat/completions"
    monkeypatch.setenv("IDEMCORE_BASE_URL", "https://env.test/v1")
    assert make_llm(Recorder()).endpoint == "https://env.test/v1/chat/completions"


def test_missing_api_key(monkeypatch):
    monkeypatch.delenv("IDEMCORE_API_KEY", raising=False)
    llm = IdemcoreRagasLLM(transport=httpx.MockTransport(Recorder()))
    with pytest.raises(IdemcoreConfigError):
        llm.generate_text("hi")


def test_api_key_from_env(monkeypatch):
    monkeypatch.setenv("IDEMCORE_API_KEY", "env-key")
    rec = Recorder()
    IdemcoreRagasLLM(transport=httpx.MockTransport(rec), max_retries=0).generate_text("hi")
    assert rec.requests[0]["headers"]["authorization"] == "Bearer env-key"


def test_strict_models_rejects_unknown():
    with pytest.raises(IdemcoreConfigError):
        make_llm(Recorder(), model="other-model", strict_models=True)


def test_invalid_max_tokens():
    with pytest.raises(IdemcoreConfigError):
        make_llm(Recorder(), max_tokens=0)


# ---------------------------------------------------------- generate_text
def test_generate_text_str_prompt():
    rec = Recorder(receipt=make_receipt())
    llm = make_llm(rec)
    result = llm.generate_text("What is a receipt?")
    req = rec.requests[0]
    assert req["url"] == "https://api.idemcore.net/v1/chat/completions"
    assert req["body"]["messages"] == [{"role": "user", "content": "What is a receipt?"}]
    assert req["body"]["model"] == "qwen3-30b-a3b-fp8"
    assert req["body"]["temperature"] == 0.0
    assert req["body"]["stream"] is False
    assert req["headers"]["authorization"] == "Bearer test-key"
    assert result.generations[0][0].text == "answer: What is a receipt?"
    assert result.generations[0][0].generation_info["finish_reason"] == "stop"
    out = result.llm_output
    assert out["model_name"] == "qwen3-30b-a3b-fp8"
    assert out["token_usage"]["total_tokens"] == 5
    assert out["idemcore_receipt"]["receipt"] == make_receipt()
    assert out["idemcore_receipt"]["receipt_sha256"] == compute_receipt_sha256(make_receipt())
    assert llm.last_receipt == make_receipt()


def test_generate_text_prompt_value_to_string():
    rec = Recorder()
    make_llm(rec).generate_text(FakePromptValue("prompt value"))
    assert rec.requests[0]["body"]["messages"] == [{"role": "user", "content": "prompt value"}]


def test_generate_text_prompt_value_to_messages():
    rec = Recorder()
    make_llm(rec).generate_text(FakeMessagesPromptValue())
    assert rec.requests[0]["body"]["messages"] == [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Question?"},
    ]


def test_generate_text_message_list_and_objects():
    rec = Recorder()
    llm = make_llm(rec)
    llm.generate_text([{"role": "user", "content": "listed"}])
    llm.generate_text([FakeHumanMessage()])
    assert rec.requests[0]["body"]["messages"] == [{"role": "user", "content": "listed"}]
    assert rec.requests[1]["body"]["messages"] == [
        {"role": "user", "content": "From a message object"}
    ]


def test_system_prompt_and_max_tokens_and_default_stop():
    rec = Recorder()
    llm = make_llm(rec, system_prompt="Judge.", max_tokens=64, stop="END")
    llm.generate_text("x")
    body = rec.requests[0]["body"]
    assert body["messages"][0] == {"role": "system", "content": "Judge."}
    assert body["max_tokens"] == 64
    assert body["stop"] == ["END"]


def test_stop_argument_overrides():
    rec = Recorder()
    llm = make_llm(rec, stop="END")
    llm.generate_text("x", stop=["A", "B"])
    assert rec.requests[0]["body"]["stop"] == ["A", "B"]


@pytest.mark.parametrize("model", ["qwen3-30b-a3b-fp8", "qwen3-coder-30b-a3b-fp8", "qwen3-vl-30b-a3b-fp8"])
def test_all_models(model):
    rec = Recorder()
    result = make_llm(rec, model=model).generate_text("x")
    assert rec.requests[0]["body"]["model"] == model
    assert result.llm_output["model_name"] == model


def test_n_multiple_sync():
    rec = Recorder(receipt=make_receipt())
    llm = make_llm(rec)
    result = llm.generate_text("x", n=3)
    assert len(rec.requests) == 3
    assert len(result.generations[0]) == 3
    assert len(llm.receipts) == 3
    assert result.llm_output["token_usage"]["total_tokens"] == 15
    assert len(result.llm_output["idemcore_receipts"]) == 3


@pytest.mark.parametrize("bad", [0, -1, "two", 1.5, True])
def test_n_validation(bad):
    with pytest.raises(IdemcoreConfigError):
        make_llm(Recorder()).generate_text("x", n=bad)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"temperature": 0.9},
        {"extra_body": {"temperature": 0.7}},
        {"temperature": 0.7, "extra_body": {"temperature": 1.0}},
    ],
)
def test_temperature_enforced_init(kwargs):
    rec = Recorder()
    llm = make_llm(rec, **kwargs)
    llm.generate_text("x", temperature=0.8)
    assert rec.requests[0]["body"]["temperature"] == 0.0


def test_temperature_in_kwargs_body_removed():
    rec = Recorder()
    llm = make_llm(rec, top_p=0.5)
    llm.generate_text("x")
    assert rec.requests[0]["body"]["temperature"] == 0.0
    assert rec.requests[0]["body"]["top_p"] == 0.5


def test_receipt_from_header():
    rec = Recorder(receipt=make_receipt(2), header_receipt=True)
    llm = make_llm(rec)
    result = llm.generate_text("x")
    assert result.llm_output["idemcore_receipt"]["receipt"] == make_receipt(2)


def test_no_receipt_records_nothing():
    llm = make_llm(Recorder())
    result = llm.generate_text("x")
    assert result.llm_output["idemcore_receipt"] == {"receipt": None, "receipt_sha256": None}
    assert llm.last_receipt is None


# ------------------------------------------------------------ async
async def test_agenerate_text_str():
    rec = Recorder(receipt=make_receipt())
    llm = make_llm(rec)
    result = await llm.agenerate_text("async prompt", temperature=0.5)
    assert rec.requests[0]["body"]["temperature"] == 0.0
    assert result.generations[0][0].text == "answer: async prompt"
    assert result.llm_output["idemcore_receipt"]["receipt"] == make_receipt()


async def test_agenerate_text_prompt_value_n_stop():
    rec = Recorder()
    llm = make_llm(rec)
    result = await llm.agenerate_text(FakePromptValue("pv"), n=2, stop=["Z"])
    assert len(result.generations[0]) == 2
    assert rec.requests[0]["body"]["stop"] == ["Z"]
    assert rec.requests[0]["body"]["messages"][0]["content"] == "pv"


async def test_agenerate_n_validation():
    with pytest.raises(IdemcoreConfigError):
        await make_llm(Recorder()).agenerate_text("x", n=0)


async def test_async_http_error():
    llm = make_llm(Recorder(status=401))
    with pytest.raises(IdemcoreAPIError) as exc:
        await llm.agenerate_text("x")
    assert exc.value.status_code == 401


# ------------------------------------------------------------- is_finished
@pytest.mark.parametrize(
    ("reason", "expected"),
    [
        ("stop", True),
        ("tool_calls", True),
        ("length", False),
        ("content_filter", False),
        (None, False),
    ],
)
def test_is_finished(reason, expected):
    llm = make_llm(Recorder(finish_reason=reason))
    assert llm.is_finished(llm.generate_text("x")) is expected


def test_is_finished_empty_and_multiple():
    llm = make_llm(Recorder())
    assert llm.is_finished(LLMResult(generations=[], llm_output=None)) is False

    ok = llm.generate_text("x", n=2)
    assert llm.is_finished(ok) is True
    truncated = make_llm(Recorder(finish_reason="length")).generate_text("x")
    mixed = ok.__class__(generations=[ok.generations[0] + truncated.generations[0]])
    assert llm.is_finished(mixed) is False


def test_is_finished_empty_text():
    llm = make_llm(Recorder())

    res = LLMResult(generations=[[Generation(text="", generation_info={"finish_reason": "stop"})]])
    assert llm.is_finished(res) is False


# ------------------------------------------------------------ errors
def test_http_error_status():
    with pytest.raises(IdemcoreAPIError) as exc:
        make_llm(Recorder(status=400)).generate_text("x")
    assert exc.value.status_code == 400
    assert "boom" in str(exc.value)


def test_retry_then_success():
    calls = {"n": 0}
    good = Recorder()

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(503, json={"error": "busy"})
        return good(request)

    llm = IdemcoreRagasLLM(api_key="k", max_retries=1, transport=httpx.MockTransport(handler))
    llm._retry_delay = lambda attempt: 0.0  # type: ignore[method-assign]
    assert llm.generate_text("x").generations[0][0].text.startswith("answer")
    assert calls["n"] == 2


def test_connection_error():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down")

    llm = IdemcoreRagasLLM(api_key="k", max_retries=0, transport=httpx.MockTransport(handler))
    with pytest.raises(IdemcoreAPIError):
        llm.generate_text("x")


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(200, text="not json"),
        httpx.Response(200, json=[1, 2]),
        httpx.Response(200, json={"choices": []}),
    ],
)
def test_bad_response_bodies(response):
    llm = IdemcoreRagasLLM(
        api_key="k", max_retries=0, transport=httpx.MockTransport(lambda r: response)
    )
    with pytest.raises(IdemcoreAPIError):
        llm.generate_text("x")


def test_close_clients():
    llm = make_llm(Recorder())
    llm.generate_text("x")
    llm.close()
    assert llm._client is None


# ------------------------------------------------------------ ledger / log
def test_receipt_log_path_jsonl(tmp_path):
    path = tmp_path / "logs" / "receipts.jsonl"
    llm = make_llm(Recorder(receipt=make_receipt()), receipt_log_path=path)
    llm.generate_text("a")
    llm.generate_text("b", n=2)
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(lines) == 3
    assert [line["request_index"] for line in lines] == [0, 1, 2]
    for line in lines:
        assert line["receipt"] == make_receipt()
        assert verify_receipt(line["receipt"], expected_sha256=line["receipt_sha256"]).valid


def test_ledger_properties_and_clear():
    llm = make_llm(Recorder(receipt=make_receipt(1)))
    llm.generate_text("a")
    assert isinstance(llm.ledger, ReceiptLedger)
    assert llm.last_receipt_entry.receipt == make_receipt(1)
    assert llm.receipt_entries[0].model == "qwen3-30b-a3b-fp8"
    assert len(llm.ledger) == 1
    llm.clear_receipts()
    assert llm.receipts == []
    assert llm.last_receipt is None


def test_ledger_thread_safety():
    llm = make_llm(Recorder(receipt=make_receipt()))
    threads = [threading.Thread(target=llm.generate_text, args=("x",)) for _ in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(llm.receipts) == 16
    assert len({e.response_id for e in llm.receipt_entries}) == 16


def test_shared_ledger():
    ledger = ReceiptLedger()
    make_llm(Recorder(receipt=make_receipt()), ledger=ledger).generate_text("x")
    assert len(ledger) == 1


# ------------------------------------------------------------ verify_receipt
def test_verify_receipt_valid():
    result = verify_receipt(make_receipt())
    assert result.valid and result.signature_verified
    assert verify_receipt(make_receipt(), public_key=PUB_B64).valid
    assert verify_receipt(
        make_receipt(), expected_sha256=compute_receipt_sha256(make_receipt())
    ).valid


def test_verify_receipt_tampered():
    receipt = make_receipt()
    receipt["seq"] = 99
    assert not verify_receipt(receipt).valid


def test_verify_receipt_wrong_key_and_hash():
    other_pub = base64.b64encode(OTHER_KEY.public_key().public_bytes_raw()).decode()
    assert verify_receipt(make_receipt(), public_key=other_pub).reason == "invalid_signature"
    assert verify_receipt(make_receipt(), expected_sha256="00" * 32).reason == "sha256_mismatch"


@pytest.mark.parametrize("bad", [None, {}, "text", 5])
def test_verify_receipt_missing_or_malformed(bad):
    assert not verify_receipt(bad).valid


def test_verify_receipt_missing_signature():
    receipt = make_receipt()
    receipt.pop("signature")
    assert verify_receipt(receipt).reason == "missing_signature"


# ------------------------------------------------------------ metric
def envelope():
    r = make_receipt()
    return {"receipt": r, "receipt_sha256": compute_receipt_sha256(r)}


class Sample:
    def __init__(self, metadata):
        self.metadata = metadata


def test_metric_from_llm_result():
    llm = make_llm(Recorder(receipt=make_receipt()))
    result = llm.generate_text("x")
    metric = ReceiptVerificationMetric()
    assert metric.single_turn_score(result) == 1.0
    assert "verified" in metric.last_reason


def test_metric_sample_metadata_and_mapping():
    metric = ReceiptVerificationMetric()
    assert metric.score({"metadata": {"idemcore_receipt": envelope()}}) == 1.0
    assert metric.score(Sample({"idemcore_receipt": make_receipt()})) == 1.0
    assert metric.score({"idemcore_receipt": envelope()}) == 1.0
    assert metric.score({"llm_output": {"idemcore_receipt": envelope()}}) == 1.0
    assert metric.score(make_receipt()) == 1.0


def test_metric_attached_llm_and_ledger():
    llm = make_llm(Recorder(receipt=make_receipt()))
    llm.generate_text("x")
    assert ReceiptVerificationMetric(llm=llm).score({"user_input": "q"}) == 1.0
    assert ReceiptVerificationMetric(ledger=llm.ledger).score(None) == 1.0


def test_metric_missing_fails_closed():
    metric = ReceiptVerificationMetric()
    assert metric.score({"user_input": "q"}) == 0.0
    assert "missing_receipt" in metric.last_reason
    assert metric.score(None) == 0.0
    assert metric.score(Sample({})) == 0.0


def test_metric_malformed_fails_closed():
    metric = ReceiptVerificationMetric()
    assert metric.score({"idemcore_receipt": "not-a-receipt"}) == 0.0
    assert "malformed_receipt" in metric.last_reason
    assert metric.score({"idemcore_receipt": {"receipt": 5}}) == 0.0


def test_metric_tampered_fails_closed():
    receipt = make_receipt()
    receipt["model"] = "tampered"
    metric = ReceiptVerificationMetric()
    assert metric.score({"idemcore_receipt": receipt}) == 0.0
    assert "invalid_signature" in metric.last_reason


def test_metric_envelope_digest_mismatch():
    env = envelope()
    env["receipt_sha256"] = "11" * 32
    assert ReceiptVerificationMetric().score({"idemcore_receipt": env}) == 0.0


def test_metric_public_key():
    other_pub = base64.b64encode(OTHER_KEY.public_key().public_bytes_raw()).decode()
    assert ReceiptVerificationMetric(public_key=PUB_B64).score(make_receipt()) == 1.0
    assert ReceiptVerificationMetric(public_key=other_pub).score(make_receipt()) == 0.0


async def test_metric_async_methods():
    metric = ReceiptVerificationMetric()
    assert await metric.single_turn_ascore({"idemcore_receipt": envelope()}) == 1.0
    assert await metric.ascore({"idemcore_receipt": envelope()}) == 1.0
    assert await metric.single_turn_ascore({}) == 0.0
    assert await metric._single_turn_ascore({}) == 0.0


def test_assert_valid_receipt_pass_and_fail():
    result = assert_valid_receipt({"idemcore_receipt": envelope()})
    assert result.valid
    for bad in ({}, {"idemcore_receipt": "x"}, {"idemcore_receipt": None}):
        with pytest.raises(AssertionError):
            assert_valid_receipt(bad)
    tampered = make_receipt()
    tampered["seq"] = 42
    with pytest.raises(AssertionError, match="invalid_signature"):
        assert_valid_receipt(tampered)
