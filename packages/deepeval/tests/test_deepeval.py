"""Mocked unit tests for idemcore-deepeval."""

from __future__ import annotations

import base64
import json
import threading
from typing import Any

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from pydantic import BaseModel

import idemcore_deepeval as ide
from idemcore_deepeval import (
    IdemcoreAPIError,
    IdemcoreConfigError,
    IdemcoreDeepEvalLLM,
    IdemcoreSchemaError,
    ReceiptLedger,
    ReceiptMetric,
    assert_valid_receipt,
    compute_receipt_sha256,
    verify_receipt,
)
from idemcore_deepeval._compat import DeepEvalLLMBase, DeepEvalMetricBase
from idemcore_deepeval.receipts import canonical_receipt_bytes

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


class Verdict(BaseModel):
    score: float
    reason: str


class Recorder:
    def __init__(self, receipt: dict[str, Any] | None = None, status: int = 200) -> None:
        self.requests: list[dict[str, Any]] = []
        self.receipt = receipt
        self.status = status

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        self.requests.append({"url": str(request.url), "body": body, "headers": request.headers})
        if self.status != 200:
            return httpx.Response(self.status, json={"error": {"message": "boom"}})
        content = body["messages"][-1]["content"]
        if "response_format" in body:
            content = 'Here it is: {"score": 0.9, "reason": "ok"}'
        payload: dict[str, Any] = {
            "id": f"chatcmpl-{len(self.requests)}",
            "model": body["model"],
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content}}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
        }
        if self.receipt is not None:
            payload["idemcore_receipt"] = self.receipt
        return httpx.Response(200, json=payload)


def make_llm(recorder: Recorder, **kwargs: Any) -> IdemcoreDeepEvalLLM:
    kwargs.setdefault("api_key", "test-key")
    kwargs.setdefault("max_retries", 0)
    return IdemcoreDeepEvalLLM(
        transport=httpx.MockTransport(recorder),
        async_transport=httpx.MockTransport(recorder),
        **kwargs,
    )


class FakeCase:
    def __init__(self, additional_metadata: Any = None, metadata: Any = None) -> None:
        self.additional_metadata = additional_metadata
        self.metadata = metadata


# ------------------------------------------------------------------ basics
def test_subclasses_bases_and_defaults():
    llm = make_llm(Recorder())
    assert isinstance(llm, DeepEvalLLMBase)
    assert llm.model is llm
    assert llm.model_id == "qwen3-30b-a3b-fp8"
    assert llm.get_model_name() == "idemcore/qwen3-30b-a3b-fp8"
    assert llm.temperature == 0.0
    assert llm.endpoint == "https://api.idemcore.net/v1/chat/completions"


def test_sync_generate_records_receipt():
    receipt = make_receipt(1)
    rec = Recorder(receipt)
    llm = make_llm(rec)
    out = llm.generate("Judge this answer")
    assert out == "Judge this answer"
    req = rec.requests[0]
    assert req["url"] == "https://api.idemcore.net/v1/chat/completions"
    assert req["headers"]["authorization"] == "Bearer test-key"
    assert req["body"]["messages"] == [{"role": "user", "content": "Judge this answer"}]
    assert llm.last_receipt == receipt
    assert llm.last_receipt_entry.receipt_sha256 == compute_receipt_sha256(receipt)
    assert llm.last_receipt_entry.response_id == "chatcmpl-1"
    assert len(llm.receipts) == 1
    assert len(llm.receipt_entries) == 1
    assert llm.last_usage["total_tokens"] == 5
    llm.clear_receipts()
    assert llm.receipts == []
    assert llm.last_receipt is None


async def test_async_generate_records_receipt():
    receipt = make_receipt(2)
    rec = Recorder(receipt)
    llm = make_llm(rec, system_prompt="You are a judge.")
    out = await llm.a_generate("Async prompt")
    assert out == "Async prompt"
    assert rec.requests[0]["body"]["messages"][0] == {
        "role": "system",
        "content": "You are a judge.",
    }
    assert llm.last_receipt == receipt
    await llm.aclose()


def test_generate_with_schema_sync_and_payload():
    rec = Recorder(make_receipt(3))
    llm = make_llm(rec)
    parsed = llm.generate("Score it", schema=Verdict)
    assert isinstance(parsed, Verdict)
    assert parsed.score == 0.9
    rf = rec.requests[0]["body"]["response_format"]
    assert rf["type"] == "json_schema"
    assert rf["json_schema"]["name"] == "Verdict"
    assert "score" in rf["json_schema"]["schema"]["properties"]


async def test_a_generate_with_schema():
    llm = make_llm(Recorder(make_receipt(4)))
    parsed = await llm.a_generate("Score it", schema=Verdict)
    assert isinstance(parsed, Verdict)
    assert parsed.reason == "ok"


def test_schema_parse_failure_raises():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "not json"}}]},
        )

    llm = IdemcoreDeepEvalLLM(api_key="k", max_retries=0, transport=httpx.MockTransport(handler))
    with pytest.raises(IdemcoreSchemaError):
        llm.generate("x", schema=Verdict)


@pytest.mark.parametrize("model", ["qwen3-30b-a3b-fp8", "qwen3-coder-30b-a3b-fp8", "qwen3-vl-30b-a3b-fp8"])
def test_all_three_models(model: str):
    rec = Recorder()
    llm = make_llm(rec, model=model)
    llm.generate("hi")
    assert rec.requests[0]["body"]["model"] == model
    assert llm.get_model_name() == f"idemcore/{model}"


def test_strict_models_rejects_unknown():
    with pytest.raises(IdemcoreConfigError):
        IdemcoreDeepEvalLLM("unknown-model", api_key="k", strict_models=True)
    llm = IdemcoreDeepEvalLLM("custom-model", api_key="k")
    assert llm.model_id == "custom-model"


def test_temperature_always_zero():
    rec = Recorder()
    llm = make_llm(
        rec,
        temperature=0.9,
        extra_body={"temperature": 0.7, "top_p": 1},
        top_k=5,
    )
    llm.generate("a", temperature=1.5)
    body = rec.requests[0]["body"]
    assert body["temperature"] == 0.0
    assert body["top_p"] == 1
    assert body["top_k"] == 5
    assert llm.build_payload("b")["temperature"] == 0.0


async def test_async_temperature_always_zero():
    rec = Recorder()
    llm = make_llm(rec, temperature=0.4)
    await llm.a_generate("a", temperature=0.8)
    assert rec.requests[0]["body"]["temperature"] == 0.0


def test_max_tokens_and_stop():
    rec = Recorder()
    llm = make_llm(rec, max_tokens=64, stop="END")
    llm.generate("a")
    assert rec.requests[0]["body"]["max_tokens"] == 64
    assert rec.requests[0]["body"]["stop"] == ["END"]
    llm.generate("b", max_tokens=8, stop=["X", "Y"])
    assert rec.requests[1]["body"]["max_tokens"] == 8
    assert rec.requests[1]["body"]["stop"] == ["X", "Y"]
    with pytest.raises(IdemcoreConfigError):
        IdemcoreDeepEvalLLM(api_key="k", max_tokens=0)


def test_base_url_and_env(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("IDEMCORE_BASE_URL", "https://example.test/v1/")
    llm = IdemcoreDeepEvalLLM(api_key="k")
    assert llm.endpoint == "https://example.test/v1/chat/completions"
    llm2 = IdemcoreDeepEvalLLM(api_key="k", base_url="https://other.test/v1/chat/completions")
    assert llm2.endpoint == "https://other.test/v1/chat/completions"


def test_missing_api_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("IDEMCORE_API_KEY", raising=False)
    llm = IdemcoreDeepEvalLLM(transport=httpx.MockTransport(Recorder()))
    with pytest.raises(IdemcoreConfigError):
        llm.generate("a")


def test_env_api_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("IDEMCORE_API_KEY", "env-key")
    rec = Recorder()
    llm = IdemcoreDeepEvalLLM(max_retries=0, transport=httpx.MockTransport(rec))
    llm.generate("a")
    assert rec.requests[0]["headers"]["authorization"] == "Bearer env-key"


def test_http_error_raises():
    llm = make_llm(Recorder(status=401))
    with pytest.raises(IdemcoreAPIError) as info:
        llm.generate("a")
    assert info.value.status_code == 401
    assert "boom" in str(info.value)


async def test_async_http_error_raises():
    llm = make_llm(Recorder(status=400))
    with pytest.raises(IdemcoreAPIError):
        await llm.a_generate("a")


def test_retry_on_503(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("idemcore_deepeval.llm.time.sleep", lambda s: None)
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(503, json={"error": "busy"})
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    llm = IdemcoreDeepEvalLLM(api_key="k", max_retries=1, transport=httpx.MockTransport(handler))
    assert llm.generate("a") == "ok"
    assert calls["n"] == 2


def test_injected_http_client():
    rec = Recorder(make_receipt(5))
    client = httpx.Client(transport=httpx.MockTransport(rec))
    llm = IdemcoreDeepEvalLLM(api_key="k", http_client=client)
    assert llm.generate("a") == "a"
    llm.close()  # does not close an injected client
    assert not client.is_closed
    client.close()


def test_no_receipt_in_response():
    llm = make_llm(Recorder(None))
    assert llm.generate("a") == "a"
    assert llm.last_receipt is None


def test_receipt_from_header():
    receipt = make_receipt(6)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "h"}}]},
            headers={"x-idemcore-receipt": json.dumps(receipt)},
        )

    llm = IdemcoreDeepEvalLLM(api_key="k", transport=httpx.MockTransport(handler))
    llm.generate("a")
    assert llm.last_receipt == receipt


# ------------------------------------------------------------- JSONL logging
def test_receipt_log_path(tmp_path):
    receipt = make_receipt(7)
    path = tmp_path / "logs" / "receipts.jsonl"
    llm = make_llm(Recorder(receipt), receipt_log_path=path)
    llm.generate("a")
    llm.generate("b")
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(lines) == 2
    assert lines[0]["receipt"] == receipt
    assert lines[0]["receipt_sha256"] == compute_receipt_sha256(receipt)
    assert lines[0]["model"] == "qwen3-30b-a3b-fp8"
    assert [line["request_index"] for line in lines] == [0, 1]


async def test_receipt_log_path_async_without_receipt(tmp_path):
    path = tmp_path / "receipts.jsonl"
    llm = make_llm(Recorder(None), receipt_log_path=path)
    await llm.a_generate("a")
    line = json.loads(path.read_text().splitlines()[0])
    assert line["receipt"] is None
    assert line["receipt_sha256"] is None


def test_concurrent_ledger_and_log(tmp_path):
    path = tmp_path / "receipts.jsonl"
    counter = {"n": 0}
    lock = threading.Lock()

    def handler(request: httpx.Request) -> httpx.Response:
        with lock:
            counter["n"] += 1
            n = counter["n"]
        return httpx.Response(
            200,
            json={
                "id": f"r{n}",
                "choices": [{"message": {"content": "c"}}],
                "idemcore_receipt": make_receipt(n),
            },
        )

    llm = IdemcoreDeepEvalLLM(
        api_key="k", transport=httpx.MockTransport(handler), receipt_log_path=path
    )
    threads = [threading.Thread(target=llm.generate, args=(f"p{i}",)) for i in range(24)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(llm.receipts) == 24
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(lines) == 24
    assert sorted(line["request_index"] for line in lines) == list(range(24))
    assert all(verify_receipt(r).valid for r in llm.receipts)


def test_shared_ledger():
    ledger = ReceiptLedger()
    a = make_llm(Recorder(make_receipt(1)), ledger=ledger)
    b = make_llm(Recorder(make_receipt(2)), ledger=ledger)
    a.generate("a")
    b.generate("b")
    assert len(ledger) == 2
    assert a.ledger is b.ledger


# ----------------------------------------------------------- verification
def test_verify_receipt_offline():
    receipt = make_receipt(8)
    assert verify_receipt(receipt).valid
    assert verify_receipt(receipt, public_key=PUB_B64).valid
    tampered = {**receipt, "seq": 99}
    result = verify_receipt(tampered)
    assert not result.valid and result.reason == "invalid_signature"
    wrong_key = base64.b64encode(OTHER_KEY.public_key().public_bytes_raw()).decode()
    assert not verify_receipt(receipt, public_key=wrong_key).valid
    assert verify_receipt(receipt, expected_sha256="00" * 32).reason == "sha256_mismatch"
    assert verify_receipt(None).reason == "missing_receipt"


# ------------------------------------------------------------- metric
def test_metric_subclasses_base():
    metric = ReceiptMetric()
    assert isinstance(metric, DeepEvalMetricBase)
    assert metric.threshold == 1.0


def test_metric_passes_on_valid_receipt_in_additional_metadata():
    receipt = make_receipt(9)
    case = FakeCase(additional_metadata={"idemcore_receipt": receipt})
    metric = ReceiptMetric(public_key=PUB_B64)
    assert metric.measure(case) == 1.0
    assert metric.score == 1.0
    assert metric.success is True
    assert metric.is_successful() is True
    assert metric.error is None
    assert "verified" in metric.reason


async def test_metric_a_measure_passes_on_metadata():
    case = FakeCase(metadata={"idemcore_receipt": make_receipt(10)})
    metric = ReceiptMetric()
    assert await metric.a_measure(case) == 1.0
    assert metric.is_successful()


@pytest.mark.parametrize(
    "case",
    [
        FakeCase(),
        FakeCase(additional_metadata={}),
        FakeCase(additional_metadata={"idemcore_receipt": None}),
        {"input": "x"},
        None,
    ],
)
def test_metric_fails_closed_on_missing(case: Any):
    metric = ReceiptMetric()
    assert metric.measure(case) == 0.0
    assert metric.success is False
    assert metric.is_successful() is False
    assert "missing_receipt" in metric.reason


def test_metric_fails_closed_on_malformed():
    metric = ReceiptMetric()
    assert metric.measure(FakeCase(additional_metadata={"idemcore_receipt": "oops"})) == 0.0
    assert "malformed_receipt" in metric.reason
    metric.measure(FakeCase(additional_metadata={"idemcore_receipt": {"model": "m"}}))
    assert metric.score == 0.0
    assert "missing_signature" in metric.reason


async def test_metric_a_measure_fails_on_tampered():
    tampered = {**make_receipt(11), "output_sha256": "ff" * 32}
    metric = ReceiptMetric()
    assert await metric.a_measure({"idemcore_receipt": tampered}) == 0.0
    assert metric.success is False
    assert "invalid_signature" in metric.reason


def test_metric_checks_expected_sha_from_metadata():
    receipt = make_receipt(12)
    ok = FakeCase(
        additional_metadata={
            "idemcore_receipt": receipt,
            "receipt_sha256": compute_receipt_sha256(receipt),
        }
    )
    bad = FakeCase(
        additional_metadata={"idemcore_receipt": receipt, "idemcore_receipt_sha256": "00" * 32}
    )
    assert ReceiptMetric().measure(ok) == 1.0
    metric = ReceiptMetric()
    assert metric.measure(bad) == 0.0
    assert "sha256_mismatch" in metric.reason


def test_metric_falls_back_to_llm_and_ledger():
    llm = make_llm(Recorder(make_receipt(13)))
    llm.generate("a")
    metric = ReceiptMetric(llm=llm)
    assert metric.measure(FakeCase()) == 1.0
    ledger = ReceiptLedger()
    assert ReceiptMetric(ledger=ledger).measure(FakeCase()) == 0.0
    ledger.record(make_receipt(14))
    assert ReceiptMetric(ledger=ledger).measure(FakeCase()) == 1.0
    assert ReceiptMetric().measure(llm) == 1.0


def test_metric_wrong_public_key_fails():
    wrong = base64.b64encode(OTHER_KEY.public_key().public_bytes_raw()).decode()
    metric = ReceiptMetric(public_key=wrong)
    assert metric.measure({"idemcore_receipt": make_receipt(15)}) == 0.0


def test_metric_resets_between_cases():
    metric = ReceiptMetric()
    metric.measure(FakeCase())
    assert metric.score == 0.0
    metric.measure({"idemcore_receipt": make_receipt(16)})
    assert metric.score == 1.0 and metric.success is True


# ------------------------------------------------------- assert helper
def test_assert_valid_receipt_pass():
    receipt = make_receipt(17)
    result = assert_valid_receipt(receipt, PUB_B64)
    assert result.valid
    assert assert_valid_receipt(FakeCase(additional_metadata={"idemcore_receipt": receipt})).valid


@pytest.mark.parametrize(
    "target",
    [
        None,
        {},
        {"idemcore_receipt": "bad"},
        lambda: {**make_receipt(18), "seq": -1},
    ],
)
def test_assert_valid_receipt_fail(target: Any):
    value = target() if callable(target) else target
    with pytest.raises(AssertionError, match="Idemcore receipt verification failed"):
        assert_valid_receipt(value)


def test_assert_valid_receipt_with_llm():
    llm = make_llm(Recorder(make_receipt(19)))
    with pytest.raises(AssertionError):
        assert_valid_receipt(llm)
    llm.generate("x")
    assert assert_valid_receipt(llm).valid


def test_package_exports():
    assert ide.__version__ == "0.1.0"
    assert set(ide.SUPPORTED_MODELS) == {
        "qwen3-30b-a3b-fp8",
        "qwen3-coder-30b-a3b-fp8",
        "qwen3-vl-30b-a3b-fp8",
    }
