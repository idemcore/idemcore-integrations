"""Mocked unit tests for idemcore-langfuse (offline, without the langfuse package)."""

from __future__ import annotations

import base64
import json
import threading
from typing import Any

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

import idemcore_langfuse as il
from idemcore_langfuse import (
    FallbackLangfuseClient,
    IdemcoreAPIError,
    IdemcoreConfigError,
    IdemcoreLangfuseClient,
    IdemcoreReceiptError,
    ReceiptLedger,
    compute_receipt_sha256,
    record_receipt_on_generation,
    sanitize_metadata,
    verify_receipt,
)
from idemcore_langfuse._langfuse import LANGFUSE_AVAILABLE
from idemcore_langfuse.receipts import canonical_receipt_bytes

KEY = Ed25519PrivateKey.generate()
PUB_B64 = base64.b64encode(KEY.public_key().public_bytes_raw()).decode()
OTHER_KEY = Ed25519PrivateKey.generate()
DUMMY_KEY = "test-secret-key-value"


def make_receipt(n: int = 1, **extra: Any) -> dict[str, Any]:
    payload = {
        "model": "qwen3-30b-a3b-fp8",
        "seq": n,
        "key_id": "idemcore-key-1",
        "output_sha256": f"{n:064x}",
        "public_key": PUB_B64,
        **extra,
    }
    sig = KEY.sign(canonical_receipt_bytes(payload))
    return {**payload, "signature": base64.b64encode(sig).decode()}


class Recorder:
    def __init__(
        self,
        receipt: Any = "default",
        status: int = 200,
        header_receipt: bool = False,
        fail_times: int = 0,
        body: Any = None,
    ) -> None:
        self.requests: list[dict[str, Any]] = []
        self.receipt = make_receipt() if receipt == "default" else receipt
        self.status = status
        self.header_receipt = header_receipt
        self.fail_times = fail_times
        self.body = body
        self.lock = threading.Lock()

    def __call__(self, request: httpx.Request) -> httpx.Response:
        payload_in = json.loads(request.content.decode())
        with self.lock:
            self.requests.append(
                {"url": str(request.url), "body": payload_in, "headers": request.headers}
            )
            index = len(self.requests)
        if index <= self.fail_times:
            return httpx.Response(503, json={"error": {"message": "busy"}})
        if self.status != 200:
            return httpx.Response(self.status, json={"error": {"message": "boom"}})
        if self.body is not None:
            return httpx.Response(200, content=self.body)
        content = payload_in["messages"][-1]["content"]
        payload: dict[str, Any] = {
            "id": f"chatcmpl-{index}",
            "model": payload_in["model"],
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": f"answer: {content}"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
        }
        headers = {}
        if self.receipt is not None:
            if self.header_receipt:
                headers["x-idemcore-receipt"] = json.dumps(self.receipt)
            else:
                payload["idemcore_receipt"] = self.receipt
        return httpx.Response(200, json=payload, headers=headers)


def make_client(recorder: Any, **kwargs: Any) -> IdemcoreLangfuseClient:
    kwargs.setdefault("api_key", DUMMY_KEY)
    kwargs.setdefault("max_retries", 0)
    if isinstance(recorder, Recorder):
        kwargs.setdefault("transport", httpx.MockTransport(recorder))
        kwargs.setdefault("async_transport", httpx.MockTransport(recorder))
    kwargs.setdefault("langfuse", FallbackLangfuseClient())
    return IdemcoreLangfuseClient(**kwargs)


def gen_of(client: IdemcoreLangfuseClient, index: int = -1) -> Any:
    return client.langfuse.generations[index]


def dump(obj: Any) -> str:
    return json.dumps(
        obj, default=lambda o: getattr(o, "to_dict", lambda: str(o))(), sort_keys=True
    )


# ------------------------------------------------------------------ basics
def test_version_and_exports():
    assert il.__version__ == "0.1.1"
    assert il.DEFAULT_BASE_URL == "https://api.idemcore.net/v1"
    assert il.SUPPORTED_MODELS == ("qwen3-30b-a3b-fp8", "qwen3-coder-30b-a3b-fp8", "qwen3-vl-30b-a3b-fp8")
    assert il.LANGFUSE_AVAILABLE is LANGFUSE_AVAILABLE


def test_default_client_uses_fallback():
    client = IdemcoreLangfuseClient(api_key=DUMMY_KEY)
    assert isinstance(client.langfuse, FallbackLangfuseClient)


def test_langfuse_available_flag_matches_environment():
    import importlib.util

    assert LANGFUSE_AVAILABLE is (importlib.util.find_spec("langfuse") is not None)


def test_defaults_and_endpoint():
    client = make_client(Recorder())
    assert client.model == "qwen3-30b-a3b-fp8"
    assert client.endpoint == "https://api.idemcore.net/v1/chat/completions"
    assert client.temperature == 0.0


def test_base_url_option_and_env(monkeypatch):
    client = make_client(Recorder(), base_url="https://example.test/v1/")
    assert client.endpoint == "https://example.test/v1/chat/completions"
    monkeypatch.setenv("IDEMCORE_BASE_URL", "https://env.test/v1")
    client = make_client(Recorder())
    assert client.endpoint == "https://env.test/v1/chat/completions"
    client = make_client(Recorder(), base_url="https://full.test/v1/chat/completions")
    assert client.endpoint == "https://full.test/v1/chat/completions"


def test_missing_api_key(monkeypatch):
    monkeypatch.delenv("IDEMCORE_API_KEY", raising=False)
    client = make_client(Recorder(), api_key=None)
    with pytest.raises(IdemcoreConfigError):
        client.chat("hi")


def test_api_key_from_env(monkeypatch):
    monkeypatch.setenv("IDEMCORE_API_KEY", DUMMY_KEY)
    rec = Recorder()
    client = make_client(rec, api_key=None)
    client.chat("hi")
    assert rec.requests[0]["headers"]["authorization"] == f"Bearer {DUMMY_KEY}"


def test_strict_models_rejects_unknown():
    with pytest.raises(IdemcoreConfigError):
        make_client(Recorder(), model="other-model", strict_models=True)


def test_unknown_model_allowed_with_warning(caplog):
    client = make_client(Recorder(), model="other-model")
    assert client.model == "other-model"


# ------------------------------------------------------------ request shape
def test_chat_request_shape_and_temperature_enforced():
    rec = Recorder()
    client = make_client(rec, temperature=0.9, extra_body={"temperature": 0.7, "top_p": 0.5})
    result = client.chat("hello", temperature=0.4, extra_body={"temperature": 1.0})
    req = rec.requests[0]
    assert req["url"] == "https://api.idemcore.net/v1/chat/completions"
    assert req["body"]["temperature"] == 0.0
    assert req["body"]["model"] == "qwen3-30b-a3b-fp8"
    assert req["body"]["messages"] == [{"role": "user", "content": "hello"}]
    assert req["body"]["stream"] is False
    assert req["body"]["top_p"] == 0.5
    assert req["headers"]["user-agent"].startswith("idemcore-langfuse/")
    assert result.content == "answer: hello"
    assert result.receipt_verified
    assert result.response_id == "chatcmpl-1"
    assert result.finish_reason == "stop"
    assert result.usage == {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}


@pytest.mark.parametrize("model", ["qwen3-30b-a3b-fp8", "qwen3-coder-30b-a3b-fp8", "qwen3-vl-30b-a3b-fp8"])
def test_all_hosted_models(model):
    rec = Recorder()
    client = make_client(rec)
    result = client.chat("hi", model=model)
    assert rec.requests[0]["body"]["model"] == model
    assert result.model == model
    assert gen_of(client).fields["model"] == model


def test_stop_max_tokens_and_system_prompt():
    rec = Recorder()
    client = make_client(rec, system_prompt="Be brief.", max_tokens=16)
    client.chat([{"role": "user", "content": "q"}], stop="END")
    body = rec.requests[0]["body"]
    assert body["stop"] == ["END"]
    assert body["max_tokens"] == 16
    assert body["messages"][0] == {"role": "system", "content": "Be brief."}


def test_invalid_max_tokens():
    with pytest.raises(IdemcoreConfigError):
        make_client(Recorder(), max_tokens=0)


async def test_achat_request_and_recording():
    rec = Recorder()
    client = make_client(rec)
    result = await client.achat("async hello", temperature=0.8)
    assert rec.requests[0]["body"]["temperature"] == 0.0
    assert result.content == "answer: async hello"
    assert result.receipt_verified
    gen = gen_of(client)
    assert gen.metadata["idemcore_receipt_verified"] is True
    assert gen.scores[0]["value"] == 1.0
    await client.aclose()


# ---------------------------------------------------------- langfuse output
def test_generation_metadata_and_score_verified():
    receipt = make_receipt()
    client = make_client(Recorder(receipt=receipt))
    result = client.chat("hello")
    lf = client.langfuse
    assert len(lf.traces) == 1
    assert len(lf.generations) == 1
    gen = lf.generations[0]
    assert gen.trace_id == lf.traces[0].id
    assert gen.metadata["idemcore_receipt_present"] is True
    assert gen.metadata["idemcore_receipt_sha256"] == compute_receipt_sha256(receipt)
    assert gen.metadata["idemcore_receipt_verified"] is True
    assert gen.metadata["idemcore_receipt_key_id"] == "idemcore-key-1"
    assert "idemcore_receipt_reason" not in gen.metadata
    assert len(gen.scores) == 1
    score = gen.scores[0]
    assert score["name"] == "idemcore_receipt_verified"
    assert score["value"] == 1.0
    assert score["comment"] is None
    assert gen.ended
    assert gen.fields["output"] == "answer: hello"
    assert gen.fields["usage"]["input"] == 3
    assert gen.fields["model_parameters"]["temperature"] == 0.0
    assert result.generation is gen
    assert result.trace is lf.traces[0]


def test_missing_receipt_records_zero_score():
    client = make_client(Recorder(receipt=None))
    result = client.chat("hello")
    assert not result.receipt_verified
    assert result.verification.reason == "missing_receipt"
    gen = gen_of(client)
    assert gen.metadata["idemcore_receipt_present"] is False
    assert gen.metadata["idemcore_receipt_verified"] is False
    assert gen.metadata["idemcore_receipt_sha256"] is None
    assert gen.metadata["idemcore_receipt_reason"] == "missing_receipt"
    assert gen.scores[0]["value"] == 0.0
    assert "missing_receipt" in gen.scores[0]["comment"]


def test_tampered_receipt_records_zero_score():
    receipt = make_receipt()
    receipt["output_sha256"] = "f" * 64
    client = make_client(Recorder(receipt=receipt))
    result = client.chat("hello")
    assert not result.receipt_verified
    gen = gen_of(client)
    assert gen.metadata["idemcore_receipt_present"] is True
    assert gen.metadata["idemcore_receipt_verified"] is False
    assert gen.scores[0]["value"] == 0.0
    assert result.verification.reason == "invalid_signature"


def test_malformed_receipt_records_zero_score():
    receipt = {"model": "qwen3-30b-a3b-fp8", "signature": "not-a-signature"}
    client = make_client(Recorder(receipt=receipt))
    result = client.chat("hello")
    assert not result.receipt_verified
    gen = gen_of(client)
    assert gen.metadata["idemcore_receipt_verified"] is False
    assert gen.scores[0]["value"] == 0.0


def test_wrong_public_key_pin_fails():
    other_pub = OTHER_KEY.public_key().public_bytes_raw()
    client = make_client(Recorder(), public_key=other_pub)
    result = client.chat("hello")
    assert not result.receipt_verified
    assert gen_of(client).scores[0]["value"] == 0.0


def test_receipt_from_header():
    client = make_client(Recorder(header_receipt=True))
    result = client.chat("hello")
    assert result.receipt_verified
    assert gen_of(client).metadata["idemcore_receipt_verified"] is True


def test_sha256_mismatch_fails():
    receipt = make_receipt()
    receipt["receipt_sha256"] = "0" * 64
    result = make_client(Recorder(receipt=receipt)).chat("hello")
    assert not result.receipt_verified
    assert result.verification.reason == "sha256_mismatch"


@pytest.mark.parametrize("receipt", [None, {"bad": "receipt"}])
def test_strict_receipts_records_then_raises(receipt):
    client = make_client(Recorder(receipt=receipt), strict_receipts=True)
    with pytest.raises(IdemcoreReceiptError) as info:
        client.chat("hello")
    assert info.value.verification is not None
    gen = gen_of(client)
    assert gen.metadata["idemcore_receipt_verified"] is False
    assert gen.scores[0]["value"] == 0.0
    assert gen.ended
    assert gen.fields["level"] == "ERROR"
    assert gen.fields["status_message"] == "receipt_verification_failed"


def test_strict_receipts_tampered_raises():
    receipt = make_receipt()
    receipt["seq"] = 99
    client = make_client(Recorder(receipt=receipt), strict_receipts=True)
    with pytest.raises(IdemcoreReceiptError):
        client.chat("hello")
    assert gen_of(client).scores[0]["value"] == 0.0


def test_strict_receipts_valid_passes():
    client = make_client(Recorder(), strict_receipts=True)
    assert client.chat("hello").receipt_verified


async def test_strict_receipts_async_raises():
    client = make_client(Recorder(receipt=None), strict_receipts=True)
    with pytest.raises(IdemcoreReceiptError):
        await client.achat("hello")
    assert gen_of(client).scores[0]["value"] == 0.0


def test_verify_receipts_disabled():
    client = make_client(Recorder(), verify_receipts=False)
    client.chat("hello")
    gen = gen_of(client)
    assert gen.metadata["idemcore_receipt_present"] is True
    assert gen.metadata["idemcore_receipt_verified"] is None
    assert gen.scores == []


def test_existing_trace_and_generation():
    lf = FallbackLangfuseClient()
    parent = lf.trace(name="pipeline")
    client = make_client(Recorder(), langfuse=lf)
    result = client.chat("hello", trace=parent)
    assert result.trace is parent
    assert len(lf.traces) == 1
    assert result.generation.parent is parent
    existing = parent.generation(name="manual")
    result = client.chat("again", generation=existing)
    assert result.generation is existing
    assert existing.metadata["idemcore_receipt_verified"] is True
    assert len(lf.traces) == 1


def test_custom_metadata_is_sanitized():
    client = make_client(Recorder(), metadata={"team": "eval", "api_key": DUMMY_KEY})
    client.chat("hello", metadata={"run": 3, "authorization": "Bearer abc"})
    meta = gen_of(client).metadata
    assert meta["team"] == "eval"
    assert meta["run"] == 3
    assert "api_key" not in meta
    assert "authorization" not in meta


def test_api_error_marks_generation_error():
    client = make_client(Recorder(status=401))
    with pytest.raises(IdemcoreAPIError) as info:
        client.chat("hello")
    assert info.value.status_code == 401
    gen = gen_of(client)
    assert gen.fields["level"] == "ERROR"
    assert gen.fields["status_message"] == "Idemcore API error 401"


def test_retry_on_transient_error():
    rec = Recorder(fail_times=1)
    client = make_client(rec, max_retries=2)
    assert client.chat("hello").receipt_verified
    assert len(rec.requests) == 2


def test_non_json_response():
    client = make_client(Recorder(body=b"not json"))
    with pytest.raises(IdemcoreAPIError):
        client.chat("hello")


def test_flush_and_context_manager():
    lf = FallbackLangfuseClient()
    with make_client(Recorder(), langfuse=lf) as client:
        client.chat("hello")
        client.flush()
    assert lf.flush_count == 1


# ------------------------------------------------------------ no leakage
def test_no_secret_leakage_into_langfuse():
    receipt = make_receipt()
    lf = FallbackLangfuseClient()
    client = make_client(Recorder(receipt=receipt), langfuse=lf, api_key=DUMMY_KEY)
    client.chat("hello")
    bad = make_receipt()
    bad["seq"] = 5
    client2 = make_client(Recorder(receipt=bad), langfuse=lf, strict_receipts=True)
    with pytest.raises(IdemcoreReceiptError):
        client2.chat("hello")
    client3 = make_client(Recorder(status=500), langfuse=lf)
    with pytest.raises(IdemcoreAPIError):
        client3.chat("hello")
    text = " ".join(
        [dump([t.to_dict() for t in lf.traces])]
        + [dump([g.to_dict() for g in lf.generations])]
        + [dump(lf.scores)]
    )
    for secret in (
        DUMMY_KEY,
        "Bearer",
        "authorization",
        "Authorization",
        receipt["signature"],
        bad["signature"],
        PUB_B64,
        "public_key",
    ):
        assert secret not in text, secret


def test_sanitize_metadata_removes_sensitive_fields():
    data = {
        "api_key": "x",
        "Authorization": "Bearer y",
        "signature": "s",
        "public_key": "p",
        "internal_compute": {"a": 1},
        "note": "Bearer abc123",
        "nested": {"secret_token": "t", "ok": 1},
        "keep": "value",
    }
    clean = sanitize_metadata(data)
    assert clean == {"note": "[redacted]", "nested": {"ok": 1}, "keep": "value"}


# ------------------------------------------------ record_receipt_on_generation
def test_record_helper_on_fallback_generation():
    lf = FallbackLangfuseClient()
    gen = lf.trace(name="t").generation(name="g")
    receipt = make_receipt()
    res = record_receipt_on_generation(gen, receipt)
    assert res.valid
    assert gen.metadata["idemcore_receipt_sha256"] == compute_receipt_sha256(receipt)
    assert gen.scores[0]["value"] == 1.0


def test_record_helper_creates_generation_on_trace():
    lf = FallbackLangfuseClient()
    trace = lf.trace(name="t")
    res = record_receipt_on_generation(None, None, trace=trace)
    assert not res.valid
    assert len(trace.children) == 1
    assert trace.children[0].scores[0]["value"] == 0.0


class V2Generation:
    """Mimics a Langfuse v2 generation client object."""

    def __init__(self) -> None:
        self.id = "gen-1"
        self.trace_id = "trace-1"
        self.updates: list[dict[str, Any]] = []

    def update(self, **kwargs: Any) -> V2Generation:
        self.updates.append(kwargs)
        return self

    def end(self, **kwargs: Any) -> V2Generation:
        return self.update(**kwargs)


class V2Trace:
    def __init__(self) -> None:
        self.id = "trace-1"
        self.generations: list[V2Generation] = []
        self.scores: list[dict[str, Any]] = []

    def generation(self, **kwargs: Any) -> V2Generation:
        gen = V2Generation()
        self.generations.append(gen)
        return gen

    def score(self, **kwargs: Any) -> None:
        self.scores.append(kwargs)


class V2Client:
    def __init__(self) -> None:
        self.traces: list[V2Trace] = []
        self.scores: list[dict[str, Any]] = []
        self.flushed = 0

    def trace(self, **kwargs: Any) -> V2Trace:
        trace = V2Trace()
        self.traces.append(trace)
        return trace

    def score(self, **kwargs: Any) -> None:
        self.scores.append(kwargs)

    def flush(self) -> None:
        self.flushed += 1


def test_duck_typed_v2_client():
    lf = V2Client()
    rec = Recorder()
    client = make_client(rec, langfuse=lf)
    result = client.chat("hello")
    assert result.receipt_verified
    gen = lf.traces[0].generations[0]
    merged: dict[str, Any] = {}
    for upd in gen.updates:
        merged.update(upd.get("metadata", {}))
    assert merged["idemcore_receipt_verified"] is True
    assert merged["idemcore_receipt_key_id"] == "idemcore-key-1"
    assert lf.traces[0].scores[0]["name"] == "idemcore_receipt_verified"
    assert lf.traces[0].scores[0]["value"] == 1.0
    client.flush()
    assert lf.flushed == 1


def test_duck_typed_v2_client_failure_score_comment():
    lf = V2Client()
    client = make_client(Recorder(receipt=None), langfuse=lf)
    client.chat("hello")
    score = lf.traces[0].scores[0]
    assert score["value"] == 0.0
    assert "missing_receipt" in score["comment"]


def test_record_helper_falls_back_to_client_score():
    class NoScoreGeneration:
        def __init__(self) -> None:
            self.id = "g"
            self.trace_id = "t"
            self.metadata: dict[str, Any] = {}

    class ScoreClient:
        def __init__(self) -> None:
            self.scores: list[dict[str, Any]] = []

        def score(self, **kwargs: Any) -> None:
            self.scores.append(kwargs)

    gen = NoScoreGeneration()
    lf = ScoreClient()
    record_receipt_on_generation(gen, make_receipt(), langfuse=lf)
    assert gen.metadata["idemcore_receipt_verified"] is True
    assert lf.scores[0]["value"] == 1.0
    assert lf.scores[0]["trace_id"] == "t"
    assert lf.scores[0]["observation_id"] == "g"


def test_record_helper_on_dict():
    target: dict[str, Any] = {"metadata": {"a": 1}}
    record_receipt_on_generation(target, make_receipt())
    assert target["metadata"]["a"] == 1
    assert target["metadata"]["idemcore_receipt_verified"] is True
    assert target["scores"][0]["value"] == 1.0


def test_record_helper_expected_sha_and_extra_metadata():
    lf = FallbackLangfuseClient()
    gen = lf.generation(name="g")
    res = record_receipt_on_generation(
        gen, make_receipt(), extra_metadata={"step": "judge", "api_key": "x"}
    )
    assert res.valid
    assert gen.metadata["step"] == "judge"
    assert "api_key" not in gen.metadata


# ------------------------------------------------------------------ ledger
def test_ledger_and_jsonl(tmp_path):
    log = tmp_path / "sub" / "receipts.jsonl"
    client = make_client(Recorder(), receipt_log_path=log)
    client.chat("one")
    client.chat("two")
    assert len(client.ledger) == 2
    assert len(client.receipts) == 2
    assert client.last_receipt is not None
    assert client.last_receipt_entry is not None
    lines = log.read_text().strip().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[1])["receipt_verified"] is True
    client.clear_receipts()
    assert len(client.ledger) == 0


def test_ledger_thread_safety():
    ledger = ReceiptLedger()

    def worker() -> None:
        for i in range(50):
            ledger.record(make_receipt(i))

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(ledger) == 200


def test_concurrent_chat_calls():
    client = make_client(Recorder())
    threads = [threading.Thread(target=client.chat, args=("hi",)) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(client.ledger) == 8
    assert len(client.langfuse.generations) == 8
    client.close()


def test_verify_receipt_offline():
    receipt = make_receipt()
    assert verify_receipt(receipt).valid
    assert verify_receipt(None).reason == "missing_receipt"
    bad = dict(receipt, signature=base64.b64encode(b"\0" * 64).decode())
    assert not verify_receipt(bad).valid
