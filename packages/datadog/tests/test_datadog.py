"""Mocked unit tests for idemcore-datadog (offline, no network, no Datadog credentials)."""

from __future__ import annotations

import base64
import json
import subprocess
import sys
import threading
from typing import Any

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

import idemcore_datadog as idd
from idemcore_datadog import (
    AsyncIdemcoreDatadogClient,
    FallbackDatadogLLMObs,
    FallbackLLMSpan,
    HttpResponse,
    IdemcoreAPIError,
    IdemcoreConfigError,
    IdemcoreDatadogClient,
    IdemcoreReceiptError,
    NoOpDatadogLLMObs,
    ReceiptLedger,
    arecord_receipt_in_datadog,
    canonical_payload_path,
    compute_receipt_sha256,
    record_receipt_in_datadog,
    redacted_receipt,
    verify_receipt,
)
from idemcore_datadog import receipts as receipts_mod
from idemcore_datadog.receipts import canonical_receipt_bytes

KEY = Ed25519PrivateKey.generate()
PUB_B64 = base64.b64encode(KEY.public_key().public_bytes_raw()).decode()
DUMMY_KEY = "test-idemcore-secret-value"
DUMMY_DD = "dd-test-datadog-secret-value"


def make_receipt(n: int = 1, **extra: Any) -> dict[str, Any]:
    payload = {
        "model": "qwen3-30b-a3b-fp8",
        "seq": n,
        "key_id": "idemcore-key-1",
        "receipt_id": f"rcpt-{n}",
        "chain_digest": f"{n + 100:064x}",
        "output_sha256": f"{n:064x}",
        "public_key": PUB_B64,
        **extra,
    }
    sig = KEY.sign(canonical_receipt_bytes(payload))
    return {**payload, "signature": base64.b64encode(sig).decode()}


class Recorder:
    """Sync transport callable standing in for the Idemcore API."""

    def __init__(
        self,
        receipt: Any = "default",
        status: int = 200,
        header_receipt: bool = False,
        fail_times: int = 0,
        reply: str | None = None,
    ) -> None:
        self.requests: list[dict[str, Any]] = []
        self.receipt = make_receipt() if receipt == "default" else receipt
        self.status = status
        self.header_receipt = header_receipt
        self.fail_times = fail_times
        self.reply = reply
        self.lock = threading.Lock()
        self.raise_times = 0

    def __call__(
        self, method: str, url: str, headers: Any, body: bytes | None, timeout: float
    ) -> HttpResponse:
        payload_in = json.loads(body.decode()) if body else {}
        lowered = {str(k).lower(): str(v) for k, v in dict(headers).items()}
        with self.lock:
            self.requests.append(
                {"method": method, "url": url, "body": payload_in, "headers": lowered}
            )
            if self.raise_times > 0:
                self.raise_times -= 1
                raise OSError("network down")
            index = len(self.requests)
        if index <= self.fail_times:
            return HttpResponse(503, {}, b'{"error":{"message":"busy"}}')
        if self.status != 200:
            msg = {"error": {"message": f"boom {DUMMY_KEY}"}}
            return HttpResponse(self.status, {}, json.dumps(msg).encode())
        content = payload_in["messages"][-1]["content"]
        text = self.reply if self.reply is not None else f"answer: {content}"
        payload: dict[str, Any] = {
            "id": f"chatcmpl-{index}",
            "model": payload_in["model"],
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
        }
        resp_headers: dict[str, str] = {}
        if self.receipt is not None:
            if self.header_receipt:
                resp_headers["x-idemcore-receipt"] = json.dumps(self.receipt)
            else:
                payload["idemcore_receipt"] = self.receipt
        return HttpResponse(200, resp_headers, json.dumps(payload).encode())


class FakeLLMObs:
    """Duck-typed ddtrace LLMObs recording calls (keyword arguments like ddtrace)."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.spans: list[Any] = []

    def llm(
        self,
        model_name: str,
        name: str | None = None,
        model_provider: str | None = None,
        session_id: str | None = None,
        ml_app: str | None = None,
    ) -> Any:
        self.calls.append(
            (
                "llm",
                {
                    "model_name": model_name,
                    "name": name,
                    "model_provider": model_provider,
                    "ml_app": ml_app,
                },
            )
        )
        outer = self

        class _CM:
            def __enter__(self) -> Any:
                span = PlainSpan()
                outer.spans.append(span)
                return span

            def __exit__(self, *exc: object) -> bool:
                return False

        return _CM()

    def annotate(self, span: Any = None, **kwargs: Any) -> None:
        self.calls.append(("annotate", {"span": span, **kwargs}))

    def submit_evaluation(self, **kwargs: Any) -> None:
        self.calls.append(("submit_evaluation", kwargs))

    def export_span(self, span: Any = None) -> dict[str, str]:
        return {"span_id": "abc", "trace_id": "def"}

    def named(self, name: str) -> list[dict[str, Any]]:
        return [kw for n, kw in self.calls if n == name]


class PlainSpan:
    """Plain ddtrace-style span with set_tag / set_tags."""

    def __init__(self) -> None:
        self.tags: dict[str, Any] = {}

    def set_tag(self, key: str, value: Any = None) -> None:
        self.tags[key] = value

    def set_tags(self, tags: dict[str, Any]) -> None:
        self.tags.update(tags)


class SetTagOnlySpan:
    def __init__(self) -> None:
        self.tags: dict[str, Any] = {}

    def set_tag(self, key: str, value: Any = None) -> None:
        self.tags[key] = value


def make_client(transport: Any, **kwargs: Any) -> IdemcoreDatadogClient:
    kwargs.setdefault("api_key", DUMMY_KEY)
    return IdemcoreDatadogClient(transport=transport, **kwargs)


def make_async_client(transport: Any, **kwargs: Any) -> AsyncIdemcoreDatadogClient:
    kwargs.setdefault("api_key", DUMMY_KEY)
    return AsyncIdemcoreDatadogClient(transport=transport, **kwargs)


def _dump(value: Any) -> str:
    return json.dumps(value, default=repr)


def _forbidden(receipt: dict[str, Any]) -> list[str]:
    return [DUMMY_KEY, DUMMY_DD, receipt["signature"], PUB_B64]


# ------------------------------------------------------------------ config
def test_version_and_exports() -> None:
    assert idd.__version__ == "0.1.0"
    for name in (
        "IdemcoreDatadogClient",
        "AsyncIdemcoreDatadogClient",
        "record_receipt_in_datadog",
        "FallbackDatadogLLMObs",
        "FallbackLLMSpan",
        "NoOpDatadogLLMObs",
        "ReceiptLedger",
        "verify_receipt",
    ):
        assert name in idd.__all__
        assert hasattr(idd, name)


def test_requires_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("IDEMCORE_API_KEY", raising=False)
    with pytest.raises(IdemcoreConfigError):
        IdemcoreDatadogClient()


def test_env_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("IDEMCORE_API_KEY", DUMMY_KEY)
    client = IdemcoreDatadogClient(transport=Recorder())
    assert client.chat("hi").content == "answer: hi"


def test_unsupported_model() -> None:
    with pytest.raises(IdemcoreConfigError):
        make_client(Recorder(), model="other-model")


MODEL_NAMES = ("qwen3-30b-a3b-fp8", "qwen3-coder-30b-a3b-fp8", "qwen3-vl-30b-a3b-fp8")


@pytest.mark.parametrize("model", MODEL_NAMES)
def test_supported_models(model: str) -> None:
    rec = Recorder()
    result = make_client(rec, model=model).chat("hi")
    assert rec.requests[0]["body"]["model"] == model
    assert result.span["metadata"]["model"] == model


def test_three_models() -> None:
    assert idd.SUPPORTED_MODELS == MODEL_NAMES
    assert idd.DEFAULT_MODEL == "qwen3-30b-a3b-fp8"


def test_per_call_model_override() -> None:
    rec = Recorder()
    make_client(rec).chat("hi", model="qwen3-vl-30b-a3b-fp8")
    assert rec.requests[0]["body"]["model"] == "qwen3-vl-30b-a3b-fp8"
    with pytest.raises(IdemcoreConfigError):
        make_client(rec).chat("hi", model="nope")


def test_temperature_enforced() -> None:
    rec = Recorder()
    client = make_client(rec)
    client.chat("hi", temperature=0)
    assert rec.requests[0]["body"]["temperature"] == 0.0
    with pytest.raises(IdemcoreConfigError):
        client.chat("hi", temperature=0.7)
    with pytest.raises(IdemcoreConfigError):
        client.chat("hi", extra_body={"temperature": 1})
    payload = client.build_payload("hi", extra_body={"temperature": 0.0, "top_p": 1})
    assert payload["temperature"] == 0.0 and payload["top_p"] == 1


# ------------------------------------------------------------------ spans
def test_sync_completion_annotates_span() -> None:
    obs = FallbackDatadogLLMObs()
    rec = Recorder()
    result = make_client(rec, llmobs=obs).chat("hi")
    assert result.content == "answer: hi"
    assert result.verified and result.receipt_verified
    assert len(obs.spans) == 1
    span = obs.spans[0]
    assert span.model_provider == "idemcore"
    assert span.model_name == "qwen3-30b-a3b-fp8"
    assert span.finished
    meta = span.metadata
    assert meta["idemcore.receipt.present"] is True
    assert meta["idemcore.receipt.verified"] is True
    assert meta["idemcore.receipt.sha256"] == compute_receipt_sha256(make_receipt())
    assert meta["idemcore.receipt.key_id"] == "idemcore-key-1"
    assert meta["idemcore.receipt.id"] == "rcpt-1"
    assert meta["receipt_id"] == "rcpt-1"
    assert meta["chain_digest"] == f"{101:064x}"
    assert meta["verified"] is True
    assert "idemcore.receipt.reason" not in meta
    assert meta["idemcore_receipt_verified"] == 1.0
    assert span.metrics["idemcore_receipt_verified"] == 1.0
    assert span.input_data == [{"role": "user", "content": "hi"}]
    assert span.output_data == [{"role": "assistant", "content": "answer: hi"}]
    assert obs.evaluations[0]["label"] == "idemcore_receipt_verified"
    assert obs.evaluations[0]["metric_type"] == "score"
    assert obs.evaluations[0]["value"] == 1.0
    assert result.metadata["idemcore.receipt.verified"] is True
    assert rec.requests[0]["headers"]["authorization"] == f"Bearer {DUMMY_KEY}"


def test_duck_typed_llmobs_calls() -> None:
    obs = FakeLLMObs()
    make_client(Recorder(), llmobs=obs, ml_app="my-app").chat("hi")
    llm_call = obs.named("llm")[0]
    assert llm_call["model_provider"] == "idemcore"
    assert llm_call["model_name"] == "qwen3-30b-a3b-fp8"
    assert llm_call["ml_app"] == "my-app"
    ann = obs.named("annotate")[0]
    assert ann["span"] is obs.spans[0]
    assert ann["metadata"]["receipt_id"] == "rcpt-1"
    assert ann["input_data"][0]["content"] == "hi"
    ev = obs.named("submit_evaluation")[0]
    assert ev["label"] == "idemcore_receipt_verified" and ev["value"] == 1.0
    assert obs.spans[0].tags["idemcore.receipt.verified"] == "true"


def test_span_context_exported() -> None:
    obs = FakeLLMObs()
    result = make_client(Recorder(), llmobs=obs).chat("hi")
    assert result.span["span_context"] == {"span_id": "abc", "trace_id": "def"}


def test_plain_span_target_set_tags() -> None:
    span = PlainSpan()
    result = make_client(Recorder(), llmobs=span).chat("hi")
    assert span.tags["idemcore.receipt.verified"] == "true"
    assert span.tags["receipt_id"] == "rcpt-1"
    assert span.tags["idemcore_receipt_verified"] == "1.0"
    assert "idemcore.input" in span.tags
    assert result.span["written"] == ["span_tags"]


def test_plain_span_target_set_tag_only() -> None:
    span = SetTagOnlySpan()
    make_client(Recorder(), llmobs=span).chat("hi")
    assert span.tags["chain_digest"] == f"{101:064x}"


def test_existing_span_argument() -> None:
    obs = FakeLLMObs()
    span = PlainSpan()
    make_client(Recorder(), llmobs=obs).chat("hi", span=span)
    assert obs.named("llm") == []
    assert obs.named("annotate")[0]["span"] is span
    assert span.tags["idemcore.receipt.present"] == "true"


def test_default_target_is_fallback() -> None:
    client = make_client(Recorder())
    client.chat("hi")
    assert isinstance(client.llmobs, FallbackDatadogLLMObs)
    assert len(client.llmobs.spans) == 1


def test_header_receipt_and_message_forms() -> None:
    obs = FallbackDatadogLLMObs()
    client = make_client(Recorder(header_receipt=True), llmobs=obs)
    r1 = client.chat([{"role": "user", "content": "a"}])
    r2 = client.chat({"role": "user", "content": [{"type": "text", "text": "b"}]})
    r3 = client.chat(prompt="c")
    assert r1.verified and r2.verified and r3.verified
    assert len(obs.spans) == 3
    assert obs.spans[2].input_data == [{"role": "user", "content": "c"}]


def test_system_prompt_and_stop() -> None:
    rec = Recorder()
    make_client(rec, system_prompt="sys").chat("hi", stop="END", max_tokens=5)
    body = rec.requests[0]["body"]
    assert body["messages"][0] == {"role": "system", "content": "sys"}
    assert body["stop"] == "END" and body["max_tokens"] == 5


def test_missing_prompt_and_bad_message() -> None:
    client = make_client(Recorder())
    with pytest.raises(IdemcoreConfigError):
        client.chat()
    with pytest.raises(IdemcoreConfigError):
        client.chat([123])


def test_custom_metadata_and_tags_sanitized() -> None:
    obs = FallbackDatadogLLMObs()
    make_client(
        Recorder(),
        llmobs=obs,
        metadata={"team": "a", "api_key": "zzz", "note": DUMMY_KEY},
        tags={"env": "test", "authorization": "Bearer x"},
    ).chat("hi", metadata={"k": "v"}, tags={"call": "1"})
    meta = obs.spans[0].metadata
    assert meta["team"] == "a" and meta["k"] == "v"
    assert "api_key" not in meta
    assert DUMMY_KEY not in _dump(meta)
    tags = obs.spans[0].tags
    assert tags["env"] == "test" and tags["call"] == "1"
    assert "authorization" not in tags


# ------------------------------------------------------------------ errors
def test_retry_then_success() -> None:
    rec = Recorder(fail_times=1)
    assert make_client(rec).chat("hi").content == "answer: hi"
    assert len(rec.requests) == 2


def test_retry_on_transport_error() -> None:
    rec = Recorder()
    rec.raise_times = 1
    assert make_client(rec).chat("hi").content == "answer: hi"


def test_transport_error_exhausted() -> None:
    rec = Recorder()
    rec.raise_times = 10
    with pytest.raises(IdemcoreAPIError):
        make_client(rec, max_retries=1).chat("hi")


def test_api_error_redacts_key() -> None:
    with pytest.raises(IdemcoreAPIError) as info:
        make_client(Recorder(status=401), max_retries=0).chat("hi")
    assert info.value.status_code == 401
    assert DUMMY_KEY not in str(info.value)


def test_invalid_json_and_non_object() -> None:
    def bad(m: str, u: str, h: Any, b: Any, t: float) -> HttpResponse:
        return HttpResponse(200, {}, b"not json")

    def arr(m: str, u: str, h: Any, b: Any, t: float) -> HttpResponse:
        return HttpResponse(200, {}, b"[1]")

    with pytest.raises(IdemcoreAPIError):
        make_client(bad).chat("hi")
    with pytest.raises(IdemcoreAPIError):
        make_client(arr).chat("hi")


def test_tuple_transport_response() -> None:
    def tup(m: str, u: str, h: Any, b: Any, t: float) -> tuple[int, dict, bytes]:
        q = json.loads(b)
        out = {"model": q["model"], "choices": [{"message": {"content": "t"}}]}
        return 200, {}, json.dumps(out).encode()

    assert make_client(tup).chat("hi").content == "t"


def test_context_manager() -> None:
    with make_client(Recorder()) as client:
        assert client.chat("hi").verified


def test_observability_errors_do_not_break_chat() -> None:
    class Broken:
        def llm(self, **kwargs: Any) -> Any:
            raise RuntimeError("llmobs down")

        def annotate(self, **kwargs: Any) -> None:
            raise RuntimeError("llmobs down")

    assert make_client(Recorder(), llmobs=Broken()).chat("hi").content == "answer: hi"


# ------------------------------------------------------------------ receipts
def test_record_disabled() -> None:
    obs = FallbackDatadogLLMObs()
    result = make_client(Recorder(), llmobs=obs).chat("hi", record=False)
    assert result.verified and obs.spans == [] and result.span == {}
    obs2 = FallbackDatadogLLMObs()
    make_client(Recorder(), llmobs=obs2, record_spans=False).chat("hi")
    assert obs2.spans == []


def test_jsonl_receipt_log(tmp_path: Any) -> None:
    log = tmp_path / "sub" / "receipts.jsonl"
    client = make_client(Recorder(), receipt_log_path=log)
    client.chat("a")
    client.chat("b")
    lines = [json.loads(x) for x in log.read_text().splitlines()]
    assert len(lines) == 2
    assert verify_receipt(lines[0]["receipt"]).valid


def test_ledger_thread_safe_and_copies() -> None:
    ledger = ReceiptLedger()
    client = make_client(Recorder(), ledger=ledger)
    threads = [threading.Thread(target=client.chat, args=("hi",)) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(ledger) == 8
    assert client.ledger is ledger
    last = client.last_receipt
    assert last is not None and verify_receipt(last).valid
    last["model"] = "changed"
    assert client.last_receipt["model"] != "changed"
    assert len(client.receipts) == 8
    assert ledger.last_receipt_entry is not None
    assert len(ledger.receipt_entries) == 8
    client.clear_receipts()
    assert len(ledger) == 0 and client.last_receipt is None


def test_missing_receipt_non_strict() -> None:
    obs = FallbackDatadogLLMObs()
    result = make_client(Recorder(receipt=None), llmobs=obs).chat("hi")
    assert not result.verified
    assert result.verification.reason == "missing_receipt"
    meta = obs.spans[0].metadata
    assert meta["idemcore.receipt.present"] is False
    assert meta["idemcore.receipt.reason"] == "missing_receipt"
    assert obs.evaluations[0]["value"] == 0.0


def test_missing_receipt_strict_fail_closed() -> None:
    obs = FallbackDatadogLLMObs()
    client = make_client(Recorder(receipt=None), llmobs=obs, strict_receipts=True)
    with pytest.raises(IdemcoreReceiptError) as info:
        client.chat("hi")
    assert info.value.verification is not None
    assert len(obs.spans) == 1
    assert obs.spans[0].metadata["idemcore.receipt.verified"] is False
    assert obs.evaluations[0]["value"] == 0.0


def test_strict_with_recording_disabled_still_writes_failure() -> None:
    obs = FallbackDatadogLLMObs()
    client = make_client(
        Recorder(receipt=None), llmobs=obs, strict_receipts=True, record_spans=False
    )
    with pytest.raises(IdemcoreReceiptError):
        client.chat("hi")
    assert len(obs.spans) == 1


def _tampered() -> dict[str, Any]:
    receipt = make_receipt()
    receipt["output_sha256"] = "f" * 64
    return receipt


def test_tampered_receipt_strict() -> None:
    obs = FallbackDatadogLLMObs()
    client = make_client(Recorder(receipt=_tampered()), llmobs=obs, strict_receipts=True)
    with pytest.raises(IdemcoreReceiptError):
        client.chat("hi")
    assert obs.spans[0].metadata["idemcore.receipt.reason"] == "invalid_signature"
    assert obs.spans[0].metadata["verified"] is False
    assert obs.evaluations[0]["value"] == 0.0


def test_tampered_receipt_non_strict() -> None:
    result = make_client(Recorder(receipt=_tampered())).chat("hi")
    assert not result.verified
    assert result.span["evaluation"]["value"] == 0.0


def test_strict_passes_on_valid_receipt() -> None:
    assert make_client(Recorder(), strict_receipts=True).chat("hi").verified


def test_malformed_signature_records_zero() -> None:
    receipt = make_receipt()
    receipt["signature"] = "!!not-base64!!"
    obs = FallbackDatadogLLMObs()
    result = make_client(Recorder(receipt=receipt), llmobs=obs).chat("hi")
    assert result.verification.reason == "invalid_signature_encoding"
    assert obs.evaluations[0]["value"] == 0.0


def test_wrong_public_key_fails() -> None:
    other = Ed25519PrivateKey.generate().public_key().public_bytes_raw()
    result = make_client(Recorder(), public_key=other).chat("hi")
    assert not result.verified


def test_verify_disabled_records_unverified() -> None:
    result = make_client(Recorder(), verify_receipts=False).chat("hi")
    assert result.verification.reason == "verification_skipped"
    assert result.span["evaluation"]["value"] == 0.0


def test_sha256_mismatch() -> None:
    receipt = make_receipt()
    res = verify_receipt(receipt, expected_sha256="0" * 64)
    assert res.reason == "sha256_mismatch" and not res.hash_verified


def test_verify_receipt_reasons() -> None:
    assert verify_receipt(None).reason == "missing_receipt"
    r = make_receipt()
    assert verify_receipt(r).valid
    no_sig = {k: v for k, v in r.items() if k != "signature"}
    assert verify_receipt(no_sig).reason == "missing_signature"
    no_key = {k: v for k, v in r.items() if k != "public_key"}
    assert verify_receipt(no_key).reason == "missing_public_key"
    bad_key = dict(r, public_key="zz")
    assert verify_receipt(bad_key).reason == "invalid_public_key"


# ------------------------------------------------------------------ privacy / payload
def test_privacy_mode_redacts_prompt_and_output() -> None:
    obs = FallbackDatadogLLMObs()
    result = make_client(Recorder(), llmobs=obs, privacy_mode=True).chat("secret prompt")
    span = obs.spans[0]
    assert span.input_data == "[redacted]" and span.output_data == "[redacted]"
    assert "secret prompt" not in _dump(span.to_dict())
    assert "answer:" not in _dump(span.to_dict())
    assert span.metadata["idemcore.receipt.sha256"] == result.receipt_sha256
    assert obs.evaluations[0]["value"] == 1.0


def test_per_call_privacy_mode() -> None:
    obs = FallbackDatadogLLMObs()
    make_client(Recorder(), llmobs=obs).chat("secret prompt", privacy_mode=True)
    assert "secret prompt" not in _dump(obs.spans[0].to_dict())


def test_privacy_mode_plain_span() -> None:
    span = PlainSpan()
    make_client(Recorder(), llmobs=span, privacy_mode=True).chat("secret prompt")
    assert span.tags["idemcore.input"] == "[redacted]"
    assert "secret prompt" not in _dump(span.tags)


def test_attach_redacted_payload() -> None:
    receipt = make_receipt()
    obs = FallbackDatadogLLMObs()
    result = make_client(Recorder(receipt=receipt), llmobs=obs, attach_receipts=True).chat("hi")
    path = canonical_payload_path(result.receipt_sha256)
    assert path is not None and path.startswith("receipts/") and path.endswith(".json")
    payload = obs.spans[0].metadata[path]
    assert payload["receipt_id"] == "rcpt-1"
    assert "signature" not in payload and "public_key" not in payload
    assert canonical_payload_path("bad") is None


def test_redacted_receipt_helper() -> None:
    receipt = make_receipt(api_key=DUMMY_KEY, compute_units=3)
    red = redacted_receipt(receipt)
    dumped = _dump(red)
    assert receipt["signature"] not in dumped and PUB_B64 not in dumped
    assert DUMMY_KEY not in dumped and "compute_units" not in red


# ------------------------------------------------------------------ helpers
def test_record_receipt_in_datadog_targets() -> None:
    receipt = make_receipt()
    obs = FallbackDatadogLLMObs()
    rec = record_receipt_in_datadog(obs, receipt, input_data="p", output_data="o")
    assert rec["verified"] and rec["written"] == ["llm", "annotate", "submit_evaluation"]
    fake = FakeLLMObs()
    record_receipt_in_datadog(fake, receipt, attach_receipt=True)
    assert fake.named("annotate")[0]["metadata"]["receipt_id"] == "rcpt-1"
    span = PlainSpan()
    record_receipt_in_datadog(span, receipt)
    assert span.tags["verified"] == "true"
    noop = NoOpDatadogLLMObs()
    assert record_receipt_in_datadog(noop, receipt)["written"] == []
    assert record_receipt_in_datadog(None, receipt)["written"] == []


def test_helper_strict_records_then_raises() -> None:
    obs = FallbackDatadogLLMObs()
    with pytest.raises(IdemcoreReceiptError) as info:
        record_receipt_in_datadog(obs, _tampered(), strict_receipts=True)
    assert len(obs.spans) == 1 and obs.evaluations[0]["value"] == 0.0
    assert info.value.span_record["verified"] is False


def test_helper_with_supplied_verification() -> None:
    receipt = make_receipt()
    ver = verify_receipt(receipt)
    obs = FallbackDatadogLLMObs()
    rec = record_receipt_in_datadog(
        obs, receipt, verification=ver, privacy_mode=True, input_data="x"
    )
    assert rec["input_data"] == "[redacted]"


def test_client_record_receipt_last_result() -> None:
    client = make_client(Recorder())
    with pytest.raises(IdemcoreConfigError):
        client.record_receipt()
    client.chat("hi", record=False)
    obs = FallbackDatadogLLMObs()
    rec = client.record_receipt(obs)
    assert rec["verified"] and len(obs.spans) == 1
    assert client.last_result is not None


def test_client_record_receipt_strict_failure() -> None:
    client = make_client(Recorder(receipt=None))
    client.chat("hi")
    with pytest.raises(IdemcoreReceiptError):
        client.record_receipt(strict_receipts=True)


def test_fallback_helpers() -> None:
    obs = FallbackDatadogLLMObs(ml_app="app")
    assert obs.export_span() is None
    with obs.llm(model_name="m") as span:
        span.set_tag("a", 1)
        assert span.get_tag("a") == 1
        assert span.ml_app == "app"
    assert obs.last_span is span
    assert obs.export_span(span)["span_id"] == span.span_id
    obs.annotate(input_data="i", output_data="o", metadata={"m": 1}, metrics={"x": 1})
    assert span.input_data == "i" and span.metadata["m"] == 1
    obs.submit_evaluation(label="l", value=0.5)
    assert obs.evaluations[-1]["value"] == 0.5
    with pytest.raises(ValueError), obs.llm(model_name="m") as bad:
        raise ValueError("x")
    assert bad.error == "ValueError"
    assert "FallbackLLMSpan" in repr(span) and "FallbackDatadogLLMObs" in repr(obs)
    obs.clear()
    assert obs.spans == [] and obs.last_span is None
    fs = FallbackLLMSpan()
    fs.set_exc_info(KeyError, KeyError(), None)
    assert fs.error == "KeyError"


def test_noop_target() -> None:
    noop = NoOpDatadogLLMObs()
    with noop.llm(model_name="m") as s:
        assert s is None
    assert noop.annotate() is None and noop.submit_evaluation() is None
    assert noop.export_span() is None and repr(noop) == "NoOpDatadogLLMObs()"


# ------------------------------------------------------------------ disabled
def test_disabled_client_no_spans_but_verifies() -> None:
    obs = FallbackDatadogLLMObs()
    client = make_client(Recorder(), llmobs=obs, enabled=False)
    assert isinstance(client.llmobs, NoOpDatadogLLMObs)
    result = client.chat("hi")
    assert result.content == "answer: hi" and result.verified
    assert obs.spans == [] and obs.evaluations == []
    assert result.span["written"] == []
    assert "enabled=False" in repr(client)


def test_disabled_client_strict_still_fails_closed() -> None:
    client = make_client(Recorder(receipt=_tampered()), enabled=False, strict_receipts=True)
    with pytest.raises(IdemcoreReceiptError):
        client.chat("hi")


def test_disabled_client_ignores_span_argument() -> None:
    span = PlainSpan()
    make_client(Recorder(), enabled=False).chat("hi", span=span, llmobs=span)
    assert span.tags == {}


# ------------------------------------------------------------------ async
async def test_async_completion() -> None:
    obs = FallbackDatadogLLMObs()
    client = make_async_client(Recorder(), llmobs=obs)
    r1 = await client.achat("hi")
    r2 = await client.chat("yo")
    assert r1.verified and r2.verified
    assert len(obs.spans) == 2 and obs.evaluations[0]["value"] == 1.0


async def test_async_transport_injected() -> None:
    rec = Recorder()

    async def atr(m: str, u: str, h: Any, b: Any, t: float) -> HttpResponse:
        return rec(m, u, h, b, t)

    client = make_async_client(None, async_transport=atr)
    assert (await client.achat("hi")).verified


async def test_async_retry_and_errors() -> None:
    rec = Recorder(fail_times=1)
    assert (await make_async_client(rec).achat("hi")).content == "answer: hi"
    with pytest.raises(IdemcoreAPIError):
        await make_async_client(Recorder(status=500), max_retries=0).achat("hi")
    bad = Recorder()
    bad.raise_times = 5
    with pytest.raises(IdemcoreAPIError):
        await make_async_client(bad, max_retries=1).achat("hi")


async def test_async_context_manager() -> None:
    async with make_async_client(Recorder()) as client:
        assert (await client.achat("hi")).verified


async def test_async_strict_missing_receipt() -> None:
    obs = FallbackDatadogLLMObs()
    client = make_async_client(Recorder(receipt=None), llmobs=obs, strict_receipts=True)
    with pytest.raises(IdemcoreReceiptError):
        await client.achat("hi")
    assert obs.evaluations[0]["value"] == 0.0


async def test_async_privacy_and_disabled() -> None:
    obs = FallbackDatadogLLMObs()
    await make_async_client(Recorder(), llmobs=obs, privacy_mode=True).achat("secret prompt")
    assert "secret prompt" not in _dump(obs.spans[0].to_dict())
    obs2 = FallbackDatadogLLMObs()
    res = await make_async_client(Recorder(), llmobs=obs2, enabled=False).achat("hi")
    assert res.verified and obs2.spans == []


async def test_async_helper() -> None:
    obs = FallbackDatadogLLMObs()
    rec = await arecord_receipt_in_datadog(obs, make_receipt())
    assert rec["verified"]
    with pytest.raises(IdemcoreReceiptError):
        await arecord_receipt_in_datadog(obs, None, strict_receipts=True)


# ------------------------------------------------------------------ leakage
def _leak_receipt() -> dict[str, Any]:
    return make_receipt(
        authorization=f"Bearer {DUMMY_KEY}",
        api_key=DUMMY_KEY,
        datadog_api_key=DUMMY_DD,
        compute_units=5,
        internal_node="node-x",
    )


def test_no_api_key_or_secret_leakage(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DD_API_KEY", DUMMY_DD)
    receipt = _leak_receipt()
    log = tmp_path / "receipts.jsonl"
    obs = FallbackDatadogLLMObs()
    fake = FakeLLMObs()
    span = PlainSpan()
    client = make_client(
        Recorder(receipt=receipt), llmobs=obs, attach_receipts=True, receipt_log_path=log
    )
    result = client.chat("prompt")
    client.record_receipt(fake)
    client.record_receipt(span)
    surfaces = [
        _dump(result.span),
        _dump([s.to_dict() for s in obs.spans]),
        _dump(obs.evaluations),
        _dump([(n, {k: v for k, v in kw.items() if k != "span"}) for n, kw in fake.calls]),
        _dump([s.tags for s in fake.spans]),
        _dump(span.tags),
        _dump(redacted_receipt(receipt)),
        repr(client),
        repr(result),
        repr(obs),
    ]
    for surface in surfaces:
        for secret in [
            DUMMY_KEY,
            DUMMY_DD,
            receipt["signature"],
            PUB_B64,
            "compute_units",
            "internal_node",
        ]:
            assert secret not in surface, secret
    # The ledger keeps the full signed receipt (scrubbed of API keys) for re-verification.
    last = client.last_receipt
    assert last is not None and last["signature"] == receipt["signature"]
    assert DUMMY_KEY not in _dump(last) and DUMMY_DD not in _dump(last)
    logged = log.read_text()
    assert DUMMY_KEY not in logged and DUMMY_DD not in logged


def test_no_leakage_on_strict_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DD_API_KEY", DUMMY_DD)
    receipt = _leak_receipt()
    receipt["seq"] = 99
    obs = FallbackDatadogLLMObs()
    client = make_client(
        Recorder(receipt=receipt), llmobs=obs, strict_receipts=True, attach_receipts=True
    )
    with pytest.raises(IdemcoreReceiptError) as info:
        client.chat("hi")
    surface = _dump([s.to_dict() for s in obs.spans]) + _dump(obs.evaluations) + str(info.value)
    for secret in _forbidden(receipt):
        assert secret not in surface


async def test_async_no_leakage(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DD_API_KEY", DUMMY_DD)
    receipt = _leak_receipt()
    obs = FallbackDatadogLLMObs()
    client = make_async_client(Recorder(receipt=receipt), llmobs=obs, attach_receipts=True)
    result = await client.achat("hi")
    surface = _dump(result.span) + _dump([s.to_dict() for s in obs.spans]) + repr(client)
    for secret in _forbidden(receipt):
        assert secret not in surface


def test_helper_no_leakage(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DD_API_KEY", DUMMY_DD)
    receipt = _leak_receipt()
    obs = FallbackDatadogLLMObs()
    rec = record_receipt_in_datadog(
        obs, receipt, attach_receipt=True, metadata={"dd_note": DUMMY_DD}, secrets=[DUMMY_DD]
    )
    surface = _dump(rec) + _dump([s.to_dict() for s in obs.spans])
    for secret in _forbidden(receipt):
        assert secret not in surface


# ------------------------------------------------------------------ stdlib
def test_stdlib_without_cryptography(monkeypatch: pytest.MonkeyPatch) -> None:
    receipt = make_receipt()
    digest = compute_receipt_sha256(receipt)
    monkeypatch.setattr(receipts_mod, "_CRYPTOGRAPHY_AVAILABLE", False)
    assert receipts_mod.cryptography_available() is False
    res = verify_receipt(receipt, expected_sha256=digest)
    assert not res.valid
    assert res.reason == "signature_verification_unavailable"
    assert res.hash_verified is True


def test_stdlib_urllib_transport_local_server() -> None:
    import http.server

    receipt = make_receipt()

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length))
            assert body["temperature"] == 0.0
            out = {
                "id": "srv",
                "model": body["model"],
                "choices": [{"message": {"content": "served"}}],
                "idemcore_receipt": receipt,
            }
            data = json.dumps(out).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args: Any) -> None:
            return

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        port = server.server_address[1]
        client = IdemcoreDatadogClient(api_key=DUMMY_KEY, base_url=f"http://127.0.0.1:{port}/v1")
        result = client.chat("hi")
        assert result.content == "served" and result.verified
    finally:
        server.shutdown()
        server.server_close()


def test_urllib_transport_connection_error() -> None:
    import socket

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    client = IdemcoreDatadogClient(
        api_key=DUMMY_KEY, base_url=f"http://127.0.0.1:{port}/v1", max_retries=0
    )
    with pytest.raises(IdemcoreAPIError):
        client.chat("hi")


def test_pure_stdlib_import_in_subprocess() -> None:
    code = (
        "import sys, json\n"
        "class Block:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name.split('.')[0] in ('cryptography', 'httpx', 'requests', 'ddtrace'):\n"
        "            raise ImportError(name)\n"
        "        return None\n"
        "sys.meta_path.insert(0, Block())\n"
        "import idemcore_datadog as p\n"
        "r = {'a': 1, 'signature': 'A' * 86}\n"
        "d = p.compute_receipt_sha256(r)\n"
        "res = p.verify_receipt(r, expected_sha256=d)\n"
        "assert res.hash_verified and res.reason == 'signature_verification_unavailable', res\n"
        "assert not p.cryptography_available()\n"
        "def tr(method, url, headers, body, timeout):\n"
        "    q = json.loads(body)\n"
        "    assert q['temperature'] == 0.0\n"
        "    out = {'id': 'x', 'model': q['model'], 'choices': [{'message': {'content': 'ok'}}]}\n"
        "    return (200, {}, json.dumps(out).encode())\n"
        "obs = p.FallbackDatadogLLMObs()\n"
        "c = p.IdemcoreDatadogClient(api_key='k', transport=tr, llmobs=obs)\n"
        "assert c.chat('p').content == 'ok'\n"
        "assert obs.evaluations[0]['value'] == 0.0\n"
        "p.record_receipt_in_datadog(obs, None)\n"
        "p.IdemcoreDatadogClient(api_key='k', enabled=False)\n"
        "p.AsyncIdemcoreDatadogClient(api_key='k')\n"
        "assert 'ddtrace' not in sys.modules and 'cryptography' not in sys.modules\n"
        "print('stdlib-ok')\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert "stdlib-ok" in proc.stdout
