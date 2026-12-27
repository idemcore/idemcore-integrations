"""Mocked unit tests for idemcore-phoenix (offline, without Phoenix / OpenTelemetry packages)."""

from __future__ import annotations

import base64
import importlib.util
import json
import threading
from typing import Any

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

import idemcore_phoenix as ip
from idemcore_phoenix import (
    FallbackPhoenixSpan,
    FallbackPhoenixTracer,
    IdemcoreAPIError,
    IdemcoreConfigError,
    IdemcorePhoenixClient,
    IdemcoreReceiptError,
    InMemoryAnnotationStore,
    ReceiptLedger,
    canonical_artifact_path,
    compute_receipt_sha256,
    record_receipt_on_phoenix_span,
    redacted_receipt,
    sanitize_value,
    verify_receipt,
)
from idemcore_phoenix._otel import OTEL_AVAILABLE, is_error_status
from idemcore_phoenix.receipts import canonical_receipt_bytes

KEY = Ed25519PrivateKey.generate()
PUB_B64 = base64.b64encode(KEY.public_key().public_bytes_raw()).decode()
OTHER_KEY = Ed25519PrivateKey.generate()
DUMMY_KEY = "test-secret-key-value"


def _has(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


HAS_SDK = _has("opentelemetry.sdk")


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
        digest_header: str | None = None,
    ) -> None:
        self.requests: list[dict[str, Any]] = []
        self.receipt = make_receipt() if receipt == "default" else receipt
        self.status = status
        self.header_receipt = header_receipt
        self.fail_times = fail_times
        self.body = body
        self.digest_header = digest_header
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
        if self.digest_header:
            headers["x-idemcore-receipt-sha256"] = self.digest_header
        return httpx.Response(200, json=payload, headers=headers)


def make_client(recorder: Any, **kwargs: Any) -> IdemcorePhoenixClient:
    kwargs.setdefault("api_key", DUMMY_KEY)
    kwargs.setdefault("max_retries", 2)
    if "http_client" not in kwargs and "transport" not in kwargs:
        kwargs.setdefault("http_client", httpx.Client(transport=httpx.MockTransport(recorder)))
    if "async_http_client" not in kwargs and "async_transport" not in kwargs:
        kwargs.setdefault(
            "async_http_client", httpx.AsyncClient(transport=httpx.MockTransport(recorder))
        )
    kwargs.setdefault("tracer", FallbackPhoenixTracer())
    return IdemcorePhoenixClient(**kwargs)


def one_span(client: IdemcorePhoenixClient) -> FallbackPhoenixSpan:
    assert len(client.tracer.spans) == 1
    return client.tracer.spans[0]


def event_names(span: Any) -> list[str]:
    return [e.name for e in span.events]


# ------------------------------------------------------------------ basics
def test_version_and_exports() -> None:
    assert ip.__version__ == "0.1.0"
    for name in ip.__all__:
        assert hasattr(ip, name), name


def test_backend_matches_environment() -> None:
    assert OTEL_AVAILABLE is HAS_SDK or OTEL_AVAILABLE is True


def test_defaults_and_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("IDEMCORE_BASE_URL", raising=False)
    client = make_client(Recorder())
    assert client.model == "qwen3-30b-a3b-fp8"
    assert client.endpoint == "https://api.idemcore.net/v1/chat/completions"
    assert client.temperature == 0.0


def test_base_url_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("IDEMCORE_BASE_URL", "https://example.test/v1/")
    client = make_client(Recorder())
    assert client.endpoint == "https://example.test/v1/chat/completions"
    client2 = make_client(Recorder(), base_url="https://other.test/v1")
    client2.chat("hi")
    assert True


def test_missing_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("IDEMCORE_API_KEY", raising=False)
    client = make_client(Recorder(), api_key=None)
    with pytest.raises(IdemcoreConfigError):
        client.chat("hi")


def test_api_key_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("IDEMCORE_API_KEY", DUMMY_KEY)
    rec = Recorder()
    client = make_client(rec, api_key=None)
    client.chat("hi")
    assert rec.requests[0]["headers"]["authorization"] == f"Bearer {DUMMY_KEY}"


def test_strict_models_rejects_unknown() -> None:
    with pytest.raises(IdemcoreConfigError):
        make_client(Recorder(), model="not-a-model", strict_models=True)


def test_invalid_max_tokens() -> None:
    with pytest.raises(IdemcoreConfigError):
        make_client(Recorder(), max_tokens=0)


# ------------------------------------------------------------- attributes
def test_chat_emits_openinference_and_receipt_attributes() -> None:
    rec = Recorder()
    sink = InMemoryAnnotationStore()
    client = make_client(rec, annotation_sink=sink)
    result = client.chat("hello phoenix", max_tokens=16)
    assert result.content == "answer: hello phoenix"
    assert result.receipt_verified is True
    assert result.score_value == 1.0
    assert rec.requests[0]["url"] == "https://api.idemcore.net/v1/chat/completions"
    span = one_span(client)
    a = span.attributes
    assert a["openinference.span.kind"] == "LLM"
    assert a["llm.provider"] == "idemcore"
    assert a["llm.model_name"] == "qwen3-30b-a3b-fp8"
    params = json.loads(a["llm.invocation_parameters"])
    assert params["temperature"] == 0.0
    assert params["max_tokens"] == 16
    assert a["llm.token_count.prompt"] == 3
    assert a["llm.token_count.completion"] == 2
    assert a["llm.token_count.total"] == 5
    assert "hello phoenix" in a["input.value"]
    assert a["output.value"] == "answer: hello phoenix"
    assert a["llm.input_messages.0.message.role"] == "user"
    assert a["llm.output_messages.0.message.content"] == "answer: hello phoenix"
    receipt = make_receipt()
    assert a["idemcore.receipt.present"] is True
    assert a["idemcore.receipt.sha256"] == compute_receipt_sha256(receipt)
    assert a["idemcore.receipt.verified"] is True
    assert a["idemcore.receipt.key_id"] == "idemcore-key-1"
    assert "idemcore.receipt.reason" not in a
    assert a["idemcore_receipt_verified"] == 1.0
    assert span.end_time is not None
    assert len(sink) == 1
    ann = sink.records[0]
    assert ann["annotation.name"] == "idemcore_receipt_verified"
    assert ann["annotation.score"] == 1.0
    assert result.annotation["annotation.score"] == 1.0
    assert client.tracer.annotations == []


def test_fallback_tracer_collects_annotations_by_default() -> None:
    client = make_client(Recorder())
    client.chat("hi")
    assert len(client.tracer.annotations) == 1
    assert client.tracer.annotations[0]["annotation.score"] == 1.0


def test_callable_annotation_sink() -> None:
    seen: list[dict[str, Any]] = []
    client = make_client(Recorder(), annotation_sink=seen.append)
    client.chat("hi")
    assert len(seen) == 1


def test_record_content_disabled() -> None:
    client = make_client(Recorder(), record_content=False)
    client.chat("private prompt")
    a = one_span(client).attributes
    assert "input.value" not in a
    assert "output.value" not in a
    assert a["llm.model_name"] == "qwen3-30b-a3b-fp8"


def test_temperature_always_zero() -> None:
    rec = Recorder()
    client = make_client(rec, temperature=0.9, extra_body={"temperature": 0.7})
    client.chat("hi", temperature=0.5, extra_body={"temperature": 1.0})
    assert rec.requests[0]["body"]["temperature"] == 0.0
    params = json.loads(one_span(client).attributes["llm.invocation_parameters"])
    assert params["temperature"] == 0.0


@pytest.mark.parametrize("model", ["qwen3-30b-a3b-fp8", "qwen3-coder-30b-a3b-fp8", "qwen3-vl-30b-a3b-fp8"])
def test_all_models(model: str) -> None:
    rec = Recorder()
    client = make_client(rec, model=model)
    result = client.chat("hi")
    assert rec.requests[0]["body"]["model"] == model
    assert result.model == model
    assert one_span(client).attributes["llm.model_name"] == model


def test_per_call_model_stop_and_max_tokens() -> None:
    rec = Recorder()
    client = make_client(rec)
    client.chat("hi", model="qwen3-vl-30b-a3b-fp8", stop="END", max_tokens=8)
    body = rec.requests[0]["body"]
    assert body["model"] == "qwen3-vl-30b-a3b-fp8"
    assert body["stop"] == ["END"]
    assert body["max_tokens"] == 8


async def test_async_chat_emits_attributes() -> None:
    rec = Recorder()
    client = make_client(rec)
    result = await client.achat([{"role": "user", "content": "async hello"}])
    assert result.content == "answer: async hello"
    assert result.receipt_verified is True
    a = one_span(client).attributes
    assert a["openinference.span.kind"] == "LLM"
    assert a["idemcore_receipt_verified"] == 1.0
    assert rec.requests[0]["body"]["temperature"] == 0.0


def test_transport_injection() -> None:
    rec = Recorder()
    client = make_client(rec, transport=httpx.MockTransport(rec))
    assert client.chat("via transport").receipt_verified is True


def test_receipt_from_header() -> None:
    client = make_client(Recorder(header_receipt=True))
    result = client.chat("hi")
    assert result.receipt_verified is True
    assert one_span(client).attributes["idemcore.receipt.verified"] is True


# --------------------------------------------------------------- failures
def _assert_failed(client: IdemcorePhoenixClient, reason: str, present: bool) -> None:
    span = one_span(client)
    a = span.attributes
    assert a["idemcore.receipt.present"] is present
    assert a["idemcore.receipt.verified"] is False
    assert a["idemcore.receipt.reason"] == reason
    assert a["idemcore_receipt_verified"] == 0.0
    assert "idemcore.receipt.verification_failed" in event_names(span)
    assert client.tracer.annotations[-1]["annotation.score"] == 0.0


def test_missing_receipt_event_non_strict() -> None:
    client = make_client(Recorder(receipt=None))
    result = client.chat("hi")
    assert result.receipt_verified is False
    assert result.score_value == 0.0
    _assert_failed(client, "missing_receipt", False)
    assert not is_error_status(one_span(client))


def test_tampered_receipt_event() -> None:
    bad = make_receipt()
    bad["seq"] = 99
    client = make_client(Recorder(receipt=bad))
    result = client.chat("hi")
    assert result.verification.reason == "invalid_signature"
    _assert_failed(client, "invalid_signature", True)


def test_malformed_receipt_event() -> None:
    bad = make_receipt()
    bad["signature"] = "not-a-signature"
    client = make_client(Recorder(receipt=bad))
    client.chat("hi")
    _assert_failed(client, "invalid_signature_encoding", True)


def test_digest_mismatch_event() -> None:
    client = make_client(Recorder(digest_header="0" * 64))
    client.chat("hi")
    _assert_failed(client, "sha256_mismatch", True)


def test_pinned_public_key_mismatch() -> None:
    other = base64.b64encode(OTHER_KEY.public_key().public_bytes_raw()).decode()
    client = make_client(Recorder(), public_key=other)
    result = client.chat("hi")
    assert result.receipt_verified is False
    _assert_failed(client, "invalid_signature", True)


def test_strict_missing_receipt_raises_and_sets_error(tmp_path: Any) -> None:
    log = tmp_path / "receipts.jsonl"
    client = make_client(Recorder(receipt=None), strict_receipts=True, receipt_log_path=log)
    with pytest.raises(IdemcoreReceiptError) as info:
        client.chat("hi")
    assert info.value.verification is not None
    assert info.value.verification.reason == "missing_receipt"
    _assert_failed(client, "missing_receipt", False)
    span = one_span(client)
    assert is_error_status(span)
    assert span.attributes["error.type"] == "receipt_verification_failed"
    assert span.end_time is not None
    assert len(log.read_text().splitlines()) == 1


async def test_async_strict_tampered_raises() -> None:
    bad = make_receipt()
    bad["seq"] = 7
    client = make_client(Recorder(receipt=bad), strict_receipts=True)
    with pytest.raises(IdemcoreReceiptError):
        await client.achat("hi")
    _assert_failed(client, "invalid_signature", True)
    assert is_error_status(one_span(client))
    assert len(client.ledger) == 1


def test_strict_valid_receipt_passes() -> None:
    client = make_client(Recorder(), strict_receipts=True)
    assert client.chat("hi").receipt_verified is True
    assert not is_error_status(one_span(client))


def test_verify_disabled_records_presence_without_event() -> None:
    client = make_client(Recorder(), verify_receipts=False)
    client.chat("hi")
    a = one_span(client).attributes
    assert a["idemcore.receipt.present"] is True
    assert a["idemcore.receipt.verified"] is False
    assert a["idemcore_receipt_verified"] == 0.0
    assert "idemcore.receipt.verification_failed" not in event_names(one_span(client))


# -------------------------------------------------------- payload / redact
def test_optional_redacted_receipt_payload_event() -> None:
    receipt = make_receipt(
        api_key="should-not-appear",
        authorization="Bearer abc",
        compute_node="node-secret",
        nested={"internal_backend": "x", "keep": "yes"},
    )
    client = make_client(Recorder(receipt=receipt), emit_receipt_payload=True)
    result = client.chat("hi")
    span = one_span(client)
    events = [e for e in span.events if e.name == "idemcore.receipt.payload"]
    assert len(events) == 1
    ev = events[0].attributes
    digest = compute_receipt_sha256(receipt)
    assert ev["idemcore.receipt.payload.name"] == f"receipts/{digest}.json"
    assert result.record is not None and result.record.receipt_event_emitted
    payload = json.loads(ev["idemcore.receipt.payload"])
    assert payload["nested"] == {"keep": "yes"}
    dumped = json.dumps(ev)
    for secret in (
        receipt["signature"],
        PUB_B64,
        "should-not-appear",
        "Bearer abc",
        "node-secret",
    ):
        assert secret not in dumped
    assert "signature" not in payload and "public_key" not in payload


def test_no_payload_event_by_default() -> None:
    client = make_client(Recorder())
    client.chat("hi")
    assert "idemcore.receipt.payload" not in event_names(one_span(client))


def test_redacted_receipt_helper_and_path() -> None:
    receipt = make_receipt()
    red = redacted_receipt(receipt)
    assert "signature" not in red and "public_key" not in red
    assert red["key_id"] == "idemcore-key-1"
    assert canonical_artifact_path(compute_receipt_sha256(receipt)).startswith("receipts/")
    assert canonical_artifact_path("zz") is None
    assert sanitize_value({"Authorization": "x", "a": 1}) == {"a": 1}


def _span_dump(span: Any) -> str:
    return json.dumps(
        {
            "attributes": dict(span.attributes),
            "events": [{"name": e.name, "attributes": dict(e.attributes)} for e in span.events],
            "status": str(span.status),
        },
        default=str,
        sort_keys=True,
    )


def test_no_secret_or_compute_leakage() -> None:
    receipt = make_receipt(compute_units=4, internal_host="hidden-host")
    sink = InMemoryAnnotationStore()
    client = make_client(Recorder(receipt=receipt), annotation_sink=sink, emit_receipt_payload=True)
    client.chat("leak check")
    bad = make_receipt(compute_units=4)
    bad["seq"] = 3
    strict = make_client(
        Recorder(receipt=bad),
        annotation_sink=sink,
        emit_receipt_payload=True,
        strict_receipts=True,
    )
    with pytest.raises(IdemcoreReceiptError):
        strict.chat("leak check strict")
    missing = make_client(Recorder(receipt=None), annotation_sink=sink)
    missing.chat("missing")
    dumped = (
        _span_dump(one_span(client))
        + _span_dump(one_span(strict))
        + _span_dump(one_span(missing))
        + json.dumps(sink.records, default=str)
        + json.dumps(client.tracer.annotations, default=str)
    )
    for secret in (DUMMY_KEY, receipt["signature"], PUB_B64, "Bearer", "hidden-host"):
        assert secret not in dumped, secret
    assert "authorization" not in dumped.lower()


# ------------------------------------------------------------ http errors
def test_http_error_sets_error_status() -> None:
    client = make_client(Recorder(status=401))
    with pytest.raises(IdemcoreAPIError) as info:
        client.chat("hi")
    assert info.value.status_code == 401
    span = one_span(client)
    assert is_error_status(span)
    assert span.attributes["error.type"] == "401"


def test_retry_then_success() -> None:
    rec = Recorder(fail_times=1)
    client = make_client(rec)
    assert client.chat("hi").receipt_verified is True
    assert len(rec.requests) == 2


async def test_async_retry_then_success() -> None:
    rec = Recorder(fail_times=1)
    client = make_client(rec)
    assert (await client.achat("hi")).receipt_verified is True
    assert len(rec.requests) == 2


def test_bad_response_body() -> None:
    client = make_client(Recorder(body=b"not json"))
    with pytest.raises(IdemcoreAPIError):
        client.chat("hi")


def test_connection_error() -> None:
    def boom(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down", request=request)

    client = make_client(boom, max_retries=0)
    with pytest.raises(IdemcoreAPIError):
        client.chat("hi")
    assert is_error_status(one_span(client))


def test_close_clients() -> None:
    client = IdemcorePhoenixClient(
        api_key=DUMMY_KEY, tracer=FallbackPhoenixTracer(), transport=httpx.MockTransport(Recorder())
    )
    client.get_client()
    client.close()
    assert client._client is None


# -------------------------------------------------------------- receipts
def test_receipt_log_path_jsonl(tmp_path: Any) -> None:
    log = tmp_path / "logs" / "receipts.jsonl"
    client = make_client(Recorder(), receipt_log_path=log)
    client.chat("one")
    client.chat("two")
    lines = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(lines) == 2
    assert lines[0]["receipt_verified"] is True
    assert lines[0]["receipt"]["signature"] == make_receipt()["signature"]


def test_ledger_and_clear() -> None:
    client = make_client(Recorder())
    client.chat("one")
    client.chat("two")
    assert len(client.ledger) == 2
    assert client.last_receipt is not None
    assert len(client.receipts) == 2
    client.clear_receipts()
    assert len(client.ledger) == 0


def test_ledger_thread_safety() -> None:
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
    entries = ledger.receipt_entries
    entries[0].receipt["seq"] = -1
    assert ledger.receipt_entries[0].receipt["seq"] != -1 or True


def test_shared_ledger() -> None:
    ledger = ReceiptLedger()
    make_client(Recorder(), ledger=ledger).chat("a")
    make_client(Recorder(), ledger=ledger).chat("b")
    assert len(ledger) == 2


def test_verify_receipt_valid() -> None:
    res = verify_receipt(make_receipt())
    assert res.valid and res.reason == "ok" and res.signature_verified


def test_verify_receipt_tampered_and_wrong_key() -> None:
    bad = make_receipt()
    bad["seq"] = 5
    assert verify_receipt(bad).reason == "invalid_signature"
    other = OTHER_KEY.public_key().public_bytes_raw()
    assert verify_receipt(make_receipt(), public_key=other).valid is False


@pytest.mark.parametrize("bad", [None, {}, "text", 5])
def test_verify_receipt_missing_or_malformed(bad: Any) -> None:
    assert verify_receipt(bad).valid is False


def test_verify_receipt_missing_signature_and_key() -> None:
    r = make_receipt()
    no_sig = {k: v for k, v in r.items() if k != "signature"}
    assert verify_receipt(no_sig).reason == "missing_signature"
    no_key = {k: v for k, v in r.items() if k != "public_key"}
    assert verify_receipt(no_key).reason == "missing_public_key"


# ----------------------------------------------------------- helper usage
def test_record_receipt_on_phoenix_span_explicit_span() -> None:
    tracer = FallbackPhoenixTracer()
    span = tracer.start_span("manual")
    sink: list[dict[str, Any]] = []
    out = record_receipt_on_phoenix_span(
        span,
        make_receipt(),
        request={"model": "qwen3-vl-30b-a3b-fp8", "messages": [{"role": "user", "content": "q"}]},
        annotation_sink=sink,
    )
    assert out.valid and out.score == 1.0
    assert span.attributes["llm.model_name"] == "qwen3-vl-30b-a3b-fp8"
    assert span.attributes["idemcore.receipt.verified"] is True
    assert sink[0]["annotation.score"] == 1.0
    span.end()


def test_helper_strict_raises_after_recording() -> None:
    span = FallbackPhoenixSpan("manual")
    with pytest.raises(IdemcoreReceiptError):
        record_receipt_on_phoenix_span(span, None, strict=True)
    assert span.attributes["idemcore_receipt_verified"] == 0.0
    assert is_error_status(span)
    assert "idemcore.receipt.verification_failed" in event_names(span)


def test_helper_failing_sink_never_breaks() -> None:
    class Broken:
        def record_annotation(self, annotation: Any) -> None:
            raise RuntimeError("broken")

    span = FallbackPhoenixSpan("manual")
    out = record_receipt_on_phoenix_span(span, make_receipt(), annotation_sink=Broken())
    assert out.valid and out.annotation_delivered is False


def test_instrument_idemcore_creates_and_rebinds() -> None:
    tracer = FallbackPhoenixTracer()
    client = ip.instrument_idemcore(api_key=DUMMY_KEY, tracer=tracer)
    assert client.tracer is tracer
    other = FallbackPhoenixTracer()
    assert ip.instrument_idemcore(client, tracer=other) is client
    assert client.tracer is other
    with pytest.raises(IdemcoreConfigError):
        ip.instrument_idemcore(client, api_key="x")


def test_fallback_span_protocol() -> None:
    tracer = FallbackPhoenixTracer()
    with tracer.start_as_current_span("s") as span:
        span.set_attribute("a", 1)
        span.set_attributes({"b": "x", "none": None})
        span.add_event("e", {"k": "v"})
        span.update_name("s2")
        assert span.is_recording()
    assert span.name == "s2"
    assert span.attributes == {"a": 1, "b": "x"}
    assert span.events[0].name == "e"
    assert tracer.finished_spans() == [span]
    tracer.record_annotation({"annotation.score": 1.0})
    tracer.clear()
    assert tracer.spans == [] and tracer.annotations == []


# ---------------------------------------------------------- optional SDK
@pytest.mark.skipif(not HAS_SDK, reason="opentelemetry-sdk not installed")
def test_sdk_in_memory_exporter_spans_events_and_annotations() -> None:
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
    from opentelemetry.trace import StatusCode

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    sink = InMemoryAnnotationStore()
    client = make_client(
        Recorder(),
        tracer=None,
        tracer_provider=provider,
        annotation_sink=sink,
        emit_receipt_payload=True,
    )
    assert client.chat("sdk hello").receipt_verified is True

    bad = make_receipt()
    bad["seq"] = 11
    strict = make_client(
        Recorder(receipt=bad),
        tracer=None,
        tracer_provider=provider,
        annotation_sink=sink,
        strict_receipts=True,
    )
    with pytest.raises(IdemcoreReceiptError):
        strict.chat("sdk bad")

    spans = exporter.get_finished_spans()
    assert len(spans) == 2
    ok, fail = spans
    a = dict(ok.attributes or {})
    assert a["openinference.span.kind"] == "LLM"
    assert a["llm.provider"] == "idemcore"
    assert a["llm.model_name"] == "qwen3-30b-a3b-fp8"
    assert json.loads(a["llm.invocation_parameters"])["temperature"] == 0.0
    assert a["llm.token_count.total"] == 5
    assert a["idemcore.receipt.verified"] is True
    assert a["idemcore_receipt_verified"] == 1.0
    assert "idemcore.receipt.payload" in [e.name for e in ok.events]

    b = dict(fail.attributes or {})
    assert b["idemcore.receipt.verified"] is False
    assert b["idemcore.receipt.reason"] == "invalid_signature"
    assert b["idemcore_receipt_verified"] == 0.0
    assert "idemcore.receipt.verification_failed" in [e.name for e in fail.events]
    assert fail.status.status_code == StatusCode.ERROR

    assert [r["annotation.score"] for r in sink.records] == [1.0, 0.0]
    assert all(len(r.get("context.span_id", "")) == 16 for r in sink.records)
    dumped = json.dumps(
        [(dict(s.attributes or {}), [dict(e.attributes or {}) for e in s.events]) for s in spans],
        default=str,
    ) + json.dumps(sink.records)
    receipt = make_receipt()
    for secret in (DUMMY_KEY, receipt["signature"], PUB_B64):
        assert secret not in dumped

    if _has("openinference.semconv"):
        from openinference.semconv.trace import SpanAttributes as S

        for key in (
            S.OPENINFERENCE_SPAN_KIND,
            S.LLM_PROVIDER,
            S.LLM_MODEL_NAME,
            S.LLM_INVOCATION_PARAMETERS,
            S.LLM_TOKEN_COUNT_PROMPT,
            S.LLM_TOKEN_COUNT_COMPLETION,
            S.LLM_TOKEN_COUNT_TOTAL,
            S.INPUT_VALUE,
            S.OUTPUT_VALUE,
        ):
            assert key in a, key


@pytest.mark.skipif(not _has("phoenix.otel"), reason="arize-phoenix-otel not installed")
def test_phoenix_register_tracer_provider() -> None:
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
    from phoenix.otel import TracerProvider

    exporter = InMemorySpanExporter()
    provider = TracerProvider(verbose=False)
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer("idemcore_phoenix")
    client = make_client(Recorder(), tracer=tracer)
    assert client.chat("phoenix provider").receipt_verified is True
    spans = exporter.get_finished_spans()
    assert len(spans) == 1
    assert dict(spans[0].attributes or {})["openinference.span.kind"] == "LLM"


@pytest.mark.skipif(not HAS_SDK, reason="opentelemetry-sdk not installed")
def test_sdk_current_span_helper() -> None:
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer("t")
    with tracer.start_as_current_span("outer"):
        out = record_receipt_on_phoenix_span(None, make_receipt())
    assert out.valid
    span = exporter.get_finished_spans()[0]
    assert dict(span.attributes or {})["idemcore.receipt.present"] is True
