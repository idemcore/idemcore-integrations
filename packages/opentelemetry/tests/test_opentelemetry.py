"""Mocked unit tests for idemcore-opentelemetry (offline and with opentelemetry-sdk)."""

from __future__ import annotations

import base64
import json
import threading
from typing import Any

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

import idemcore_opentelemetry as io
from idemcore_opentelemetry import (
    IdemcoreAPIError,
    IdemcoreConfigError,
    IdemcoreReceiptError,
    IdemcoreTracedClient,
    ReceiptLedger,
    compute_receipt_sha256,
    instrument_idemcore,
    record_receipt_on_span,
    verify_receipt,
)
from idemcore_opentelemetry._otel import OTEL_AVAILABLE, FallbackSpan, FallbackTracer
from idemcore_opentelemetry.receipts import canonical_receipt_bytes

KEY = Ed25519PrivateKey.generate()
PUB_B64 = base64.b64encode(KEY.public_key().public_bytes_raw()).decode()
OTHER_KEY = Ed25519PrivateKey.generate()
DUMMY_KEY = "test-secret-key-value"

try:
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    SDK_AVAILABLE = True
except Exception:  # noqa: BLE001
    SDK_AVAILABLE = False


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


class SpanCollector:
    """Collects finished spans from the fallback tracer or the real SDK exporter."""

    def __init__(self) -> None:
        self.exporter = InMemorySpanExporter() if SDK_AVAILABLE else None
        if SDK_AVAILABLE:
            self.provider = TracerProvider()
            self.provider.add_span_processor(SimpleSpanProcessor(self.exporter))
            self.tracer = self.provider.get_tracer("test")
        else:
            self.provider = None
            self.tracer = FallbackTracer()

    def spans(self) -> list[Any]:
        if SDK_AVAILABLE:
            return list(self.exporter.get_finished_spans())
        return self.tracer.finished_spans()


def make_client(recorder: Any, collector: SpanCollector, **kwargs: Any) -> IdemcoreTracedClient:
    kwargs.setdefault("api_key", DUMMY_KEY)
    kwargs.setdefault("max_retries", 0)
    if isinstance(recorder, Recorder):
        kwargs.setdefault("transport", httpx.MockTransport(recorder))
        kwargs.setdefault("async_transport", httpx.MockTransport(recorder))
    kwargs.setdefault("tracer", collector.tracer)
    return IdemcoreTracedClient(**kwargs)


def events(span: Any, name: str) -> list[Any]:
    return [e for e in span.events if e.name == name]


def status_name(span: Any) -> str:
    return span.status.status_code.name


def all_recorded_text(span: Any) -> str:
    parts = [json.dumps(dict(span.attributes), default=str)]
    for e in span.events:
        parts.append(e.name + json.dumps(dict(e.attributes or {}), default=str))
    parts.append(str(getattr(span.status, "description", "")))
    return " ".join(parts)


# ------------------------------------------------------------------ basics
def test_version_and_exports():
    assert io.__version__ == "0.1.0"
    assert io.DEFAULT_BASE_URL == "https://api.idemcore.net/v1"
    assert io.SUPPORTED_MODELS == ("qwen3-30b-a3b-fp8", "qwen3-coder-30b-a3b-fp8", "qwen3-vl-30b-a3b-fp8")
    assert io.OTEL_AVAILABLE is SDK_AVAILABLE or io.OTEL_AVAILABLE


def test_backend_matches_environment():
    if SDK_AVAILABLE:
        assert OTEL_AVAILABLE
    else:
        assert not OTEL_AVAILABLE
        assert isinstance(FallbackTracer(), FallbackTracer)


def test_defaults_and_endpoint():
    c = SpanCollector()
    client = make_client(Recorder(), c)
    assert client.model == "qwen3-30b-a3b-fp8"
    assert client.endpoint == "https://api.idemcore.net/v1/chat/completions"
    assert client.temperature == 0.0
    assert client.server_address == "api.idemcore.net"


def test_base_url_env(monkeypatch):
    monkeypatch.setenv("IDEMCORE_BASE_URL", "https://example.test/v1/")
    client = make_client(Recorder(), SpanCollector(), base_url=None)
    assert client.endpoint == "https://example.test/v1/chat/completions"


def test_missing_api_key(monkeypatch):
    monkeypatch.delenv("IDEMCORE_API_KEY", raising=False)
    client = make_client(Recorder(), SpanCollector(), api_key=None)
    with pytest.raises(IdemcoreConfigError):
        client.chat("hi")


def test_api_key_from_env(monkeypatch):
    monkeypatch.setenv("IDEMCORE_API_KEY", DUMMY_KEY)
    rec = Recorder()
    client = make_client(rec, SpanCollector(), api_key=None)
    client.chat("hi")
    assert rec.requests[0]["headers"]["authorization"] == f"Bearer {DUMMY_KEY}"


def test_strict_models_rejects_unknown():
    with pytest.raises(IdemcoreConfigError):
        IdemcoreTracedClient("nope", api_key=DUMMY_KEY, strict_models=True)


def test_invalid_max_tokens():
    with pytest.raises(IdemcoreConfigError):
        IdemcoreTracedClient(api_key=DUMMY_KEY, max_tokens=0)


# ------------------------------------------------------------ traced calls
def test_chat_emits_genai_and_receipt_attributes():
    rec = Recorder()
    c = SpanCollector()
    client = make_client(rec, c)
    result = client.chat("hello")
    assert result.content == "answer: hello"
    assert result.receipt_verified is True
    assert rec.requests[0]["url"] == "https://api.idemcore.net/v1/chat/completions"
    assert rec.requests[0]["body"]["temperature"] == 0.0
    spans = c.spans()
    assert len(spans) == 1
    span = spans[0]
    attrs = dict(span.attributes)
    assert span.name == "chat qwen3-30b-a3b-fp8"
    assert attrs["gen_ai.system"] == "idemcore"
    assert attrs["gen_ai.operation.name"] == "chat"
    assert attrs["gen_ai.request.model"] == "qwen3-30b-a3b-fp8"
    assert attrs["gen_ai.request.temperature"] == 0.0
    assert attrs["gen_ai.response.id"] == "chatcmpl-1"
    assert attrs["gen_ai.response.model"] == "qwen3-30b-a3b-fp8"
    assert list(attrs["gen_ai.response.finish_reasons"]) == ["stop"]
    assert attrs["gen_ai.usage.input_tokens"] == 3
    assert attrs["gen_ai.usage.output_tokens"] == 2
    assert attrs["idemcore.receipt.present"] is True
    assert attrs["idemcore.receipt.sha256"] == compute_receipt_sha256(rec.receipt)
    assert attrs["idemcore.receipt.verified"] is True
    assert attrs["idemcore.receipt.key_id"] == "idemcore-key-1"
    assert events(span, "idemcore.receipt.verification_failed") == []
    assert status_name(span) == "UNSET"
    assert result.span is not None


def test_temperature_always_zero():
    rec = Recorder()
    client = make_client(rec, SpanCollector(), temperature=0.9, extra_body={"temperature": 0.7})
    client.chat("x", temperature=1.5, extra_body={"temperature": 0.3, "top_p": 0.5})
    body = rec.requests[0]["body"]
    assert body["temperature"] == 0.0
    assert body["top_p"] == 0.5


@pytest.mark.parametrize("model", ["qwen3-30b-a3b-fp8", "qwen3-coder-30b-a3b-fp8", "qwen3-vl-30b-a3b-fp8"])
def test_all_models(model):
    rec = Recorder()
    c = SpanCollector()
    client = make_client(rec, c, model=model)
    client.chat("hi")
    assert rec.requests[0]["body"]["model"] == model
    assert dict(c.spans()[0].attributes)["gen_ai.request.model"] == model


def test_per_call_model_stop_and_max_tokens():
    rec = Recorder()
    c = SpanCollector()
    client = make_client(rec, c, system_prompt="be brief")
    client.chat([{"role": "user", "content": "q"}], model="qwen3-vl-30b-a3b-fp8", stop="END", max_tokens=9)
    body = rec.requests[0]["body"]
    assert body["model"] == "qwen3-vl-30b-a3b-fp8"
    assert body["stop"] == ["END"]
    assert body["max_tokens"] == 9
    assert body["messages"][0] == {"role": "system", "content": "be brief"}
    assert dict(c.spans()[0].attributes)["gen_ai.request.max_tokens"] == 9


def test_receipt_from_header():
    rec = Recorder(header_receipt=True)
    c = SpanCollector()
    result = make_client(rec, c).chat("hi")
    assert result.receipt == rec.receipt
    assert dict(c.spans()[0].attributes)["idemcore.receipt.verified"] is True


async def test_achat_emits_attributes():
    rec = Recorder()
    c = SpanCollector()
    client = make_client(rec, c)
    result = await client.achat("async hello", temperature=0.8)
    assert result.content == "answer: async hello"
    assert rec.requests[0]["body"]["temperature"] == 0.0
    attrs = dict(c.spans()[0].attributes)
    assert attrs["gen_ai.system"] == "idemcore"
    assert attrs["idemcore.receipt.verified"] is True
    await client.aclose()


# --------------------------------------------------------- receipt failures
def _assert_failure_event(span: Any, reason: str) -> None:
    evs = events(span, "idemcore.receipt.verification_failed")
    assert len(evs) == 1
    assert evs[0].attributes["idemcore.receipt.reason"] == reason


def test_missing_receipt_event_non_strict():
    c = SpanCollector()
    result = make_client(Recorder(receipt=None), c).chat("hi")
    assert result.receipt is None
    span = c.spans()[0]
    attrs = dict(span.attributes)
    assert attrs["idemcore.receipt.present"] is False
    assert attrs["idemcore.receipt.verified"] is False
    _assert_failure_event(span, "missing_receipt")
    assert status_name(span) == "UNSET"


def test_tampered_receipt_event():
    receipt = make_receipt()
    receipt["output_sha256"] = "f" * 64
    c = SpanCollector()
    result = make_client(Recorder(receipt=receipt), c).chat("hi")
    assert result.receipt_verified is False
    span = c.spans()[0]
    assert dict(span.attributes)["idemcore.receipt.verified"] is False
    _assert_failure_event(span, "invalid_signature")


def test_malformed_receipt_event():
    c = SpanCollector()
    make_client(Recorder(receipt={"foo": "bar"}), c).chat("hi")
    span = c.spans()[0]
    assert dict(span.attributes)["idemcore.receipt.verified"] is False
    assert len(events(span, "idemcore.receipt.verification_failed")) == 1


def test_strict_missing_receipt_raises_and_sets_error():
    c = SpanCollector()
    client = make_client(Recorder(receipt=None), c, strict_receipts=True)
    with pytest.raises(IdemcoreReceiptError) as info:
        client.chat("hi")
    assert info.value.verification.reason == "missing_receipt"
    span = c.spans()[0]
    _assert_failure_event(span, "missing_receipt")
    assert status_name(span) == "ERROR"


async def test_strict_tampered_async_raises():
    receipt = make_receipt()
    receipt["seq"] = 99
    c = SpanCollector()
    client = make_client(Recorder(receipt=receipt), c, strict_receipts=True)
    with pytest.raises(IdemcoreReceiptError):
        await client.achat("hi")
    assert status_name(c.spans()[0]) == "ERROR"


def test_strict_valid_receipt_passes():
    c = SpanCollector()
    result = make_client(Recorder(), c, strict_receipts=True).chat("hi")
    assert result.receipt_verified
    assert status_name(c.spans()[0]) == "UNSET"


def test_pinned_public_key_mismatch():
    other_pub = base64.b64encode(OTHER_KEY.public_key().public_bytes_raw()).decode()
    c = SpanCollector()
    make_client(Recorder(), c, public_key=other_pub).chat("hi")
    _assert_failure_event(c.spans()[0], "invalid_signature")


def test_verify_disabled_records_presence_without_event():
    c = SpanCollector()
    make_client(Recorder(receipt=None), c, verify_receipts=False).chat("hi")
    span = c.spans()[0]
    attrs = dict(span.attributes)
    assert attrs["idemcore.receipt.present"] is False
    assert "idemcore.receipt.verified" not in attrs
    assert events(span, "idemcore.receipt.verification_failed") == []


# ------------------------------------------------------------- no secrets
def test_no_secrets_in_spans():
    c = SpanCollector()
    make_client(Recorder(), c).chat("hi")
    receipt = make_receipt()
    receipt["output_sha256"] = "a" * 64
    make_client(Recorder(receipt=receipt), c, strict_receipts=False).chat("hi")
    make_client(Recorder(status=401), c)
    with pytest.raises(IdemcoreAPIError):
        make_client(Recorder(status=401), c).chat("hi")
    for span in c.spans():
        text = all_recorded_text(span).lower()
        assert DUMMY_KEY not in text
        assert "bearer" not in text
        assert "authorization" not in text
        assert make_receipt()["signature"].lower() not in text
        assert PUB_B64.lower() not in text
        for key in span.attributes:
            assert "api_key" not in key and "secret" not in key


# ------------------------------------------------------------ HTTP errors
def test_http_error_sets_error_status():
    c = SpanCollector()
    with pytest.raises(IdemcoreAPIError) as info:
        make_client(Recorder(status=400), c).chat("hi")
    assert info.value.status_code == 400
    span = c.spans()[0]
    assert status_name(span) == "ERROR"
    assert dict(span.attributes)["error.type"] == "400"


async def test_async_http_error():
    c = SpanCollector()
    with pytest.raises(IdemcoreAPIError):
        await make_client(Recorder(status=500), c).achat("hi")
    assert status_name(c.spans()[0]) == "ERROR"


def test_retry_then_success():
    rec = Recorder(fail_times=1)
    c = SpanCollector()
    client = make_client(rec, c, max_retries=2)
    client._retry_delay = lambda attempt: 0.0  # type: ignore[method-assign]
    assert client.chat("hi").content == "answer: hi"
    assert len(rec.requests) == 2


def test_bad_response_body():
    c = SpanCollector()
    with pytest.raises(IdemcoreAPIError):
        make_client(Recorder(body=b"not json"), c).chat("hi")
    with pytest.raises(IdemcoreAPIError):
        make_client(Recorder(body=json.dumps({"choices": []}).encode()), c).chat("hi")


def test_connection_error():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down", request=request)

    c = SpanCollector()
    client = IdemcoreTracedClient(
        api_key=DUMMY_KEY, max_retries=0, transport=httpx.MockTransport(handler), tracer=c.tracer
    )
    with pytest.raises(IdemcoreAPIError):
        client.chat("hi")
    assert status_name(c.spans()[0]) == "ERROR"


def test_close_clients():
    client = make_client(Recorder(), SpanCollector())
    with client:
        client.chat("hi")
    client.close()


# -------------------------------------------------------- ledger and log
def test_receipt_log_path_jsonl(tmp_path):
    path = tmp_path / "logs" / "receipts.jsonl"
    client = make_client(Recorder(), SpanCollector(), receipt_log_path=path)
    client.chat("a")
    client.chat("b")
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(lines) == 2
    assert lines[1]["request_index"] == 1
    assert lines[0]["receipt_verified"] is True
    assert DUMMY_KEY not in path.read_text()


def test_ledger_and_clear():
    client = make_client(Recorder(), SpanCollector())
    client.chat("a")
    client.chat("b")
    assert len(client.ledger) == 2
    assert client.last_receipt is not None
    assert client.last_receipt_entry.response_id == "chatcmpl-2"
    assert len(client.receipts) == 2
    client.clear_receipts()
    assert len(client.ledger) == 0


def test_ledger_thread_safety():
    ledger = ReceiptLedger()

    def worker(i: int) -> None:
        for j in range(50):
            ledger.record({"i": i, "j": j})

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(ledger) == 400
    entries = ledger.receipt_entries
    entries[0].receipt["i"] = -1
    assert ledger.receipt_entries[0].receipt["i"] != -1


def test_shared_ledger():
    ledger = ReceiptLedger()
    make_client(Recorder(), SpanCollector(), ledger=ledger).chat("a")
    make_client(Recorder(), SpanCollector(), ledger=ledger).chat("b")
    assert len(ledger) == 2


# ------------------------------------------------------------- verification
def test_verify_receipt_valid():
    receipt = make_receipt()
    res = verify_receipt(receipt)
    assert res.valid and res.reason == "ok" and res.key_id == "idemcore-key-1"
    assert verify_receipt(receipt, expected_sha256=compute_receipt_sha256(receipt)).valid


def test_verify_receipt_tampered_and_wrong_key():
    receipt = make_receipt()
    receipt["seq"] = 5
    assert verify_receipt(receipt).reason == "invalid_signature"
    assert verify_receipt(make_receipt(), expected_sha256="0" * 64).reason == "sha256_mismatch"
    other = base64.b64encode(OTHER_KEY.public_key().public_bytes_raw()).decode()
    assert not verify_receipt(make_receipt(), public_key=other).valid


@pytest.mark.parametrize("bad", [None, {}, "text", 5])
def test_verify_receipt_missing_or_malformed(bad):
    assert verify_receipt(bad).valid is False


def test_verify_receipt_missing_signature_and_key():
    receipt = make_receipt()
    unsigned = {k: v for k, v in receipt.items() if k != "signature"}
    assert verify_receipt(unsigned).reason == "missing_signature"
    nokey = {k: v for k, v in unsigned.items() if k != "public_key"}
    nokey["signature"] = receipt["signature"]
    assert verify_receipt(nokey).reason == "missing_public_key"
    bad_sig = dict(receipt, signature="zz")
    assert verify_receipt(bad_sig).reason == "invalid_signature_encoding"


# ------------------------------------------------------------- helpers
def test_record_receipt_on_span_explicit_span():
    span = FallbackSpan("manual")
    res = record_receipt_on_span(span, make_receipt())
    assert res.valid
    assert span.attributes["idemcore.receipt.verified"] is True
    span2 = FallbackSpan("manual2")
    record_receipt_on_span(span2, None, strict=True)
    assert span2.events[0].name == "idemcore.receipt.verification_failed"
    assert span2.status.status_code.name == "ERROR"
    assert record_receipt_on_span(None, make_receipt()).valid


def test_instrument_idemcore_creates_and_rebinds():
    c = SpanCollector()
    rec = Recorder()
    client = instrument_idemcore(
        api_key=DUMMY_KEY,
        tracer=c.tracer,
        transport=httpx.MockTransport(rec),
        async_transport=httpx.MockTransport(rec),
    )
    assert isinstance(client, IdemcoreTracedClient)
    client.chat("hi")
    assert len(c.spans()) == 1
    c2 = SpanCollector()
    assert instrument_idemcore(client, tracer=c2.tracer) is client
    client.chat("again")
    assert len(c2.spans()) == 1
    with pytest.raises(IdemcoreConfigError):
        instrument_idemcore(client, model="qwen3-vl-30b-a3b-fp8")


def test_fallback_span_protocol():
    tracer = FallbackTracer()
    with tracer.start_as_current_span("s") as span:
        span.set_attribute("a", 1)
        span.set_attribute("skip", None)
        span.set_attributes({"b": ["x"]})
        span.add_event("e", {"k": "v"})
        span.update_name("s2")
        assert span.is_recording()
    assert tracer.spans[0].name == "s2"
    assert "skip" not in span.attributes
    with pytest.raises(ValueError), tracer.start_as_current_span("boom"):
        raise ValueError("x")
    assert tracer.spans[1].status.status_code.name == "ERROR"
    tracer.clear()
    assert tracer.spans == []


# ------------------------------------------------------- real SDK checks
@pytest.mark.skipif(not SDK_AVAILABLE, reason="opentelemetry-sdk not installed")
def test_sdk_in_memory_exporter_spans_and_failure_event():
    from opentelemetry.trace import StatusCode

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    rec = Recorder()
    client = instrument_idemcore(
        tracer_provider=provider,
        api_key=DUMMY_KEY,
        transport=httpx.MockTransport(rec),
    )
    client.chat("hi")
    bad = make_receipt()
    bad["seq"] = 42
    rec_bad = Recorder(receipt=bad)
    strict = instrument_idemcore(
        tracer_provider=provider,
        api_key=DUMMY_KEY,
        strict_receipts=True,
        transport=httpx.MockTransport(rec_bad),
    )
    with pytest.raises(IdemcoreReceiptError):
        strict.chat("hi")
    spans = exporter.get_finished_spans()
    assert len(spans) == 2
    ok, failed = spans
    assert ok.attributes["gen_ai.system"] == "idemcore"
    assert ok.attributes["idemcore.receipt.verified"] is True
    assert ok.instrumentation_scope.name == "idemcore_opentelemetry"
    assert failed.attributes["idemcore.receipt.verified"] is False
    assert [e.name for e in failed.events if e.name.startswith("idemcore.")] == [
        "idemcore.receipt.verification_failed"
    ]
    assert failed.status.status_code == StatusCode.ERROR


@pytest.mark.skipif(not SDK_AVAILABLE, reason="opentelemetry-sdk not installed")
def test_sdk_current_span_helper():
    from opentelemetry import trace

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer("outer")
    with tracer.start_as_current_span("outer"):
        record_receipt_on_span(None, None)
    span = exporter.get_finished_spans()[0]
    assert span.attributes["idemcore.receipt.present"] is False
    assert any(e.name == "idemcore.receipt.verification_failed" for e in span.events)
    assert trace.get_current_span() is not None
