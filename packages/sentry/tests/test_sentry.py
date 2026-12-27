"""Mocked unit tests for idemcore-sentry (offline, no network, no Sentry DSN or credentials)."""

from __future__ import annotations

import base64
import json
import subprocess
import sys
import threading
from typing import Any

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

import idemcore_sentry as ics
from idemcore_sentry import (
    AsyncIdemcoreSentryClient,
    FallbackSentryHub,
    HttpResponse,
    IdemcoreAPIError,
    IdemcoreConfigError,
    IdemcoreReceiptError,
    IdemcoreSentryClient,
    NoOpSentryHub,
    ReceiptLedger,
    arecord_receipt_in_sentry,
    compute_receipt_sha256,
    record_receipt_in_sentry,
    redacted_receipt,
    verify_receipt,
)
from idemcore_sentry import receipts as receipts_mod
from idemcore_sentry.receipts import canonical_receipt_bytes

KEY = Ed25519PrivateKey.generate()
PUB_B64 = base64.b64encode(KEY.public_key().public_bytes_raw()).decode()
DUMMY_KEY = "test-idemcore-secret-value"
DUMMY_DSN = "sentry-dsn-test-value-not-real"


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
        body: Any = None,
    ) -> None:
        self.requests: list[dict[str, Any]] = []
        self.receipt = make_receipt() if receipt == "default" else receipt
        self.status = status
        self.header_receipt = header_receipt
        self.fail_times = fail_times
        self.reply = reply
        self.body = body
        self.lock = threading.Lock()
        self.raise_times = 0

    def __call__(
        self, method: str, url: str, headers: Any, body: bytes | None, timeout: float
    ) -> Any:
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
        if self.body is not None:
            return HttpResponse(200, {}, self.body)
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


class FakeSentrySdk:
    """Duck-typed sentry_sdk module recording calls."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.spans: list[FakeSpan] = []
        self.breadcrumbs: list[dict[str, Any]] = []
        self.contexts: dict[str, Any] = {}
        self.tags: dict[str, Any] = {}
        self.captured: list[Any] = []

    def start_span(
        self, op: str | None = None, name: str | None = None, description: str | None = None
    ) -> Any:
        self.calls.append(("start_span", {"op": op, "name": name, "description": description}))
        span = FakeSpan(op, name)
        self.spans.append(span)
        outer = self

        class _CM:
            def __enter__(self) -> Any:
                return span

            def __exit__(self, *exc: object) -> bool:
                outer.calls.append(("exit", {"exc": exc[0]}))
                span.finished = True
                return False

        return _CM()

    def add_breadcrumb(self, **kwargs: Any) -> None:
        self.breadcrumbs.append(kwargs)

    def set_context(self, key: str, value: Any) -> None:
        self.contexts[key] = value

    def set_tag(self, key: str, value: Any = None) -> None:
        self.tags[key] = value

    def capture_exception(self, error: Any = None, **kwargs: Any) -> None:
        self.captured.append(("exception", type(error).__name__))

    def capture_message(self, message: str, level: str | None = None, **kwargs: Any) -> None:
        self.captured.append(("message", message, level))


class FakeSpan:
    """Sentry-style span with set_data / set_tag / set_status."""

    def __init__(self, op: str | None = None, name: str | None = None) -> None:
        self.op = op
        self.name = name
        self.data: dict[str, Any] = {}
        self.tags: dict[str, Any] = {}
        self.status: str | None = None
        self.finished = False

    def set_data(self, key: str, value: Any) -> None:
        self.data[key] = value

    def set_tag(self, key: str, value: Any = None) -> None:
        self.tags[key] = value

    def set_status(self, status: str) -> None:
        self.status = status


class AttributeSpan:
    """OpenTelemetry-style span exposing set_attribute and set_status."""

    def __init__(self) -> None:
        self.attributes: dict[str, Any] = {}
        self.status: str | None = None

    def set_attribute(self, key: str, value: Any) -> None:
        self.attributes[key] = value

    def set_status(self, status: str) -> None:
        self.status = status


class BrokenHub:
    """Target whose methods raise; observability must never break inference."""

    def start_span(self, **kwargs: Any) -> Any:
        raise RuntimeError("sentry down")

    def add_breadcrumb(self, **kwargs: Any) -> None:
        raise RuntimeError("sentry down")

    def set_context(self, key: str, value: Any) -> None:
        raise RuntimeError("sentry down")

    def set_tag(self, key: str, value: Any) -> None:
        raise RuntimeError("sentry down")


class CrumbDictHub:
    """Scope-like object whose add_breadcrumb accepts a dict crumb and has no start_span."""

    def __init__(self) -> None:
        self.breadcrumbs: list[Any] = []
        self.contexts: dict[str, Any] = {}

    def add_breadcrumb(self, crumb: Any) -> None:
        if not isinstance(crumb, dict):
            raise TypeError("dict crumb expected")
        self.breadcrumbs.append(crumb)

    def set_context(self, key: str, value: Any) -> None:
        self.contexts[key] = value


def make_client(transport: Any, **kwargs: Any) -> IdemcoreSentryClient:
    kwargs.setdefault("api_key", DUMMY_KEY)
    return IdemcoreSentryClient(transport=transport, **kwargs)


def make_async_client(transport: Any, **kwargs: Any) -> AsyncIdemcoreSentryClient:
    kwargs.setdefault("api_key", DUMMY_KEY)
    return AsyncIdemcoreSentryClient(transport=transport, **kwargs)


def _dump(value: Any) -> str:
    return json.dumps(value, default=lambda o: getattr(o, "to_dict", repr)())


def _hub_dump(hub: FallbackSentryHub) -> str:
    return _dump(
        {
            "spans": [s.to_dict() for s in hub.spans],
            "breadcrumbs": hub.breadcrumbs,
            "contexts": hub.contexts,
            "tags": hub.tags,
            "captured": hub.captured,
        }
    )


def _forbidden(receipt: dict[str, Any]) -> list[str]:
    return [DUMMY_KEY, DUMMY_DSN, receipt["signature"], PUB_B64]


# ------------------------------------------------------------------ config
def test_version_and_exports() -> None:
    assert ics.__version__ == "0.1.0"
    for name in (
        "IdemcoreSentryClient",
        "AsyncIdemcoreSentryClient",
        "record_receipt_in_sentry",
        "FallbackSentryHub",
        "FallbackSentrySpan",
        "NoOpSentryHub",
        "ReceiptLedger",
        "verify_receipt",
    ):
        assert name in ics.__all__
        assert hasattr(ics, name)


def test_requires_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("IDEMCORE_API_KEY", raising=False)
    with pytest.raises(IdemcoreConfigError):
        IdemcoreSentryClient()


def test_env_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("IDEMCORE_API_KEY", DUMMY_KEY)
    client = IdemcoreSentryClient(transport=Recorder())
    assert client.chat("hi").content == "answer: hi"


def test_unsupported_model() -> None:
    with pytest.raises(IdemcoreConfigError):
        make_client(Recorder(), model="other-model")


MODEL_NAMES = ("qwen3-30b-a3b-fp8", "qwen3-coder-30b-a3b-fp8", "qwen3-vl-30b-a3b-fp8")


@pytest.mark.parametrize("model", MODEL_NAMES)
def test_supported_models(model: str) -> None:
    rec = Recorder()
    hub = FallbackSentryHub()
    result = make_client(rec, model=model, sentry=hub).chat("hi")
    assert rec.requests[0]["body"]["model"] == model
    assert result.span["metadata"]["model"] == model


def test_three_models() -> None:
    assert ics.SUPPORTED_MODELS == MODEL_NAMES
    assert ics.DEFAULT_MODEL == "qwen3-30b-a3b-fp8"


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
def test_sync_completion_records_genai_span() -> None:
    hub = FallbackSentryHub()
    rec = Recorder()
    result = make_client(rec, sentry=hub).chat("hi")
    assert result.content == "answer: hi"
    assert result.verified and result.receipt_verified and result.key_id == "idemcore-key-1"
    assert len(hub.spans) == 1
    span = hub.spans[0]
    assert span.op == "gen_ai.chat"
    assert span.name == "chat qwen3-30b-a3b-fp8"
    assert span.finished
    data = span.data
    assert data["gen_ai.system"] == "idemcore"
    assert data["gen_ai.operation.name"] == "chat"
    assert data["gen_ai.request.model"] == "qwen3-30b-a3b-fp8"
    assert data["gen_ai.response.model"] == "qwen3-30b-a3b-fp8"
    assert data["gen_ai.usage.input_tokens"] == 3
    assert data["gen_ai.usage.output_tokens"] == 2
    assert data["gen_ai.usage.total_tokens"] == 5
    assert data["idemcore.receipt.present"] is True
    assert data["idemcore.receipt.verified"] is True
    assert data["idemcore.receipt.sha256"] == compute_receipt_sha256(make_receipt())
    assert data["idemcore.receipt.key_id"] == "idemcore-key-1"
    assert data["idemcore.receipt.id"] == "rcpt-1"
    assert data["receipt_id"] == "rcpt-1"
    assert data["chain_digest"] == f"{101:064x}"
    assert data["model"] == "qwen3-30b-a3b-fp8"
    assert data["verified"] is True
    assert "idemcore.receipt.reason" not in data
    assert json.loads(data["idemcore.input"]) == [{"role": "user", "content": "hi"}]
    assert json.loads(data["idemcore.output"])[0]["content"] == "answer: hi"
    assert span.status == "ok"
    assert span.tags["idemcore.receipt.verified"] == "true"
    assert span.tags["gen_ai.system"] == "idemcore"
    assert result.metadata["idemcore.receipt.verified"] is True
    assert rec.requests[0]["headers"]["authorization"] == f"Bearer {DUMMY_KEY}"
    assert "start_span" in result.span["written"]


def test_breadcrumb_and_context_recorded() -> None:
    hub = FallbackSentryHub()
    make_client(Recorder(), sentry=hub).chat("hi")
    crumb = hub.breadcrumbs[0]
    assert crumb["category"] == "gen_ai.idemcore"
    assert crumb["level"] == "info"
    assert "verified" in crumb["message"]
    assert crumb["data"]["idemcore.receipt.verified"] is True
    assert "idemcore.input" not in crumb["data"]
    ctx = hub.contexts["idemcore_receipt"]
    assert ctx["idemcore.receipt.id"] == "rcpt-1"
    assert ctx["chain_digest"] == f"{101:064x}"
    assert ctx["status"] == "ok"
    assert hub.tags["idemcore.receipt.verified"] == "true"


def test_duck_typed_sentry_sdk_module() -> None:
    sdk = FakeSentrySdk()
    result = make_client(Recorder(), sentry=sdk).chat("hi")
    assert sdk.calls[0][0] == "start_span"
    assert sdk.calls[0][1]["op"] == "gen_ai.chat"
    span = sdk.spans[0]
    assert span.data["idemcore.receipt.verified"] is True
    assert span.status == "ok"
    assert span.finished
    assert sdk.breadcrumbs[0]["category"] == "gen_ai.idemcore"
    assert sdk.contexts["idemcore_receipt"]["verified"] is True
    assert "set_context" in result.span["written"]


def test_plain_span_target() -> None:
    span = FakeSpan()
    hub_client = make_client(Recorder(), sentry=span)
    hub_client.chat("hi")
    assert span.data["idemcore.receipt.verified"] is True
    assert span.status == "ok"
    assert span.tags["idemcore.receipt.id"] == "rcpt-1"


def test_attribute_span_target() -> None:
    span = AttributeSpan()
    record_receipt_in_sentry(span, make_receipt())
    assert span.attributes["idemcore.receipt.verified"] is True
    assert span.status == "ok"


def test_hub_plus_existing_span_argument() -> None:
    sdk = FakeSentrySdk()
    span = FakeSpan()
    client = make_client(Recorder(), sentry=sdk)
    result = client.chat("hi", span=span, record=True)
    assert span.data["idemcore.receipt.verified"] is True
    assert sdk.spans == []
    assert sdk.breadcrumbs
    assert result.verified


def test_scope_like_target_without_start_span() -> None:
    hub = CrumbDictHub()
    record_receipt_in_sentry(hub, make_receipt())
    assert hub.breadcrumbs[0]["category"] == "gen_ai.idemcore"
    assert hub.contexts["idemcore_receipt"]["verified"] is True


def test_default_target_is_fallback() -> None:
    client = make_client(Recorder())
    assert isinstance(client.sentry, FallbackSentryHub)
    client.chat("hi")
    assert len(client.sentry.spans) == 1


def test_header_receipt() -> None:
    hub = FallbackSentryHub()
    result = make_client(Recorder(header_receipt=True), sentry=hub).chat("hi")
    assert result.verified
    assert hub.spans[0].data["idemcore.receipt.verified"] is True


def test_system_prompt_and_message_forms() -> None:
    rec = Recorder()
    client = make_client(rec, system_prompt="be brief")
    client.chat([{"role": "user", "content": [{"type": "text", "text": "hi"}]}])
    msgs = rec.requests[0]["body"]["messages"]
    assert msgs[0] == {"role": "system", "content": "be brief"}
    assert msgs[1]["content"] == "hi"
    client.chat(prompt="from prompt", stop="x", max_tokens=5)
    assert rec.requests[1]["body"]["messages"][-1]["content"] == "from prompt"
    assert rec.requests[1]["body"]["max_tokens"] == 5


def test_missing_prompt_and_bad_message() -> None:
    client = make_client(Recorder())
    with pytest.raises(IdemcoreConfigError):
        client.chat()
    with pytest.raises(IdemcoreConfigError):
        client.chat([object()])
    with pytest.raises(IdemcoreConfigError):
        client.chat([])


def test_custom_metadata_and_tags_sanitized() -> None:
    hub = FallbackSentryHub()
    client = make_client(
        Recorder(),
        sentry=hub,
        metadata={"team": "qa", "api_key": DUMMY_KEY, "sentry_dsn": DUMMY_DSN},
        tags={"env": "test", "authorization": "Bearer x"},
    )
    client.chat("hi", metadata={"extra": "1"}, tags={"call": "yes"})
    data = hub.spans[0].data
    assert data["team"] == "qa" and data["extra"] == "1"
    assert "api_key" not in data and "sentry_dsn" not in data
    tags = hub.spans[0].tags
    assert tags["env"] == "test" and tags["call"] == "yes"
    assert "authorization" not in tags


def test_retry_then_success() -> None:
    rec = Recorder(fail_times=2)
    assert make_client(rec).chat("hi").content == "answer: hi"
    assert len(rec.requests) == 3


def test_retry_on_transport_error() -> None:
    rec = Recorder()
    rec.raise_times = 1
    assert make_client(rec).chat("hi").verified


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
    with pytest.raises(IdemcoreAPIError):
        make_client(Recorder(body=b"not json")).chat("hi")
    with pytest.raises(IdemcoreAPIError):
        make_client(Recorder(body=b"[1, 2]")).chat("hi")


def test_tuple_transport_response() -> None:
    def tr(method: str, url: str, headers: Any, body: Any, timeout: float) -> Any:
        q = json.loads(body)
        out = {
            "id": "x",
            "model": q["model"],
            "choices": [{"message": {"content": "ok"}}],
            "idemcore_receipt": make_receipt(),
        }
        return (200, {}, out)

    assert make_client(tr).chat("hi").verified


def test_context_manager() -> None:
    with make_client(Recorder()) as client:
        assert client.chat("hi").verified
    client.close()


def test_observability_errors_do_not_break_chat() -> None:
    result = make_client(Recorder(), sentry=BrokenHub()).chat("hi")
    assert result.content == "answer: hi" and result.verified


def test_record_disabled_per_call() -> None:
    hub = FallbackSentryHub()
    result = make_client(Recorder(), sentry=hub).chat("hi", record=False)
    assert result.verified and hub.spans == [] and hub.breadcrumbs == []


def test_jsonl_receipt_log(tmp_path: Any) -> None:
    log = tmp_path / "logs" / "receipts.jsonl"
    client = make_client(Recorder(), receipt_log_path=log)
    client.chat("hi")
    client.chat("again")
    lines = log.read_text().strip().splitlines()
    assert len(lines) == 2
    stored = json.loads(lines[0])
    assert verify_receipt(stored["receipt"]).valid


def test_ledger_thread_safe_and_copies() -> None:
    ledger = ReceiptLedger()
    client = make_client(Recorder(), ledger=ledger)

    def run() -> None:
        for _ in range(5):
            client.chat("hi")

    threads = [threading.Thread(target=run) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(ledger) == 20
    assert len(client.receipts) == 20
    copy_ = ledger.last_receipt
    assert copy_ is not None
    copy_["seq"] = -1
    assert ledger.last_receipt["seq"] != -1  # type: ignore[index]
    assert ledger.last_receipt_entry is not None
    assert len(ledger.receipt_entries) == 20
    client.clear_receipts()
    assert len(ledger) == 0 and ledger.last_receipt is None


# ------------------------------------------------------------------ receipts
def test_missing_receipt_non_strict() -> None:
    hub = FallbackSentryHub()
    result = make_client(Recorder(receipt=None), sentry=hub).chat("hi")
    assert not result.verified
    assert result.verification.reason == "missing_receipt"
    data = hub.spans[0].data
    assert data["idemcore.receipt.present"] is False
    assert data["idemcore.receipt.reason"] == "missing_receipt"
    assert hub.spans[0].status == "internal_error"
    assert hub.breadcrumbs[0]["level"] == "warning"


def _tampered() -> dict[str, Any]:
    receipt = make_receipt()
    receipt["seq"] = 42
    return receipt


def test_missing_receipt_strict_fail_closed() -> None:
    hub = FallbackSentryHub()
    client = make_client(Recorder(receipt=None), sentry=hub, strict_receipts=True)
    with pytest.raises(IdemcoreReceiptError) as info:
        client.chat("hi")
    assert info.value.verification is not None
    assert hub.spans[0].data["idemcore.receipt.reason"] == "missing_receipt"
    assert hub.breadcrumbs[0]["level"] == "warning"
    assert "idemcore_receipt" in hub.contexts
    assert any(c["kind"] == "message" for c in hub.captured)


def test_strict_with_recording_disabled_still_writes_failure() -> None:
    hub = FallbackSentryHub()
    client = make_client(
        Recorder(receipt=None), sentry=hub, strict_receipts=True, record_spans=False
    )
    with pytest.raises(IdemcoreReceiptError):
        client.chat("hi")
    assert len(hub.spans) == 1


def test_tampered_receipt_strict() -> None:
    hub = FallbackSentryHub()
    client = make_client(Recorder(receipt=_tampered()), sentry=hub, strict_receipts=True)
    with pytest.raises(IdemcoreReceiptError):
        client.chat("hi")
    span = hub.spans[0]
    assert span.data["idemcore.receipt.verified"] is False
    assert span.data["idemcore.receipt.reason"] == "invalid_signature"
    assert span.status == "data_loss"


def test_tampered_receipt_non_strict() -> None:
    hub = FallbackSentryHub()
    result = make_client(Recorder(receipt=_tampered()), sentry=hub).chat("hi")
    assert not result.verified
    assert hub.spans[0].data["idemcore.receipt.reason"] == "invalid_signature"
    assert hub.captured == []


def test_strict_passes_on_valid_receipt() -> None:
    assert make_client(Recorder(), strict_receipts=True).chat("hi").verified


def test_malformed_signature_records_failure() -> None:
    receipt = make_receipt()
    receipt["signature"] = "zz"
    result = make_client(Recorder(receipt=receipt)).chat("hi")
    assert result.verification.reason == "invalid_signature_encoding"


def test_wrong_public_key_fails() -> None:
    other = Ed25519PrivateKey.generate().public_key().public_bytes_raw()
    res = verify_receipt(make_receipt(), public_key=other)
    assert not res.valid and res.reason == "invalid_signature"


def test_verify_disabled_records_unverified() -> None:
    hub = FallbackSentryHub()
    result = make_client(Recorder(), sentry=hub, verify_receipts=False).chat("hi")
    assert result.verification.reason == "verification_skipped"
    assert hub.spans[0].data["idemcore.receipt.verified"] is False


def test_sha256_mismatch() -> None:
    res = verify_receipt(make_receipt(), expected_sha256="0" * 64)
    assert res.reason == "sha256_mismatch" and not res.hash_verified


def test_verify_receipt_reasons() -> None:
    assert verify_receipt(None).reason == "missing_receipt"
    receipt = make_receipt()
    no_sig = {k: v for k, v in receipt.items() if k != "signature"}
    assert verify_receipt(no_sig).reason == "missing_signature"
    no_key = {k: v for k, v in receipt.items() if k != "public_key"}
    assert verify_receipt(no_key).reason == "missing_public_key"
    bad_key = dict(receipt, public_key="AAAA")
    assert verify_receipt(bad_key).reason == "invalid_public_key"
    assert verify_receipt(receipt).valid
    assert verify_receipt(receipt, signature=receipt["signature"]).valid


def test_capture_errors_configured() -> None:
    hub = FallbackSentryHub()
    make_client(Recorder(receipt=None), sentry=hub, capture_errors=True).chat("hi")
    assert hub.captured and hub.captured[0]["kind"] == "message"


# ------------------------------------------------------------------ privacy / payload
def test_privacy_mode_redacts_prompt_and_output() -> None:
    hub = FallbackSentryHub()
    result = make_client(Recorder(), sentry=hub, privacy_mode=True).chat("secret prompt")
    data = hub.spans[0].data
    assert data["idemcore.input"] == "[redacted]"
    assert data["idemcore.output"] == "[redacted]"
    assert "secret prompt" not in _hub_dump(hub)
    assert "answer:" not in _hub_dump(hub)
    assert data["idemcore.receipt.sha256"] == result.receipt_sha256
    assert data["idemcore.receipt.verified"] is True


def test_per_call_privacy_mode() -> None:
    hub = FallbackSentryHub()
    make_client(Recorder(), sentry=hub).chat("secret prompt", privacy_mode=True)
    assert hub.spans[0].data["idemcore.input"] == "[redacted]"


def test_privacy_mode_plain_span() -> None:
    span = FakeSpan()
    record_receipt_in_sentry(
        span, make_receipt(), input_data="p", output_data="o", privacy_mode=True
    )
    assert span.data["idemcore.input"] == "[redacted]"
    assert span.data["idemcore.output"] == "[redacted]"


def test_attach_redacted_payload() -> None:
    hub = FallbackSentryHub()
    receipt = make_receipt()
    make_client(Recorder(receipt=receipt), sentry=hub, attach_receipts=True).chat("hi")
    data = hub.spans[0].data
    path = f"receipts/{compute_receipt_sha256(receipt)}.json"
    payload = json.loads(data[path]) if isinstance(data[path], str) else data[path]
    assert "signature" not in payload and "public_key" not in payload
    assert payload["receipt_id"] == "rcpt-1"


def test_redacted_receipt_helper() -> None:
    receipt = make_receipt(api_key=DUMMY_KEY, compute_units=3)
    cleaned = redacted_receipt(receipt)
    text = json.dumps(cleaned)
    assert receipt["signature"] not in text and PUB_B64 not in text
    assert DUMMY_KEY not in text and "compute_units" not in text


# ------------------------------------------------------------------ helper
def test_record_receipt_in_sentry_targets() -> None:
    hub = FallbackSentryHub()
    rec = record_receipt_in_sentry(hub, make_receipt(), model="qwen3-vl-30b-a3b-fp8")
    assert rec["verified"] is True and rec["model_name"] == "qwen3-vl-30b-a3b-fp8"
    sdk = FakeSentrySdk()
    record_receipt_in_sentry(sdk, make_receipt())
    assert sdk.spans[0].status == "ok"
    rec_none = record_receipt_in_sentry(None, make_receipt())
    assert rec_none["written"] == []


def test_helper_strict_records_then_raises() -> None:
    hub = FallbackSentryHub()
    with pytest.raises(IdemcoreReceiptError) as info:
        record_receipt_in_sentry(hub, _tampered(), strict_receipts=True)
    assert info.value.span_record["verified"] is False  # type: ignore[attr-defined]
    assert hub.spans[0].status == "data_loss"
    assert hub.breadcrumbs[0]["level"] == "warning"


def test_helper_with_supplied_verification() -> None:
    receipt = make_receipt()
    verification = verify_receipt(receipt)
    rec = record_receipt_in_sentry(FallbackSentryHub(), receipt, verification=verification)
    assert rec["verified"]


async def test_async_helper() -> None:
    hub = FallbackSentryHub()
    rec = await arecord_receipt_in_sentry(hub, make_receipt())
    assert rec["verified"] and len(hub.spans) == 1


def test_client_record_receipt_last_result() -> None:
    hub = FallbackSentryHub()
    client = make_client(Recorder(), sentry=hub)
    with pytest.raises(IdemcoreConfigError):
        client.record_receipt()
    client.chat("hi", record=False)
    assert client.last_result is not None
    other = FallbackSentryHub()
    rec = client.record_receipt(other)
    assert rec["verified"] and len(other.spans) == 1


def test_client_record_receipt_strict_failure() -> None:
    client = make_client(Recorder(receipt=None))
    client.chat("hi")
    with pytest.raises(IdemcoreReceiptError):
        client.record_receipt(strict_receipts=True)


def test_fallback_helpers() -> None:
    hub = FallbackSentryHub()
    with hub.start_span(op="gen_ai.chat", description="d") as span:
        assert hub.get_current_span() is span
        span.set_data("k", 1)
        assert span.get_data("k") == 1
    assert hub.get_current_span() is None
    assert hub.last_span is span and span.name == "d"
    hub.add_breadcrumb({"category": "x"})
    assert hub.last_breadcrumb == {"category": "x"}
    hub.capture_exception(ValueError("x"))
    assert hub.captured[-1]["type"] == "ValueError"
    with pytest.raises(KeyError), hub.start_span(op="gen_ai.chat", name="n"):
        raise KeyError("boom")
    assert hub.last_span.error == "KeyError"  # type: ignore[union-attr]
    assert "FallbackSentryHub" in repr(hub) and "FallbackSentrySpan" in repr(span)
    hub.clear()
    assert hub.spans == [] and hub.last_span is None and hub.last_breadcrumb is None


def test_noop_target() -> None:
    noop = NoOpSentryHub()
    rec = record_receipt_in_sentry(noop, make_receipt())
    assert rec["written"] == [] and rec["verified"]
    with noop.start_span() as s:
        assert s is None
    assert noop.get_current_span() is None
    noop.add_breadcrumb()
    noop.set_context("a", {})
    noop.set_tag("a", 1)
    noop.capture_exception()
    noop.capture_message("m")
    assert repr(noop) == "NoOpSentryHub()"


# ------------------------------------------------------------------ disabled
def test_disabled_client_no_spans_but_verifies() -> None:
    sdk = FakeSentrySdk()
    client = make_client(Recorder(), sentry=sdk, enabled=False)
    assert isinstance(client.sentry, NoOpSentryHub)
    result = client.chat("hi")
    assert result.verified and result.content == "answer: hi"
    assert sdk.spans == [] and sdk.breadcrumbs == [] and sdk.contexts == {}
    assert result.span["written"] == []
    assert len(client.ledger) == 1


def test_disabled_client_strict_still_fails_closed() -> None:
    sdk = FakeSentrySdk()
    client = make_client(Recorder(receipt=None), sentry=sdk, enabled=False, strict_receipts=True)
    with pytest.raises(IdemcoreReceiptError):
        client.chat("hi")
    assert sdk.spans == [] and sdk.breadcrumbs == []


def test_disabled_client_ignores_span_argument() -> None:
    span = FakeSpan()
    client = make_client(Recorder(), enabled=False)
    client.chat("hi", span=span)
    assert span.data == {}


def test_disabled_client_without_sentry_sdk(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "sentry_sdk", None)
    client = make_client(Recorder(), enabled=False)
    assert client.chat("hi").verified


# ------------------------------------------------------------------ async
async def test_async_completion() -> None:
    hub = FallbackSentryHub()
    client = make_async_client(Recorder(), sentry=hub)
    result = await client.achat("hi")
    assert result.verified
    assert hub.spans[0].data["idemcore.receipt.verified"] is True
    assert (await client.chat("hi")).verified


async def test_async_transport_injected() -> None:
    rec = Recorder()

    async def atr(m: str, u: str, h: Any, b: Any, t: float) -> HttpResponse:
        return rec(m, u, h, b, t)

    client = AsyncIdemcoreSentryClient(api_key=DUMMY_KEY, async_transport=atr)
    assert (await client.achat("hi")).verified


async def test_async_retry_and_errors() -> None:
    rec = Recorder(fail_times=1)
    assert (await make_async_client(rec).achat("hi")).verified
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
    hub = FallbackSentryHub()
    client = make_async_client(Recorder(receipt=None), sentry=hub, strict_receipts=True)
    with pytest.raises(IdemcoreReceiptError):
        await client.achat("hi")
    assert hub.spans[0].data["idemcore.receipt.reason"] == "missing_receipt"


async def test_async_privacy_and_disabled() -> None:
    hub = FallbackSentryHub()
    await make_async_client(Recorder(), sentry=hub, privacy_mode=True).achat("secret")
    assert hub.spans[0].data["idemcore.input"] == "[redacted]"
    sdk = FakeSentrySdk()
    result = await make_async_client(Recorder(), sentry=sdk, enabled=False).achat("hi")
    assert result.verified and sdk.spans == []


# ------------------------------------------------------------------ leakage
def _leak_receipt() -> dict[str, Any]:
    return make_receipt(
        authorization=f"Bearer {DUMMY_KEY}",
        api_key=DUMMY_KEY,
        sentry_dsn=DUMMY_DSN,
        compute_units=5,
        internal_node="node-x",
    )


def test_no_api_key_or_secret_leakage(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SENTRY_DSN", DUMMY_DSN)
    receipt = _leak_receipt()
    log = tmp_path / "receipts.jsonl"
    hub = FallbackSentryHub()
    sdk = FakeSentrySdk()
    span = FakeSpan()
    client = make_client(
        Recorder(receipt=receipt), sentry=hub, attach_receipts=True, receipt_log_path=log
    )
    result = client.chat("prompt")
    client.record_receipt(sdk)
    client.record_receipt(span)
    surfaces = [
        _dump(result.span),
        _hub_dump(hub),
        _dump(
            {
                "spans": [vars(s) for s in sdk.spans],
                "breadcrumbs": sdk.breadcrumbs,
                "contexts": sdk.contexts,
                "tags": sdk.tags,
                "captured": sdk.captured,
            }
        ),
        _dump(vars(span)),
        _dump(redacted_receipt(receipt)),
        repr(client),
        repr(result),
        repr(hub),
        repr(hub.spans[0]),
    ]
    for surface in surfaces:
        for secret in [
            DUMMY_KEY,
            DUMMY_DSN,
            receipt["signature"],
            PUB_B64,
            "compute_units",
            "internal_node",
        ]:
            assert secret not in surface, secret
    last = client.last_receipt
    assert last is not None and last["signature"] == receipt["signature"]
    assert DUMMY_KEY not in _dump(last) and DUMMY_DSN not in _dump(last)
    assert last["authorization"] == "[redacted]"
    logged = log.read_text()
    assert DUMMY_KEY not in logged and DUMMY_DSN not in logged


def test_no_leakage_on_strict_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SENTRY_DSN", DUMMY_DSN)
    receipt = _leak_receipt()
    receipt["seq"] = 99
    hub = FallbackSentryHub()
    client = make_client(
        Recorder(receipt=receipt), sentry=hub, strict_receipts=True, attach_receipts=True
    )
    with pytest.raises(IdemcoreReceiptError) as info:
        client.chat("hi")
    surface = _hub_dump(hub) + str(info.value)
    for secret in _forbidden(receipt):
        assert secret not in surface


async def test_async_no_leakage(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SENTRY_DSN", DUMMY_DSN)
    receipt = _leak_receipt()
    hub = FallbackSentryHub()
    client = make_async_client(Recorder(receipt=receipt), sentry=hub, attach_receipts=True)
    result = await client.achat("hi")
    surface = _dump(result.span) + _hub_dump(hub) + repr(client)
    for secret in _forbidden(receipt):
        assert secret not in surface


def test_helper_no_leakage(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SENTRY_DSN", DUMMY_DSN)
    receipt = _leak_receipt()
    hub = FallbackSentryHub()
    rec = record_receipt_in_sentry(
        hub,
        receipt,
        attach_receipt=True,
        metadata={"note": DUMMY_DSN, "sentry_dsn": DUMMY_DSN},
        secrets=[DUMMY_DSN, DUMMY_KEY],
        input_data=f"key {DUMMY_KEY}",
    )
    surface = _dump(rec) + _hub_dump(hub)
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
                "choices": [{"message": {"role": "assistant", "content": "srv-ok"}}],
                "idemcore_receipt": receipt,
            }
            data = json.dumps(out).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args: Any) -> None:
            return None

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        hub = FallbackSentryHub()
        client = IdemcoreSentryClient(
            api_key=DUMMY_KEY, base_url=f"http://127.0.0.1:{port}/v1", sentry=hub
        )
        result = client.chat("hi")
        assert result.content == "srv-ok" and result.verified
    finally:
        server.shutdown()
        server.server_close()


def test_urllib_transport_connection_error() -> None:
    import socket

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    client = IdemcoreSentryClient(
        api_key=DUMMY_KEY, base_url=f"http://127.0.0.1:{port}/v1", max_retries=0
    )
    with pytest.raises(IdemcoreAPIError):
        client.chat("hi")


def test_pure_stdlib_import_in_subprocess() -> None:
    code = (
        "import sys, json\n"
        "class Block:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name.split('.')[0] in ('cryptography', 'httpx', 'requests', 'sentry_sdk'):\n"
        "            raise ImportError(name)\n"
        "        return None\n"
        "sys.meta_path.insert(0, Block())\n"
        "import idemcore_sentry as p\n"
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
        "hub = p.FallbackSentryHub()\n"
        "c = p.IdemcoreSentryClient(api_key='k', transport=tr, sentry=hub)\n"
        "assert c.chat('p').content == 'ok'\n"
        "assert hub.spans[0].status == 'internal_error'\n"
        "p.record_receipt_in_sentry(hub, None)\n"
        "p.IdemcoreSentryClient(api_key='k', enabled=False)\n"
        "p.AsyncIdemcoreSentryClient(api_key='k')\n"
        "assert 'sentry_sdk' not in sys.modules and 'cryptography' not in sys.modules\n"
        "print('stdlib-ok')\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert "stdlib-ok" in proc.stdout
