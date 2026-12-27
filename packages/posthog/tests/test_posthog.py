"""Mocked unit tests for idemcore-posthog (offline, no network)."""

from __future__ import annotations

import base64
import json
import subprocess
import sys
import threading
from typing import Any

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

import idemcore_posthog as ip
from idemcore_posthog import (
    AsyncIdemcorePostHogClient,
    FallbackPostHogRecorder,
    HttpResponse,
    IdemcoreAPIError,
    IdemcoreConfigError,
    IdemcorePostHogClient,
    IdemcoreReceiptError,
    PostHogCaptureClient,
    ReceiptLedger,
    arecord_receipt_in_posthog,
    canonical_payload_path,
    compute_receipt_sha256,
    record_receipt_in_posthog,
    redacted_receipt,
    verify_receipt,
)
from idemcore_posthog import receipts as receipts_mod
from idemcore_posthog.receipts import canonical_receipt_bytes

KEY = Ed25519PrivateKey.generate()
PUB_B64 = base64.b64encode(KEY.public_key().public_bytes_raw()).decode()
DUMMY_KEY = "test-idemcore-secret-value"
DUMMY_PH = "phc_test_posthog_secret_value"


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


class CaptureTransport:
    """Sync transport standing in for the PostHog /capture/ endpoint."""

    def __init__(self, status: int = 200, raises: bool = False) -> None:
        self.requests: list[dict[str, Any]] = []
        self.status = status
        self.raises = raises

    def __call__(
        self, method: str, url: str, headers: Any, body: bytes | None, timeout: float
    ) -> HttpResponse:
        self.requests.append(
            {
                "method": method,
                "url": url,
                "headers": {str(k).lower(): str(v) for k, v in dict(headers).items()},
                "body": json.loads(body.decode()) if body else None,
            }
        )
        if self.raises:
            raise OSError("posthog down")
        return HttpResponse(self.status, {}, b'{"status": 1}')


def make_client(transport: Any, **kwargs: Any) -> IdemcorePostHogClient:
    kwargs.setdefault("api_key", DUMMY_KEY)
    return IdemcorePostHogClient(transport=transport, **kwargs)


def make_async_client(transport: Any, **kwargs: Any) -> AsyncIdemcorePostHogClient:
    kwargs.setdefault("api_key", DUMMY_KEY)
    return AsyncIdemcorePostHogClient(transport=transport, **kwargs)


def _dump(value: Any) -> str:
    return json.dumps(value, default=repr)


def _forbidden(receipt: dict[str, Any]) -> list[str]:
    return [DUMMY_KEY, DUMMY_PH, receipt["signature"], PUB_B64]


# ------------------------------------------------------------------ config
def test_version_and_exports() -> None:
    assert ip.__version__ == "0.1.0"
    for name in (
        "IdemcorePostHogClient",
        "AsyncIdemcorePostHogClient",
        "record_receipt_in_posthog",
        "PostHogCaptureClient",
        "FallbackPostHogRecorder",
        "ReceiptLedger",
        "verify_receipt",
    ):
        assert name in ip.__all__
        assert hasattr(ip, name)


def test_requires_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("IDEMCORE_API_KEY", raising=False)
    with pytest.raises(IdemcoreConfigError):
        IdemcorePostHogClient()


def test_env_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("IDEMCORE_API_KEY", DUMMY_KEY)
    client = IdemcorePostHogClient()
    assert isinstance(client.posthog_client, FallbackPostHogRecorder)


def test_posthog_key_from_env_selects_capture_client(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("POSTHOG_API_KEY", DUMMY_PH)
    client = make_client(Recorder())
    assert isinstance(client.posthog_client, PostHogCaptureClient)
    assert client.posthog_client.capture_url == "https://us.i.posthog.com/capture/"


def test_unsupported_model() -> None:
    with pytest.raises(IdemcoreConfigError):
        make_client(Recorder(), model="other-model")


@pytest.mark.parametrize("model", list(ip.SUPPORTED_MODELS))
def test_supported_models(model: str) -> None:
    rec = Recorder()
    client = make_client(rec, model=model)
    client.chat("hi")
    assert rec.requests[0]["body"]["model"] == model


def test_three_models() -> None:
    assert ip.SUPPORTED_MODELS == ("qwen3-30b-a3b-fp8", "qwen3-coder-30b-a3b-fp8", "qwen3-vl-30b-a3b-fp8")
    assert ip.DEFAULT_MODEL == "qwen3-30b-a3b-fp8"


def test_per_call_model_override() -> None:
    rec = Recorder()
    make_client(rec).chat("hi", model="qwen3-vl-30b-a3b-fp8")
    assert rec.requests[0]["body"]["model"] == "qwen3-vl-30b-a3b-fp8"
    with pytest.raises(IdemcoreConfigError):
        make_client(rec).chat("hi", model="nope")


# ------------------------------------------------------------- completions
def test_sync_completion_emits_ai_generation() -> None:
    rec = Recorder()
    events = FallbackPostHogRecorder()
    client = make_client(rec, posthog_client=events)
    result = client.chat("hello")
    assert result.content == "answer: hello"
    assert result.verified
    assert rec.requests[0]["body"]["temperature"] == 0.0
    assert rec.requests[0]["headers"]["authorization"] == f"Bearer {DUMMY_KEY}"
    assert len(events) == 1
    event = events.events[0]
    assert event["event"] == "$ai_generation"
    props = event["properties"]
    assert props["$ai_trace_id"] and props["$ai_span_id"]
    assert props["$ai_model"] == "qwen3-30b-a3b-fp8"
    assert props["$ai_provider"] == "idemcore"
    assert props["$ai_input"] == [{"role": "user", "content": "hello"}]
    assert props["$ai_output_choices"] == [{"role": "assistant", "content": "answer: hello"}]
    assert props["$ai_http_status"] == 200
    assert props["idemcore.receipt.present"] is True
    assert props["idemcore.receipt.verified"] is True
    assert props["idemcore.receipt.key_id"] == "idemcore-key-1"
    assert props["idemcore.receipt.sha256"] == compute_receipt_sha256(make_receipt())
    assert "idemcore.receipt.reason" not in props
    assert props["idemcore_receipt_verified"] == 1.0
    assert result.event["event"] == "$ai_generation"
    assert result.properties["idemcore_receipt_verified"] == 1.0


def test_header_receipt_and_message_forms() -> None:
    rec = Recorder(header_receipt=True)
    client = make_client(rec)
    result = client.chat(
        [{"role": "user", "content": [{"type": "text", "text": "part"}]}],
        system_prompt="sys",
        max_tokens=16,
        stop=["x"],
    )
    assert result.verified
    body = rec.requests[0]["body"]
    assert body["messages"][0] == {"role": "system", "content": "sys"}
    assert body["messages"][1]["content"] == "part"
    assert body["max_tokens"] == 16


def test_prompt_kwarg_and_mapping_message() -> None:
    rec = Recorder()
    client = make_client(rec)
    assert client.chat(prompt="via prompt").verified
    assert client.chat({"role": "user", "content": "mapping"}).verified
    assert client.chat(["plain string message"]).verified
    with pytest.raises(IdemcoreConfigError):
        client.chat()
    with pytest.raises(IdemcoreConfigError):
        client.chat([123])


def test_temperature_enforced() -> None:
    rec = Recorder()
    client = make_client(rec)
    client.chat("hi", temperature=0.0)
    with pytest.raises(IdemcoreConfigError):
        client.chat("hi", temperature=0.7)
    with pytest.raises(IdemcoreConfigError):
        client.chat("hi", extra_body={"temperature": 1})
    client.chat("hi", extra_body={"temperature": 0.0, "top_p": 1, "stream": True})
    assert all(r["body"]["temperature"] == 0.0 for r in rec.requests)
    assert rec.requests[-1]["body"]["stream"] is False


def test_trace_span_parent_and_distinct_ids() -> None:
    events = FallbackPostHogRecorder()
    client = make_client(Recorder(), posthog_client=events, distinct_id="user-1")
    client.chat("hi", trace_id="trace-1", span_id="span-1", parent_id="parent-1")
    event = events.events[0]
    props = event["properties"]
    assert props["$ai_trace_id"] == "trace-1"
    assert props["$ai_span_id"] == "span-1"
    assert props["$ai_parent_id"] == "parent-1"
    assert event["distinct_id"] == "user-1"


def test_custom_properties_sanitized() -> None:
    events = FallbackPostHogRecorder()
    client = make_client(
        Recorder(),
        posthog_client=events,
        posthog_api_key=None,
        properties={"team": "qa", "api_key": "zzz", "note": f"uses {DUMMY_KEY}"},
    )
    client.chat("hi", properties={"authorization": "Bearer abc", "plan": DUMMY_PH})
    props = events.events[0]["properties"]
    assert props["team"] == "qa"
    assert "api_key" not in props and "authorization" not in props
    assert DUMMY_KEY not in _dump(props)
    assert props["note"] == "uses [redacted]"


def test_retry_then_success() -> None:
    rec = Recorder(fail_times=1)
    assert make_client(rec).chat("hi").verified
    assert len(rec.requests) == 2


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
        make_client(Recorder(status=401)).chat("hi")
    assert info.value.status_code == 401
    assert DUMMY_KEY not in str(info.value)


def test_invalid_json_and_non_object() -> None:
    def bad(method: str, url: str, headers: Any, body: Any, timeout: float) -> Any:
        return (200, {}, b"not json")

    with pytest.raises(IdemcoreAPIError):
        make_client(bad).chat("hi")

    def arr(method: str, url: str, headers: Any, body: Any, timeout: float) -> Any:
        return (200, {}, b"[1]")

    with pytest.raises(IdemcoreAPIError):
        make_client(arr).chat("hi")

    def weird(method: str, url: str, headers: Any, body: Any, timeout: float) -> Any:
        return object()

    with pytest.raises(IdemcoreAPIError):
        make_client(weird, max_retries=0).chat("hi")


def test_tuple_transport_response() -> None:
    rec = Recorder()

    def tup(method: str, url: str, headers: Any, body: Any, timeout: float) -> Any:
        resp = rec(method, url, headers, body, timeout)
        return (resp.status_code, resp.headers, resp.content.decode())

    assert make_client(tup).chat("hi").verified


def test_context_manager() -> None:
    with make_client(Recorder()) as client:
        assert client.chat("hi").verified


def test_record_disabled() -> None:
    events = FallbackPostHogRecorder()
    client = make_client(Recorder(), posthog_client=events)
    result = client.chat("hi", record=False)
    assert result.verified and len(events) == 0
    event = client.record_receipt()
    assert len(events) == 1 and event["written"] == ["FallbackPostHogRecorder"]
    with pytest.raises(IdemcoreConfigError):
        make_client(Recorder()).record_receipt()


def test_jsonl_receipt_log(tmp_path: Any) -> None:
    path = tmp_path / "logs" / "receipts.jsonl"
    receipt = make_receipt(api_key=DUMMY_KEY, authorization=f"Bearer {DUMMY_KEY}")
    client = make_client(Recorder(receipt=receipt), receipt_log_path=path)
    client.chat("hi")
    lines = path.read_text().strip().splitlines()
    assert len(lines) == 1
    row = json.loads(lines[0])
    assert row["receipt"]["signature"] == receipt["signature"]
    assert DUMMY_KEY not in lines[0]


def test_ledger_thread_safe_and_copies() -> None:
    ledger = ReceiptLedger()
    client = make_client(Recorder(), ledger=ledger)
    threads = [threading.Thread(target=client.chat, args=(f"m{i}",)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(ledger) == 8
    receipts = ledger.receipts
    receipts[0]["seq"] = 999
    assert ledger.receipts[0]["seq"] != 999
    assert ledger.last_receipt is not None
    assert ledger.last_receipt_entry is not None
    assert len(ledger.receipt_entries) == 8
    client.clear_receipts()
    assert len(ledger) == 0 and ledger.last_receipt is None
    assert ledger.last_receipt_entry is None


# ---------------------------------------------------------- receipt states
def test_missing_receipt_non_strict() -> None:
    events = FallbackPostHogRecorder()
    result = make_client(Recorder(receipt=None), posthog_client=events).chat("hi")
    assert not result.verified
    props = events.events[0]["properties"]
    assert props["idemcore.receipt.present"] is False
    assert props["idemcore.receipt.verified"] is False
    assert props["idemcore.receipt.reason"] == "missing_receipt"
    assert props["idemcore_receipt_verified"] == 0.0


def test_missing_receipt_strict_fail_closed() -> None:
    events = FallbackPostHogRecorder()
    client = make_client(Recorder(receipt=None), posthog_client=events, strict_receipts=True)
    with pytest.raises(IdemcoreReceiptError) as info:
        client.chat("hi")
    assert len(events) == 1
    props = events.events[0]["properties"]
    assert props["idemcore.receipt.verified"] is False
    assert props["idemcore_receipt_verified"] == 0.0
    assert info.value.verification is not None


def test_strict_with_recording_disabled_still_emits_failure() -> None:
    events = FallbackPostHogRecorder()
    client = make_client(
        Recorder(receipt=None), posthog_client=events, strict_receipts=True, record_events=False
    )
    with pytest.raises(IdemcoreReceiptError):
        client.chat("hi")
    assert len(events) == 1


def test_tampered_receipt_strict() -> None:
    receipt = make_receipt()
    receipt["seq"] = 77
    events = FallbackPostHogRecorder()
    client = make_client(Recorder(receipt=receipt), posthog_client=events, strict_receipts=True)
    with pytest.raises(IdemcoreReceiptError):
        client.chat("hi")
    props = events.events[0]["properties"]
    assert props["idemcore.receipt.reason"] == "invalid_signature"
    assert props["idemcore_receipt_verified"] == 0.0


def test_strict_passes_on_valid_receipt() -> None:
    assert make_client(Recorder(), strict_receipts=True).chat("hi").verified


def test_malformed_signature_records_zero() -> None:
    receipt = make_receipt()
    receipt["signature"] = "!!"
    events = FallbackPostHogRecorder()
    make_client(Recorder(receipt=receipt), posthog_client=events).chat("hi")
    assert events.properties[0]["idemcore.receipt.reason"] == "invalid_signature_encoding"


def test_wrong_public_key_fails() -> None:
    other = Ed25519PrivateKey.generate().public_key().public_bytes_raw()
    events = FallbackPostHogRecorder()
    make_client(Recorder(), posthog_client=events, public_key=other).chat("hi")
    assert events.properties[0]["idemcore.receipt.verified"] is False


def test_verify_disabled_records_unverified() -> None:
    events = FallbackPostHogRecorder()
    result = make_client(Recorder(), posthog_client=events, verify_receipts=False).chat("hi")
    assert not result.verified
    assert events.properties[0]["idemcore.receipt.reason"] == "verification_skipped"


def test_privacy_mode_omits_prompt_and_output() -> None:
    events = FallbackPostHogRecorder()
    client = make_client(Recorder(), posthog_client=events, privacy_mode=True, attach_receipts=True)
    client.chat("private prompt", properties={"$ai_input": "leak", "$ai_output_choices": "leak"})
    props = events.events[0]["properties"]
    assert "$ai_input" not in props and "$ai_output_choices" not in props
    blob = _dump(props)
    assert "private prompt" not in blob and "answer:" not in blob
    for key in (
        "$ai_trace_id",
        "$ai_span_id",
        "$ai_model",
        "$ai_provider",
        "$ai_http_status",
        "idemcore.receipt.present",
        "idemcore.receipt.sha256",
        "idemcore.receipt.verified",
        "idemcore.receipt.key_id",
        "idemcore_receipt_verified",
    ):
        assert key in props
    assert props["idemcore_receipt_verified"] == 1.0
    assert events.payloads()


def test_per_call_privacy_mode() -> None:
    events = FallbackPostHogRecorder()
    make_client(Recorder(), posthog_client=events).chat("secret prompt", privacy_mode=True)
    assert "$ai_input" not in events.properties[0]


def test_attach_redacted_payload() -> None:
    receipt = make_receipt(compute_units=3)
    events = FallbackPostHogRecorder()
    make_client(Recorder(receipt=receipt), posthog_client=events, attach_receipts=True).chat("hi")
    payloads = events.payloads()
    assert len(payloads) == 1
    name, value = next(iter(payloads.items()))
    assert name.endswith(f"receipts/{compute_receipt_sha256(receipt)}.json")
    assert "signature" not in value and "public_key" not in value
    assert "compute_units" not in value
    plain_events = FallbackPostHogRecorder()
    make_client(Recorder(), posthog_client=plain_events).chat("hi")
    assert not plain_events.payloads()


# --------------------------------------------------------------- helpers
def test_record_receipt_in_posthog_targets() -> None:
    receipt = make_receipt()
    recorder = FallbackPostHogRecorder()
    event = record_receipt_in_posthog(recorder, receipt, model="qwen3-vl-30b-a3b-fp8")
    assert event["written"] == ["FallbackPostHogRecorder"]
    assert recorder.properties[0]["$ai_model"] == "qwen3-vl-30b-a3b-fp8"

    lst: list[Any] = []
    assert record_receipt_in_posthog(lst, receipt)["written"] == ["list"]
    assert lst[0]["event"] == "$ai_generation"
    dct: dict[str, Any] = {}
    assert record_receipt_in_posthog(dct, receipt)["written"] == ["dict"]
    assert dct["events"][0]["properties"]["idemcore_receipt_verified"] == 1.0

    calls: list[Any] = []

    class KwModule:
        def capture(self, *, distinct_id: Any, event: str, properties: Any) -> None:
            calls.append((distinct_id, event, properties))

    class PositionalModule:
        def capture(self, distinct_id: Any, event: str, properties: Any) -> None:
            calls.append((distinct_id, event, properties))

    class WholeEvent:
        def capture(self, event: Any) -> None:
            calls.append(event)

    class RecordOnly:
        def __init__(self) -> None:
            self.items: list[Any] = []

        def record_event(self, event: Any) -> None:
            self.items.append(event)

    class Broken:
        def capture(self, **kwargs: Any) -> None:
            raise RuntimeError("nope")

    for target in (KwModule(), PositionalModule(), WholeEvent()):
        assert record_receipt_in_posthog(target, receipt)["written"] == ["capture"]
    ro = RecordOnly()
    assert record_receipt_in_posthog(ro, receipt)["written"] == ["record_event"]
    assert len(ro.items) == 1
    assert record_receipt_in_posthog(Broken(), receipt)["written"] == []
    assert record_receipt_in_posthog(None, receipt)["written"] == []
    assert record_receipt_in_posthog(object(), receipt)["written"] == []
    assert len(calls) == 3


def test_helper_strict_records_then_raises() -> None:
    recorder = FallbackPostHogRecorder()
    with pytest.raises(IdemcoreReceiptError) as info:
        record_receipt_in_posthog(recorder, None, strict_receipts=True)
    assert recorder.properties[0]["idemcore_receipt_verified"] == 0.0
    assert info.value.event["event"] == "$ai_generation"  # type: ignore[attr-defined]


def test_helper_with_supplied_verification() -> None:
    receipt = make_receipt()
    recorder = FallbackPostHogRecorder()
    record_receipt_in_posthog(
        recorder,
        receipt,
        verification=verify_receipt(receipt),
        trace_id="t",
        ai_input=[{"role": "user", "content": "q"}],
        output_choices=[{"role": "assistant", "content": "a"}],
        http_status=200,
        attach_receipt=True,
    )
    props = recorder.properties[0]
    assert props["$ai_trace_id"] == "t" and props["$ai_input"]
    assert recorder.payloads()


def test_fallback_recorder_forms_and_helpers() -> None:
    rec = FallbackPostHogRecorder()
    rec.capture("user-a", "$ai_generation", {"a": 1})
    rec.capture(event="$ai_generation", distinct_id="user-b", properties={"b": 2})
    rec.capture("$ai_generation")
    rec.record({"event": "$ai_generation", "properties": {"c": 3}})
    assert len(rec) == 4
    assert rec.events[0]["distinct_id"] == "user-a"
    assert rec.events[1]["distinct_id"] == "user-b"
    assert rec.events[2]["event"] == "$ai_generation"
    assert [p.get("c") for p in rec.properties][-1] == 3
    assert "events=4" in repr(rec)
    rec.clear()
    assert len(rec) == 0


# ---------------------------------------------------------- capture client
def test_capture_client_posts_capture_body() -> None:
    transport = CaptureTransport()
    cap = PostHogCaptureClient(DUMMY_PH, transport=transport)
    assert cap.capture_url == "https://us.i.posthog.com/capture/"
    events = FallbackPostHogRecorder()
    client = make_client(Recorder(), posthog_client=cap, distinct_id="user-9")
    result = client.chat("hi")
    assert result.event["written"] == ["PostHogCaptureClient"]
    assert len(transport.requests) == 1
    req = transport.requests[0]
    assert req["url"].endswith("/capture/") and req["method"] == "POST"
    assert req["body"]["api_key"] == DUMMY_PH
    assert req["body"]["event"] == "$ai_generation"
    assert req["body"]["distinct_id"] == "user-9"
    assert DUMMY_PH not in _dump(req["body"]["properties"])
    assert "authorization" not in req["headers"]
    assert cap.last_status == 200 and cap.failures == 0
    assert "us.i.posthog.com" in repr(cap)
    assert events.events == []

    custom = PostHogCaptureClient(DUMMY_PH, host="https://eu.i.posthog.com/", transport=transport)
    assert custom.capture_url == "https://eu.i.posthog.com/capture/"
    assert custom.capture("u", "$ai_generation", {"x": 1}) is True
    assert custom.capture({"event": "$ai_generation", "properties": {}}) is True
    assert custom.capture("$ai_generation") is True


def test_capture_client_failure_does_not_break_chat() -> None:
    transport = CaptureTransport(status=500)
    cap = PostHogCaptureClient(DUMMY_PH, transport=transport)
    client = make_client(Recorder(), posthog_client=cap)
    result = client.chat("hi")
    assert result.verified
    assert cap.failures == 1 and cap.last_status == 500
    down = PostHogCaptureClient(DUMMY_PH, transport=CaptureTransport(raises=True))
    assert down.capture_event({"event": "$ai_generation"}) is False
    assert down.failures == 1
    assert make_client(Recorder(), posthog_client=down).chat("hi").verified


def test_client_default_capture_client_with_key() -> None:
    transport = CaptureTransport()
    client = make_client(
        Recorder(),
        posthog_api_key=DUMMY_PH,
        posthog_host="https://eu.i.posthog.com",
        posthog_transport=transport,
    )
    client.chat("hi")
    assert transport.requests[0]["url"] == "https://eu.i.posthog.com/capture/"
    assert transport.requests[0]["body"]["api_key"] == DUMMY_PH


# ------------------------------------------------------------------ async
async def test_async_completion() -> None:
    events = FallbackPostHogRecorder()
    client = make_async_client(Recorder(), posthog_client=events)
    result = await client.achat("hello")
    assert result.verified and len(events) == 1
    assert (await client.chat("again")).verified
    assert (await client.chat_result("third")).verified
    assert len(events) == 3


async def test_async_transport_injected() -> None:
    rec = Recorder()

    async def atr(method: str, url: str, headers: Any, body: Any, timeout: float) -> Any:
        return rec(method, url, headers, body, timeout)

    client = AsyncIdemcorePostHogClient(api_key=DUMMY_KEY, async_transport=atr)
    assert (await client.achat("hi")).verified


async def test_async_retry_and_errors() -> None:
    rec = Recorder(fail_times=1)
    assert (await make_async_client(rec).achat("hi")).verified
    rec2 = Recorder()
    rec2.raise_times = 1
    assert (await make_async_client(rec2).achat("hi")).verified
    rec3 = Recorder()
    rec3.raise_times = 5
    with pytest.raises(IdemcoreAPIError):
        await make_async_client(rec3, max_retries=1).achat("hi")
    with pytest.raises(IdemcoreAPIError):
        await make_async_client(Recorder(status=500), max_retries=0).achat("hi")


async def test_async_context_manager() -> None:
    async with make_async_client(Recorder()) as client:
        assert (await client.achat("hi")).verified


async def test_async_strict_missing_receipt() -> None:
    events = FallbackPostHogRecorder()
    client = make_async_client(
        Recorder(receipt=None), posthog_client=events, strict_receipts=True, record_events=False
    )
    with pytest.raises(IdemcoreReceiptError):
        await client.achat("hi")
    assert len(events) == 1
    assert events.properties[0]["idemcore_receipt_verified"] == 0.0


async def test_async_http_capture_client() -> None:
    transport = CaptureTransport()
    cap = PostHogCaptureClient(DUMMY_PH, transport=transport)
    client = make_async_client(Recorder(), posthog_client=cap)
    result = await client.achat("hi")
    assert result.event["written"] == ["PostHogCaptureClient"]
    assert transport.requests[0]["body"]["api_key"] == DUMMY_PH

    async def acapture(method: str, url: str, headers: Any, body: Any, timeout: float) -> Any:
        transport(method, url, headers, body, timeout)
        return (200, {}, b"{}")

    cap2 = PostHogCaptureClient(DUMMY_PH, async_transport=acapture)
    assert await cap2.acapture("u", "$ai_generation", {"a": 1}) is True
    event = await arecord_receipt_in_posthog(cap2, make_receipt())
    assert event["written"] == ["PostHogCaptureClient"]
    bad = PostHogCaptureClient(DUMMY_PH, transport=CaptureTransport(raises=True))
    assert await bad.acapture_event({"event": "$ai_generation"}) is False


async def test_async_helper_targets() -> None:
    recorder = FallbackPostHogRecorder()
    event = await arecord_receipt_in_posthog(recorder, make_receipt())
    assert event["written"] == ["FallbackPostHogRecorder"]
    with pytest.raises(IdemcoreReceiptError):
        await arecord_receipt_in_posthog(recorder, None, strict_receipts=True)
    cap = PostHogCaptureClient(DUMMY_PH, transport=CaptureTransport())
    with pytest.raises(IdemcoreReceiptError):
        await arecord_receipt_in_posthog(
            cap, None, strict_receipts=True, verification=verify_receipt(None)
        )
    assert len(recorder) == 2


async def test_async_privacy_mode() -> None:
    events = FallbackPostHogRecorder()
    client = make_async_client(Recorder(), posthog_client=events, privacy_mode=True)
    await client.achat("hidden")
    assert "$ai_input" not in events.properties[0]
    assert "hidden" not in _dump(events.events)


# ---------------------------------------------------------------- leakage
def _leak_receipt() -> dict[str, Any]:
    return make_receipt(
        authorization=f"Bearer {DUMMY_KEY}",
        api_key=DUMMY_KEY,
        posthog_api_key=DUMMY_PH,
        compute_units=5,
        internal_node="node-x",
    )


def test_no_api_key_or_secret_leakage(tmp_path: Any) -> None:
    receipt = _leak_receipt()
    log = tmp_path / "receipts.jsonl"
    events = FallbackPostHogRecorder()
    cap_transport = CaptureTransport()
    cap = PostHogCaptureClient(DUMMY_PH, transport=cap_transport, secrets=[DUMMY_KEY])
    client = make_client(
        Recorder(receipt=receipt),
        posthog_client=events,
        posthog_api_key=DUMMY_PH,
        attach_receipts=True,
        strict_receipts=True,
        receipt_log_path=log,
        properties={"note": f"key {DUMMY_KEY}", "posthog_api_key": DUMMY_PH},
    )
    result = client.chat("leak", properties={"api_key": DUMMY_KEY, "n2": DUMMY_PH})
    client.record_receipt(cap)
    bad = make_receipt()
    bad["signature"] = base64.b64encode(b"\x00" * 64).decode()
    dict_target: dict[str, Any] = {}
    list_target: list[Any] = []
    record_receipt_in_posthog(dict_target, receipt, attach_receipt=True, secrets=[DUMMY_KEY])
    record_receipt_in_posthog(list_target, bad, attach_receipt=True, properties={"token": DUMMY_PH})
    record_receipt_in_posthog(events, None, attach_receipt=True)

    blobs = [
        _dump(events.events),
        _dump(result.event),
        _dump(result.properties),
        _dump(dict_target),
        _dump(list_target),
        _dump([r["body"]["properties"] for r in cap_transport.requests]),
        repr(client),
        repr(cap),
        repr(events),
        _dump(redacted_receipt(receipt)),
    ]
    assert len(cap_transport.requests) == 1
    assert cap_transport.requests[0]["body"]["api_key"] == DUMMY_PH
    assert events.payloads()
    for blob in blobs:
        for secret in [*_forbidden(receipt), "node-x", bad["signature"]]:
            assert secret not in blob, (secret, blob)
    stored = _dump(client.ledger.receipts) + log.read_text()
    for secret in (DUMMY_KEY, DUMMY_PH):
        assert secret not in stored
    assert receipt["signature"] in _dump(client.ledger.receipts)


def test_no_leakage_on_strict_failure() -> None:
    receipt = _leak_receipt()
    receipt["seq"] = 42
    events = FallbackPostHogRecorder()
    client = make_client(
        Recorder(receipt=receipt),
        posthog_client=events,
        attach_receipts=True,
        strict_receipts=True,
    )
    with pytest.raises(IdemcoreReceiptError) as info:
        client.chat("f")
    for blob in (_dump(events.events), str(info.value)):
        for secret in _forbidden(receipt):
            assert secret not in blob


async def test_async_no_leakage() -> None:
    receipt = _leak_receipt()
    events = FallbackPostHogRecorder()
    client = make_async_client(
        Recorder(receipt=receipt),
        posthog_client=events,
        attach_receipts=True,
        posthog_api_key=DUMMY_PH,
    )
    await client.achat("leak")
    blob = _dump(events.events)
    for secret in _forbidden(receipt):
        assert secret not in blob


def test_redacted_receipt_helper() -> None:
    receipt = make_receipt()
    red = redacted_receipt(receipt)
    assert "signature" not in red and "public_key" not in red
    assert canonical_payload_path("xyz") is None
    assert canonical_payload_path(compute_receipt_sha256(receipt)).startswith("receipts/")


# ---------------------------------------------------------- verification
def test_verify_receipt_reasons() -> None:
    receipt = make_receipt()
    assert verify_receipt(receipt).valid
    assert verify_receipt(None).reason == "missing_receipt"
    no_sig = {k: v for k, v in receipt.items() if k != "signature"}
    assert verify_receipt(no_sig).reason == "missing_signature"
    bad_enc = {**receipt, "signature": "!!"}
    assert verify_receipt(bad_enc).reason == "invalid_signature_encoding"
    digest = compute_receipt_sha256(receipt)
    assert verify_receipt(receipt, expected_sha256="0" * 64).reason == "sha256_mismatch"
    assert verify_receipt(receipt, expected_sha256=digest).valid
    no_key = {k: v for k, v in receipt.items() if k != "public_key"}
    assert verify_receipt(no_key).reason == "missing_public_key"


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
    seen: list[str] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            self.rfile.read(length)
            seen.append(self.path)
            if self.path.endswith("/capture/"):
                body = b'{"status": 1}'
            else:
                body = json.dumps(
                    {
                        "id": "c",
                        "model": "qwen3-30b-a3b-fp8",
                        "choices": [{"message": {"role": "assistant", "content": "ok"}}],
                        "idemcore_receipt": receipt,
                    }
                ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args: Any) -> None:
            return

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{server.server_port}"
        cap = PostHogCaptureClient(DUMMY_PH, host=base)
        client = IdemcorePostHogClient(api_key=DUMMY_KEY, base_url=base, posthog_client=cap)
        assert client.chat("hi").verified
        assert any(p.endswith("/capture/") for p in seen)
    finally:
        server.shutdown()
        server.server_close()


def test_urllib_transport_connection_error() -> None:
    from idemcore_posthog._http import TransportError, urllib_transport

    with pytest.raises(TransportError):
        urllib_transport("POST", "http://127.0.0.1:9/x", {}, b"{}", 2.0)


def test_pure_stdlib_import_in_subprocess() -> None:
    code = (
        "import sys, json\n"
        "class Block:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name.split('.')[0] in ('cryptography', 'httpx', 'requests', 'posthog'):\n"
        "            raise ImportError(name)\n"
        "        return None\n"
        "sys.meta_path.insert(0, Block())\n"
        "import idemcore_posthog as p\n"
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
        "rec = p.FallbackPostHogRecorder()\n"
        "c = p.IdemcorePostHogClient(api_key='k', transport=tr, posthog_client=rec)\n"
        "assert c.chat('p').content == 'ok'\n"
        "assert rec.properties[0]['idemcore_receipt_verified'] == 0.0\n"
        "p.record_receipt_in_posthog(rec, None)\n"
        "p.PostHogCaptureClient('ph')\n"
        "p.AsyncIdemcorePostHogClient(api_key='k')\n"
        "print('stdlib-ok')\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert "stdlib-ok" in proc.stdout
