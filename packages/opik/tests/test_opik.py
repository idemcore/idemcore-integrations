"""Mocked unit tests for idemcore-opik (offline; SDK tests skipped without opik)."""

from __future__ import annotations

import base64
import importlib.util
import json
import threading
from typing import Any, ClassVar

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

import idemcore_opik as io_mod
from idemcore_opik import (
    FallbackOpikClient,
    FallbackOpikSpan,
    FallbackOpikTrace,
    IdemcoreAPIError,
    IdemcoreConfigError,
    IdemcoreOpikClient,
    IdemcoreReceiptError,
    ReceiptLedger,
    artifact_receipt,
    canonical_artifact_path,
    classify_target,
    compute_receipt_sha256,
    record_receipt_in_opik,
    sanitize_metadata,
    verify_receipt,
)
from idemcore_opik._opik import OPIK_AVAILABLE
from idemcore_opik.receipts import canonical_receipt_bytes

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


def make_client(recorder: Any, **kwargs: Any) -> IdemcoreOpikClient:
    kwargs.setdefault("api_key", DUMMY_KEY)
    kwargs.setdefault("max_retries", 2)
    if "http_client" not in kwargs and "async_http_client" not in kwargs:
        kwargs.setdefault("http_client", httpx.Client(transport=httpx.MockTransport(recorder)))
        kwargs.setdefault(
            "async_http_client", httpx.AsyncClient(transport=httpx.MockTransport(recorder))
        )
    if not any(k in kwargs for k in ("opik_client", "trace", "span")):
        kwargs.setdefault("opik_client", FallbackOpikClient())
    return IdemcoreOpikClient(**kwargs)


def state(op: FallbackOpikClient) -> str:
    return json.dumps(op.to_dict(), default=str, sort_keys=True)


def span_metas(op: FallbackOpikClient) -> list[dict[str, Any]]:
    return [s.metadata for s in op.spans]


def scores(op: FallbackOpikClient) -> list[float]:
    return [f["value"] for f in op.feedback if f["name"] == "idemcore_receipt_verified"]


# ------------------------------------------------------------------ package
def test_version_and_exports() -> None:
    assert io_mod.__version__ == "0.1.0"
    assert io_mod.DEFAULT_BASE_URL == "https://api.idemcore.net/v1"
    assert io_mod.DEFAULT_MODEL == "qwen3-30b-a3b-fp8"
    assert io_mod.SUPPORTED_MODELS == (
        "qwen3-30b-a3b-fp8",
        "qwen3-coder-30b-a3b-fp8",
        "qwen3-vl-30b-a3b-fp8",
    )
    assert isinstance(OPIK_AVAILABLE, bool)
    for name in (
        "IdemcoreOpikClient",
        "record_receipt_in_opik",
        "FallbackOpikClient",
        "FallbackOpikTrace",
        "FallbackOpikSpan",
        "ReceiptLedger",
        "verify_receipt",
    ):
        assert name in io_mod.__all__


# ------------------------------------------------------------------ config
def test_api_key_required(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("IDEMCORE_API_KEY", raising=False)
    with pytest.raises(IdemcoreConfigError):
        IdemcoreOpikClient()


def test_api_key_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("IDEMCORE_API_KEY", "env-key")
    client = IdemcoreOpikClient()
    assert client._headers()["Authorization"] == "Bearer env-key"


def test_unsupported_model_rejected() -> None:
    with pytest.raises(IdemcoreConfigError):
        IdemcoreOpikClient(api_key=DUMMY_KEY, model="not-a-model")


def test_temperature_nonzero_rejected() -> None:
    client = IdemcoreOpikClient(api_key=DUMMY_KEY)
    with pytest.raises(IdemcoreConfigError):
        client.build_payload("hi", temperature=0.7)
    with pytest.raises(IdemcoreConfigError):
        client.build_payload("hi", extra_body={"temperature": 1.0})


def test_default_target_is_fallback() -> None:
    client = IdemcoreOpikClient(api_key=DUMMY_KEY)
    assert isinstance(client.opik_target, FallbackOpikClient)


# ------------------------------------------------------------------ chat
def test_chat_sync_records_metadata_and_feedback() -> None:
    rec = Recorder()
    op = FallbackOpikClient(project_name="p")
    client = make_client(rec, opik_client=op)
    result = client.chat("hello")

    assert result.content == "answer: hello"
    assert result.receipt_verified is True
    assert result.model == "qwen3-30b-a3b-fp8"
    assert rec.requests[0]["url"] == "https://api.idemcore.net/v1/chat/completions"
    assert rec.requests[0]["body"]["temperature"] == 0.0
    assert rec.requests[0]["body"]["model"] == "qwen3-30b-a3b-fp8"
    assert rec.requests[0]["headers"]["authorization"] == f"Bearer {DUMMY_KEY}"

    digest = compute_receipt_sha256(make_receipt())
    assert len(op.traces) == 1
    trace = op.traces[0]
    assert trace.name == "idemcore.chat"
    assert trace.project_name == "p"
    assert trace.end_time is not None
    assert len(op.spans) == 1
    span = op.spans[0]
    assert span.trace_id == trace.id
    assert span.type == "llm"
    meta = span.metadata
    assert meta["idemcore.receipt.present"] is True
    assert meta["idemcore.receipt.sha256"] == digest
    assert meta["idemcore.receipt.verified"] is True
    assert meta["idemcore.receipt.key_id"] == "idemcore-key-1"
    assert meta["idemcore.temperature"] == 0.0
    assert meta["idemcore.model"] == "qwen3-30b-a3b-fp8"
    assert "idemcore.receipt.reason" not in meta
    assert span.input == {"messages": [{"role": "user", "content": "hello"}]}
    assert span.output == {"output": "answer: hello"}
    assert span.end_time is not None
    assert scores(op) == [1.0]
    assert op.feedback[0]["id"] == span.id
    assert op.feedback[0]["entity"] == "span"
    assert op.feedback[0]["reason"] is None
    assert result.score_value == 1.0
    assert result.trace_id == trace.id
    assert result.span_id == span.id
    assert len(client.ledger) == 1
    assert client.last_receipt is not None


def test_client_without_child_span_records_on_trace() -> None:
    op = FallbackOpikClient()
    client = make_client(Recorder(), opik_client=op, create_span=False)
    result = client.chat("trace level")
    assert result.receipt_verified is True
    assert op.spans == []
    meta = op.traces[0].metadata
    assert meta["idemcore.receipt.verified"] is True
    assert scores(op) == [1.0]
    assert op.feedback[0]["entity"] == "trace"
    assert result.span_id is None


async def test_chat_async_works() -> None:
    rec = Recorder()
    op = FallbackOpikClient()
    client = make_client(rec, opik_client=op)
    result = await client.achat([{"role": "user", "content": "async hi"}], stop=["-"])
    assert result.content == "answer: async hi"
    assert result.receipt_verified is True
    assert rec.requests[0]["body"]["stop"] == ["-"]
    assert scores(op) == [1.0]
    await client.aclose()


@pytest.mark.parametrize("model", ["qwen3-30b-a3b-fp8", "qwen3-coder-30b-a3b-fp8", "qwen3-vl-30b-a3b-fp8"])
def test_all_models_supported(model: str) -> None:
    rec = Recorder()
    client = make_client(rec, model=model)
    result = client.chat("m")
    assert rec.requests[0]["body"]["model"] == model
    assert result.receipt_verified is True


def test_temperature_enforced_even_if_zero_passed() -> None:
    rec = Recorder()
    client = make_client(rec)
    client.chat("t", temperature=0.0)
    assert rec.requests[0]["body"]["temperature"] == 0.0


def test_custom_base_url() -> None:
    rec = Recorder()
    client = make_client(rec, base_url="https://example.invalid/v1/")
    client.chat("b")
    assert rec.requests[0]["url"] == "https://example.invalid/v1/chat/completions"


def test_header_receipt_extracted() -> None:
    rec = Recorder(header_receipt=True)
    client = make_client(rec)
    result = client.chat("h")
    assert result.receipt_verified is True


def test_retry_on_503() -> None:
    rec = Recorder(fail_times=1)
    client = make_client(rec)
    result = client.chat("retry")
    assert result.content == "answer: retry"
    assert len(rec.requests) == 2


async def test_async_retry_on_503() -> None:
    rec = Recorder(fail_times=1)
    client = make_client(rec)
    result = await client.achat("retry-async")
    assert result.receipt_verified is True
    assert len(rec.requests) == 2


def test_api_error_raises() -> None:
    rec = Recorder(status=401)
    client = make_client(rec)
    with pytest.raises(IdemcoreAPIError) as exc:
        client.chat("x")
    assert exc.value.status_code == 401


def test_invalid_json_raises() -> None:
    rec = Recorder(body=b"not json")
    client = make_client(rec)
    with pytest.raises(IdemcoreAPIError):
        client.chat("x")


async def test_context_managers() -> None:
    rec = Recorder()
    with make_client(rec) as client:
        assert client.chat("c").receipt_verified is True
    async with make_client(rec) as client2:
        assert (await client2.achat("c2")).receipt_verified is True


# ------------------------------------------------------------- failures
def test_missing_receipt_records_zero_score() -> None:
    op = FallbackOpikClient()
    client = make_client(Recorder(receipt=None), opik_client=op)
    result = client.chat("no receipt")
    assert result.receipt_verified is False
    meta = span_metas(op)[0]
    assert meta["idemcore.receipt.present"] is False
    assert meta["idemcore.receipt.reason"] == "missing_receipt"
    assert scores(op) == [0.0]
    assert "missing_receipt" in op.feedback[0]["reason"]


def test_tampered_receipt_records_reason() -> None:
    bad = make_receipt()
    bad["seq"] = 999
    op = FallbackOpikClient()
    client = make_client(Recorder(receipt=bad), opik_client=op)
    result = client.chat("tampered")
    assert result.receipt_verified is False
    assert span_metas(op)[0]["idemcore.receipt.reason"] == "invalid_signature"
    assert scores(op) == [0.0]


def test_malformed_receipt_records_zero() -> None:
    op = FallbackOpikClient()
    client = make_client(Recorder(receipt={"foo": "bar"}), opik_client=op)
    result = client.chat("malformed")
    assert result.receipt_verified is False
    assert scores(op) == [0.0]


def test_wrong_public_key_fails() -> None:
    op = FallbackOpikClient()
    other_pub = OTHER_KEY.public_key().public_bytes_raw()
    client = make_client(Recorder(), opik_client=op, public_key=other_pub)
    result = client.chat("wrong key")
    assert result.receipt_verified is False
    assert scores(op) == [0.0]


def test_strict_mode_records_then_raises() -> None:
    bad = make_receipt()
    bad["output_sha256"] = "f" * 64
    op = FallbackOpikClient()
    client = make_client(Recorder(receipt=bad), opik_client=op, strict_receipts=True)
    with pytest.raises(IdemcoreReceiptError) as exc:
        client.chat("strict")
    assert exc.value.verification is not None
    assert exc.value.verification.valid is False
    assert span_metas(op)[0]["idemcore.receipt.verified"] is False
    assert "idemcore.receipt.reason" in span_metas(op)[0]
    assert scores(op) == [0.0]


async def test_async_strict_missing_receipt_raises() -> None:
    op = FallbackOpikClient()
    client = make_client(Recorder(receipt=None), opik_client=op, strict_receipts=True)
    with pytest.raises(IdemcoreReceiptError):
        await client.achat("strict-async")
    assert scores(op) == [0.0]
    assert span_metas(op)[0]["idemcore.receipt.present"] is False


def test_strict_mode_passes_on_valid_receipt() -> None:
    client = make_client(Recorder(), strict_receipts=True)
    assert client.chat("ok").receipt_verified is True


# -------------------------------------------------------------- attachments
def test_attachment_logged_redacted() -> None:
    receipt = make_receipt(api_key="leak-me", internal_compute_node="node-x")
    op = FallbackOpikClient()
    client = make_client(Recorder(receipt=receipt), opik_client=op, attach_receipts=True)
    result = client.chat("attachment")
    assert result.attachment_path == f"receipts/{compute_receipt_sha256(receipt)}.json"
    span = op.spans[0]
    assert list(span.attachments) == [result.attachment_path]
    stored = json.loads(span.attachments[result.attachment_path]["data"])
    assert span.attachments[result.attachment_path]["content_type"] == "application/json"
    assert "signature" not in stored
    assert "public_key" not in stored
    assert "api_key" not in stored
    assert "internal_compute_node" not in stored
    assert stored["key_id"] == "idemcore-key-1"


def test_no_attachment_by_default() -> None:
    op = FallbackOpikClient()
    client = make_client(Recorder(), opik_client=op)
    result = client.chat("no attachment")
    assert result.attachment_path is None
    assert op.attachments() == {}


def test_artifact_receipt_helper() -> None:
    cleaned = artifact_receipt(make_receipt(secret="s"))
    assert "signature" not in cleaned
    assert "public_key" not in cleaned
    assert "secret" not in cleaned
    assert canonical_artifact_path("XYZ") is None
    assert canonical_artifact_path("a" * 64) == f"receipts/{'a' * 64}.json"


# ---------------------------------------------------------------- leakage
def test_no_secret_leakage_into_opik() -> None:
    receipt = make_receipt(
        authorization="Bearer leaked-token",
        api_key=DUMMY_KEY,
        compute_backend="internal-xyz",
    )
    op = FallbackOpikClient()
    client = make_client(
        Recorder(receipt=receipt),
        opik_client=op,
        attach_receipts=True,
        metadata={"api_key": DUMMY_KEY, "Authorization": f"Bearer {DUMMY_KEY}", "note": "ok"},
    )
    client.chat("leak check", metadata={"note2": f"Bearer {DUMMY_KEY}"})
    client.chat("leak check trace", metadata={"secret": DUMMY_KEY})
    bad = make_receipt()
    bad["signature"] = base64.b64encode(b"\x00" * 64).decode()
    record_receipt_in_opik(
        op,
        bad,
        attach_receipt=True,
        inputs={"api_key": DUMMY_KEY},
        outputs={"signature": bad["signature"], "public_key": PUB_B64},
    )
    record_receipt_in_opik(op, receipt, attach_receipt=True, create_span=False)
    trace = FallbackOpikTrace(id="t-leak", name="t", project_name=None)
    record_receipt_in_opik(trace, receipt, attach_receipt=True, outputs=receipt)
    span = FallbackOpikSpan(trace_id="t-leak", id="s-leak", name="s", project_name=None)
    record_receipt_in_opik(span, bad, attach_receipt=True, outputs=receipt)
    record_receipt_in_opik(span, None, attach_receipt=True)
    snap = (
        state(op)
        + json.dumps(trace.to_dict(), default=str, sort_keys=True)
        + json.dumps(span.to_dict(), default=str, sort_keys=True)
    )
    # traces, spans, metadata, inputs, outputs, feedback scores, and attachments are all covered
    assert op.traces and op.spans and op.feedback and op.attachments()
    assert trace.spans and trace.spans[0].attachments
    assert span.feedback_scores and span.attachments
    assert DUMMY_KEY not in snap
    assert "Bearer leaked-token" not in snap
    assert "internal-xyz" not in snap
    assert receipt["signature"] not in snap
    assert PUB_B64 not in snap
    assert bad["signature"] not in snap
    assert "leak-me" not in snap


def test_sanitize_metadata() -> None:
    out = sanitize_metadata(
        {
            "api_key": "x",
            "Authorization": "y",
            "signature": "z",
            "public_key": "p",
            "internal_field": 1,
            "ok": "value",
            "nested": {"secret": 2, "keep": "Bearer abcdef"},
        }
    )
    assert out == {"ok": "value", "nested": {"keep": "[redacted]"}}


# ------------------------------------------------------------ JSONL + ledger
def test_jsonl_receipt_log(tmp_path: Any) -> None:
    log_path = tmp_path / "logs" / "receipts.jsonl"
    client = make_client(Recorder(), receipt_log_path=log_path)
    client.chat("one")
    client.chat("two")
    lines = log_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    entry = json.loads(lines[0])
    assert entry["receipt"]["key_id"] == "idemcore-key-1"
    assert verify_receipt(entry["receipt"]).valid is True


def test_ledger_thread_safe() -> None:
    ledger = ReceiptLedger()

    def worker(i: int) -> None:
        for j in range(50):
            ledger.record({"i": i, "j": j})

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(ledger) == 200
    assert len(ledger.receipt_entries) == 200
    ledger.clear_receipts()
    assert len(ledger) == 0


def test_ledger_returns_copies() -> None:
    ledger = ReceiptLedger()
    ledger.record({"a": 1})
    got = ledger.last_receipt
    assert got is not None
    got["a"] = 2
    assert ledger.last_receipt == {"a": 1}
    assert ledger.last_receipt_entry is not None


def test_concurrent_chats_record_all_traces() -> None:
    op = FallbackOpikClient()
    client = make_client(Recorder(), opik_client=op)
    threads = [threading.Thread(target=client.chat, args=(f"m{i}",)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(op.traces) == 8
    assert len(op.spans) == 8
    assert scores(op) == [1.0] * 8


# ----------------------------------------------------------- verification
def test_verify_receipt_cases() -> None:
    good = make_receipt()
    assert verify_receipt(good).valid is True
    assert verify_receipt(None).reason == "missing_receipt"
    assert verify_receipt({}).reason == "missing_receipt"
    unsigned = {k: v for k, v in good.items() if k != "signature"}
    assert verify_receipt(unsigned).reason == "missing_signature"
    bad_sig = dict(good, signature="!!!!")
    assert verify_receipt(bad_sig).reason == "invalid_signature_encoding"
    no_key = {k: v for k, v in good.items() if k != "public_key"}
    assert verify_receipt(no_key).reason == "missing_public_key"
    assert verify_receipt(good, expected_sha256="0" * 64).reason == "sha256_mismatch"
    assert verify_receipt(good, expected_sha256=compute_receipt_sha256(good)).valid is True


def test_verify_receipt_with_supplied_key() -> None:
    good = make_receipt()
    assert verify_receipt(good, public_key=KEY.public_key()).valid is True
    assert verify_receipt(good, public_key=KEY.public_key().public_bytes_raw()).valid is True


# --------------------------------------------------------------- fallback
def test_fallback_client_lifecycle() -> None:
    op = FallbackOpikClient(project_name="proj")
    trace = op.trace(name="t", input={"q": 1}, metadata={"a": 1})
    trace.update(metadata={"b": 2})
    assert trace.metadata == {"a": 1, "b": 2}
    span = trace.span(name="s", type="llm")
    nested = span.span(name="nested")
    assert nested.parent_span_id == span.id
    span.log_feedback_score("k", 0.5, reason="r")
    op.log_traces_feedback_scores([{"id": trace.id, "name": "k2", "value": 1.0}])
    op.log_spans_feedback_scores(scores=[{"id": span.id, "name": "k3", "value": 0.0}])
    op.update_trace(trace.id, "proj", metadata={"c": 3})
    op.update_span(span.id, trace.id, None, "proj", output={"o": 1})
    span.end(output={"done": True})
    trace.end()
    assert op.flush() is True
    assert op.flush_count == 1
    assert trace.metadata["c"] == 3
    assert span.output == {"o": 1, "done": True}
    assert trace.end_time is not None and span.end_time is not None
    assert len(op.feedback) == 3
    assert op.get_trace(trace.id) is trace
    assert op.get_span(span.id) is span
    loose = op.span(name="loose")
    assert op.get_span(loose.id) is loose
    assert json.loads(state(op))["project_name"] == "proj"


def test_classify_target() -> None:
    op = FallbackOpikClient()
    trace = op.trace(name="t")
    span = trace.span(name="s")
    assert classify_target(op) == "client"
    assert classify_target(trace) == "trace"
    assert classify_target(span) == "span"
    assert classify_target({}) == "dict"
    assert classify_target(None) is None


def test_trace_target_creates_child_span() -> None:
    trace = FallbackOpikTrace(id="trace-1", name="pipeline", project_name=None)
    out = record_receipt_in_opik(trace, make_receipt(), attach_receipt=True)
    assert out.valid is True
    assert out.target_kind == "trace"
    assert out.trace_id == "trace-1"
    assert len(trace.spans) == 1
    child = trace.spans[0]
    assert out.span_id == child.id
    assert child.metadata["idemcore.receipt.verified"] is True
    assert child.feedback_scores[0]["value"] == 1.0
    assert out.attachment_path in child.attachments
    assert child.end_time is not None


def test_trace_target_without_child_span_updates_trace() -> None:
    trace = FallbackOpikTrace(id="trace-2", name="pipeline", project_name=None)
    out = record_receipt_in_opik(
        trace, make_receipt(), create_span=False, attach_receipt=True, end_observation=False
    )
    assert trace.spans == []
    assert trace.metadata["idemcore.receipt.verified"] is True
    assert trace.feedback_scores[0]["entity"] == "trace"
    assert out.attachment_path in trace.attachments
    assert trace.end_time is None


def test_span_target_updates_span() -> None:
    span = FallbackOpikSpan(trace_id="trace-3", id="span-3", name="llm", project_name=None)
    rec = Recorder(receipt=None)
    client = make_client(rec, span=span, strict_receipts=True)
    with pytest.raises(IdemcoreReceiptError):
        client.chat("span")
    assert span.metadata["idemcore.receipt.reason"] == "missing_receipt"
    assert span.feedback_scores[0]["value"] == 0.0
    assert span.end_time is not None


def test_trace_target_on_client_option() -> None:
    trace = FallbackOpikTrace(id="trace-4", name="pipeline", project_name=None)
    client = make_client(Recorder(), trace=trace)
    result = client.chat("via trace")
    assert result.trace_id == "trace-4"
    assert result.span_id == trace.spans[0].id


def test_dict_target_recording() -> None:
    target: dict[str, Any] = {}
    out = record_receipt_in_opik(target, make_receipt(), attach_receipt=True)
    assert out.valid is True
    assert target["traces"][0]["metadata"]["idemcore.receipt.present"] is True
    assert target["feedback_scores"][0]["value"] == 1.0
    assert out.attachment_written is True


def test_none_target_verifies_without_recording() -> None:
    out = record_receipt_in_opik(None, make_receipt())
    assert out.valid is True
    assert out.recorded is False


def test_verify_disabled_records_unverified() -> None:
    op = FallbackOpikClient()
    out = record_receipt_in_opik(op, make_receipt(), verify=False)
    assert out.metadata["idemcore.receipt.verified"] is False
    assert op.feedback == []


class MinimalObservation:
    """Duck-typed observation that stores metadata in a plain dict attribute."""

    def __init__(self) -> None:
        self.metadata: dict[str, Any] = {}
        self.scores: list[tuple[str, float]] = []

    def log_feedback_score(self, name: str, value: float, **kwargs: Any) -> None:
        self.scores.append((name, value))


class MinimalClient:
    def __init__(self) -> None:
        self.created: list[MinimalObservation] = []

    def trace(self, name: str | None = None, **kwargs: Any) -> MinimalObservation:
        obs = MinimalObservation()
        obs.metadata.update(kwargs.get("metadata") or {})
        self.created.append(obs)
        return obs


def test_duck_typed_minimal_client() -> None:
    duck = MinimalClient()
    out = record_receipt_in_opik(duck, make_receipt())
    assert out.recorded is True
    assert duck.created[0].metadata["idemcore.receipt.verified"] is True
    assert duck.created[0].scores == [("idemcore_receipt_verified", 1.0)]


class ScoresOnlyClient:
    """Duck-typed client whose traces lack log_feedback_score; scores go through the client."""

    def __init__(self) -> None:
        self.trace_scores: list[dict[str, Any]] = []

    def trace(self, **kwargs: Any) -> Any:
        class _T:
            id = "trace-x"
            metadata: ClassVar[dict[str, Any]] = {}

        return _T()

    def log_traces_feedback_scores(self, scores: Any) -> None:
        self.trace_scores.extend(scores)


def test_feedback_via_client_batch_method() -> None:
    duck = ScoresOnlyClient()
    out = record_receipt_in_opik(duck, make_receipt(), create_span=False)
    assert out.feedback_recorded is True
    assert duck.trace_scores[0]["name"] == "idemcore_receipt_verified"
    assert duck.trace_scores[0]["id"] == "trace-x"


class Broken:
    def trace(self, *a: Any, **k: Any) -> None:
        raise RuntimeError("broken")


def test_failing_target_never_breaks_chat() -> None:
    client = make_client(Recorder(), opik_client=Broken())
    assert client.chat("broken").receipt_verified is True


# ---------------------------------------------------------- optional real SDK
requires_sdk = pytest.mark.skipif(
    importlib.util.find_spec("opik") is None, reason="opik SDK not installed"
)


@requires_sdk
def test_real_opik_client_offline(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    import opik

    monkeypatch.setenv("OPIK_CONFIG_PATH", str(tmp_path / "no-such-opik-config"))
    monkeypatch.setenv("OPIK_TRACK_DISABLE", "true")
    sent: list[Any] = []
    real = opik.Opik(
        project_name="idemcore-test",
        host="https://example.invalid/api",
        _show_misconfiguration_message=False,
    )
    streamer = real._streamer
    original_put = streamer.put

    def capture(message: Any) -> None:
        sent.append(message)

    monkeypatch.setattr(streamer, "put", capture)
    receipt = make_receipt(api_key=DUMMY_KEY)
    client = make_client(Recorder(receipt=receipt), opik_client=real, attach_receipts=True)
    result = client.chat("real client")
    assert result.receipt_verified is True
    assert result.trace_id is not None
    assert result.span_id is not None
    bad = make_receipt()
    bad["seq"] = 42
    out = record_receipt_in_opik(real, bad, attach_receipt=True, create_span=False)
    assert out.reason == "invalid_signature"
    assert out.recorded is True
    trace = real.trace(name="pipeline", input={})
    out2 = record_receipt_in_opik(trace, receipt, attach_receipt=True)
    assert out2.span_id is not None
    span = trace.span(name="manual", type="llm")
    out3 = record_receipt_in_opik(span, bad)
    assert out3.span_id == span.id
    monkeypatch.setattr(streamer, "put", original_put)
    real.end()
    dumped = json.dumps([_dump(m) for m in sent], default=str)
    assert "idemcore_receipt_verified" in dumped
    assert "invalid_signature" in dumped
    assert "idemcore.receipt.sha256" in dumped
    assert receipt["signature"] not in dumped
    assert PUB_B64 not in dumped
    assert DUMMY_KEY not in dumped


def _dump(message: Any) -> Any:
    for attr in ("model_dump", "dict"):
        fn = getattr(message, attr, None)
        if callable(fn):
            try:
                return fn()
            except Exception:  # noqa: BLE001, S110
                pass
    return repr(message) + str(getattr(message, "__dict__", ""))
