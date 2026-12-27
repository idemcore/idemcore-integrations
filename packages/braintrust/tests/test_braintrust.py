"""Mocked unit tests for idemcore-braintrust (offline, without the braintrust package)."""

from __future__ import annotations

import base64
import importlib.util
import json
import threading
from typing import Any

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

import idemcore_braintrust as ib
from idemcore_braintrust import (
    FallbackAttachment,
    FallbackBraintrustClient,
    FallbackSpan,
    IdemcoreAPIError,
    IdemcoreBraintrustClient,
    IdemcoreConfigError,
    IdemcoreReceiptError,
    ReceiptLedger,
    artifact_receipt,
    canonical_artifact_path,
    compute_receipt_sha256,
    record_receipt_in_braintrust,
    sanitize_metadata,
    verify_receipt,
)
from idemcore_braintrust._braintrust import BRAINTRUST_AVAILABLE
from idemcore_braintrust.receipts import canonical_receipt_bytes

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


def make_client(recorder: Any, **kwargs: Any) -> IdemcoreBraintrustClient:
    kwargs.setdefault("api_key", DUMMY_KEY)
    kwargs.setdefault("max_retries", 2)
    if "http_client" not in kwargs and "async_http_client" not in kwargs:
        kwargs.setdefault("http_client", httpx.Client(transport=httpx.MockTransport(recorder)))
        kwargs.setdefault(
            "async_http_client", httpx.AsyncClient(transport=httpx.MockTransport(recorder))
        )
    kwargs.setdefault("braintrust_client", FallbackBraintrustClient())
    return IdemcoreBraintrustClient(**kwargs)


def state(bt: FallbackBraintrustClient) -> str:
    def default(o: Any) -> Any:
        if hasattr(o, "to_dict"):
            return o.to_dict()
        return str(o)

    return json.dumps(bt.to_dict(), default=default, sort_keys=True)


def records(bt: FallbackBraintrustClient) -> list[dict[str, Any]]:
    return bt.all_records()


def scores(bt: FallbackBraintrustClient) -> list[float]:
    out: list[float] = []
    for rec in records(bt):
        s = rec.get("scores")
        if isinstance(s, dict) and "idemcore_receipt_verified" in s:
            out.append(s["idemcore_receipt_verified"])
    return out


def metas(bt: FallbackBraintrustClient) -> list[dict[str, Any]]:
    return [r["metadata"] for r in records(bt) if isinstance(r.get("metadata"), dict)]


# ------------------------------------------------------------------ package
def test_version_and_exports() -> None:
    assert ib.__version__ == "0.1.0"
    assert ib.DEFAULT_BASE_URL == "https://api.idemcore.net/v1"
    assert ib.DEFAULT_MODEL == "qwen3-30b-a3b-fp8"
    assert ib.SUPPORTED_MODELS == (
        "qwen3-30b-a3b-fp8",
        "qwen3-coder-30b-a3b-fp8",
        "qwen3-vl-30b-a3b-fp8",
    )
    assert isinstance(BRAINTRUST_AVAILABLE, bool)


# ------------------------------------------------------------------ config
def test_api_key_required(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("IDEMCORE_API_KEY", raising=False)
    with pytest.raises(IdemcoreConfigError):
        IdemcoreBraintrustClient()


def test_api_key_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("IDEMCORE_API_KEY", "env-key")
    client = IdemcoreBraintrustClient()
    assert client._headers()["Authorization"] == "Bearer env-key"


def test_unsupported_model_rejected() -> None:
    with pytest.raises(IdemcoreConfigError):
        IdemcoreBraintrustClient(api_key=DUMMY_KEY, model="not-a-model")


def test_temperature_nonzero_rejected() -> None:
    client = IdemcoreBraintrustClient(api_key=DUMMY_KEY)
    with pytest.raises(IdemcoreConfigError):
        client.build_payload("hi", temperature=0.7)
    with pytest.raises(IdemcoreConfigError):
        client.build_payload("hi", extra_body={"temperature": 1.0})


# ------------------------------------------------------------------ chat
def test_chat_sync_records_metadata_and_score() -> None:
    rec = Recorder()
    bt = FallbackBraintrustClient(project="p")
    client = make_client(rec, braintrust_client=bt)
    result = client.chat("hello")

    assert result.content == "answer: hello"
    assert result.receipt_verified is True
    assert result.model == "qwen3-30b-a3b-fp8"
    assert rec.requests[0]["url"] == "https://api.idemcore.net/v1/chat/completions"
    assert rec.requests[0]["body"]["temperature"] == 0.0
    assert rec.requests[0]["body"]["model"] == "qwen3-30b-a3b-fp8"
    assert rec.requests[0]["headers"]["authorization"] == f"Bearer {DUMMY_KEY}"

    digest = compute_receipt_sha256(make_receipt())
    assert len(bt.spans) == 1
    span = bt.spans[0]
    assert isinstance(span, FallbackSpan)
    assert span.name == "idemcore.chat"
    assert span.closed is True
    meta = span.row["metadata"]
    assert meta["idemcore.receipt.present"] is True
    assert meta["idemcore.receipt.sha256"] == digest
    assert meta["idemcore.receipt.verified"] is True
    assert meta["idemcore.receipt.key_id"] == "idemcore-key-1"
    assert meta["idemcore.temperature"] == 0.0
    assert "idemcore.receipt.reason" not in meta
    assert span.row["scores"] == {"idemcore_receipt_verified": 1.0}
    assert span.row["input"] == [{"role": "user", "content": "hello"}]
    assert span.row["output"] == "answer: hello"
    assert result.score_value == 1.0
    assert result.span_id == span.id
    assert len(client.ledger) == 1
    assert client.last_receipt is not None


async def test_chat_async_works() -> None:
    rec = Recorder()
    bt = FallbackBraintrustClient()
    client = make_client(rec, braintrust_client=bt)
    result = await client.achat([{"role": "user", "content": "async hi"}], stop=["\n"])
    assert result.content == "answer: async hi"
    assert result.receipt_verified is True
    assert rec.requests[0]["body"]["stop"] == ["\n"]
    assert scores(bt) == [1.0]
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


# ------------------------------------------------------------- failures
def test_missing_receipt_records_zero_score() -> None:
    rec = Recorder(receipt=None)
    bt = FallbackBraintrustClient()
    client = make_client(rec, braintrust_client=bt)
    result = client.chat("no receipt")
    assert result.receipt_verified is False
    meta = metas(bt)[0]
    assert meta["idemcore.receipt.present"] is False
    assert meta["idemcore.receipt.reason"] == "missing_receipt"
    assert scores(bt) == [0.0]


def test_tampered_receipt_records_reason() -> None:
    bad = make_receipt()
    bad["seq"] = 999
    rec = Recorder(receipt=bad)
    bt = FallbackBraintrustClient()
    client = make_client(rec, braintrust_client=bt)
    result = client.chat("tampered")
    assert result.receipt_verified is False
    assert metas(bt)[0]["idemcore.receipt.reason"] == "invalid_signature"
    assert scores(bt) == [0.0]


def test_wrong_public_key_fails() -> None:
    rec = Recorder()
    bt = FallbackBraintrustClient()
    other_pub = OTHER_KEY.public_key().public_bytes_raw()
    client = make_client(rec, braintrust_client=bt, public_key=other_pub)
    result = client.chat("wrong key")
    assert result.receipt_verified is False
    assert scores(bt) == [0.0]


def test_strict_mode_records_then_raises() -> None:
    bad = make_receipt()
    bad["output_sha256"] = "f" * 64
    rec = Recorder(receipt=bad)
    bt = FallbackBraintrustClient()
    client = make_client(rec, braintrust_client=bt, strict_receipts=True)
    with pytest.raises(IdemcoreReceiptError) as exc:
        client.chat("strict")
    assert exc.value.verification is not None
    assert exc.value.verification.valid is False
    assert metas(bt)[0]["idemcore.receipt.verified"] is False
    assert "idemcore.receipt.reason" in metas(bt)[0]
    assert scores(bt) == [0.0]


async def test_async_strict_missing_receipt_raises() -> None:
    rec = Recorder(receipt=None)
    bt = FallbackBraintrustClient()
    client = make_client(rec, braintrust_client=bt, strict_receipts=True)
    with pytest.raises(IdemcoreReceiptError):
        await client.achat("strict-async")
    assert scores(bt) == [0.0]


def test_strict_mode_passes_on_valid_receipt() -> None:
    rec = Recorder()
    client = make_client(rec, strict_receipts=True)
    assert client.chat("ok").receipt_verified is True


# -------------------------------------------------------------- attachments
def test_attachment_logged_redacted() -> None:
    receipt = make_receipt(api_key="leak-me", internal_compute_node="node-x")
    rec = Recorder(receipt=receipt)
    bt = FallbackBraintrustClient()
    client = make_client(rec, braintrust_client=bt, attach_receipts=True)
    result = client.chat("attachment")
    assert result.attachment_path is not None
    assert result.attachment_path.startswith("receipts/")
    assert result.attachment_path.endswith(".json")
    atts = bt.attachments()
    assert len(atts) == 1
    assert atts[0]["filename"] == result.attachment_path
    stored = json.loads(atts[0]["data"])
    assert "signature" not in stored
    assert "public_key" not in stored
    assert "api_key" not in stored
    assert "internal_compute_node" not in stored
    assert stored["key_id"] == "idemcore-key-1"
    assert "idemcore_receipt" in bt.spans[0].row["output"]


def test_no_attachment_by_default() -> None:
    rec = Recorder()
    bt = FallbackBraintrustClient()
    client = make_client(rec, braintrust_client=bt)
    result = client.chat("no attachment")
    assert result.attachment_path is None
    assert bt.attachments() == []


def test_artifact_receipt_helper() -> None:
    cleaned = artifact_receipt(make_receipt(secret="s"))
    assert "signature" not in cleaned
    assert "public_key" not in cleaned
    assert "secret" not in cleaned
    assert canonical_artifact_path("XYZ") is None
    assert canonical_artifact_path("a" * 64) == f"receipts/{'a' * 64}.json"


# ---------------------------------------------------------------- leakage
def test_no_secret_leakage_into_braintrust() -> None:
    receipt = make_receipt(
        authorization="Bearer leaked-token",
        api_key=DUMMY_KEY,
        compute_backend="internal-xyz",
    )
    rec = Recorder(receipt=receipt)
    bt = FallbackBraintrustClient()
    client = make_client(
        rec,
        braintrust_client=bt,
        attach_receipts=True,
        metadata={"api_key": DUMMY_KEY, "Authorization": f"Bearer {DUMMY_KEY}", "note": "ok"},
    )
    client.chat("leak check", metadata={"note2": f"Bearer {DUMMY_KEY}"})
    bad = make_receipt()
    bad["signature"] = base64.b64encode(b"\x00" * 64).decode()
    record_receipt_in_braintrust(
        bt,
        bad,
        attach_receipt=True,
        input={"api_key": DUMMY_KEY},
        output={"signature": bad["signature"], "public_key": PUB_B64},
    )
    record_receipt_in_braintrust(bt, receipt, start_span=False)
    snap = state(bt)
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
    rec = Recorder()
    client = make_client(rec, receipt_log_path=log_path)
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
    bt = FallbackBraintrustClient(project="proj", experiment="exp")
    with bt.start_span(name="root") as span:
        span.log(input="q", metadata={"a": 1})
        span.log(metadata={"b": 2}, scores={"s": 0.5})
        child = span.start_span(name="child")
        child.log(output="c")
        child.close()
    assert bt.spans[0].closed is True
    assert bt.spans[0].row["metadata"] == {"a": 1, "b": 2}
    assert bt.spans[1].parent_id == bt.spans[0].id
    row_id = bt.log(input="i", output="o", scores={"s": 1.0}, metadata={"m": 1})
    assert bt.rows[0]["id"] == row_id
    bt.flush()
    assert bt.flush_count == 1
    summary = bt.summarize()
    assert summary["rows"] == 1
    assert summary["spans"] == 2
    assert summary["scores"]["s"]["count"] == 2
    att = FallbackAttachment(data='{"x": 1}', filename="receipts/x.json")
    assert att.to_dict()["data"] == '{"x": 1}'
    assert bt.Attachment is FallbackAttachment
    bt.clear()
    assert bt.rows == [] and bt.spans == []


def test_dict_target_recording() -> None:
    target: dict[str, Any] = {}
    res = record_receipt_in_braintrust(target, make_receipt(), attach_receipt=True)
    assert res.valid is True
    assert res.logged is True
    row = target["rows"][0]
    assert row["metadata"]["idemcore.receipt.verified"] is True
    assert row["scores"]["idemcore_receipt_verified"] == 1.0
    assert res.attachment_written is True
    assert res.attachment_path is not None


def test_span_target_logs_child_span() -> None:
    bt = FallbackBraintrustClient()
    parent = bt.start_span(name="eval-case")
    client = make_client(Recorder(), span=parent)
    client.chat("nested")
    assert len(bt.spans) == 2
    assert bt.spans[1].parent_id == parent.id
    assert bt.spans[1].row["scores"]["idemcore_receipt_verified"] == 1.0


def test_no_child_span_logs_on_span_itself() -> None:
    bt = FallbackBraintrustClient()
    parent = bt.start_span(name="eval-case")
    client = make_client(Recorder(), span=parent, start_span=False)
    client.chat("same span")
    assert len(bt.spans) == 1
    assert parent.row["metadata"]["idemcore.receipt.verified"] is True


class DuckExperiment:
    """Minimal duck-typed stand-in for a Braintrust Experiment or Logger."""

    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []

    def log(self, **event: Any) -> str:
        self.rows.append(event)
        return "row-1"


def test_duck_typed_experiment_without_spans() -> None:
    exp = DuckExperiment()
    client = make_client(Recorder(), experiment=exp)
    client.chat("duck")
    assert exp.rows[0]["metadata"]["idemcore.receipt.verified"] is True
    assert exp.rows[0]["scores"]["idemcore_receipt_verified"] == 1.0


def test_failing_target_never_breaks_chat() -> None:
    class Broken:
        def start_span(self, *a: Any, **k: Any) -> Any:
            raise RuntimeError("broken")

        def log(self, *a: Any, **k: Any) -> None:
            raise RuntimeError("broken")

    client = make_client(Recorder(), logger=Broken())
    assert client.chat("broken").receipt_verified is True


# ---------------------------------------------------------- optional real SDK
@pytest.mark.skipif(
    importlib.util.find_spec("braintrust") is None, reason="braintrust SDK not installed"
)
def test_real_braintrust_offline_logger() -> None:
    import braintrust
    from braintrust import logger as bt_logger
    from braintrust import test_helpers

    test_helpers.simulate_login()
    try:
        with bt_logger._internal_with_memory_background_logger() as bgl:
            lg = braintrust.init_logger(
                project="idemcore-braintrust-test",
                project_id="idemcore-test-project",
                set_current=False,
            )
            client = make_client(Recorder(), logger=lg, attach_receipts=True)
            result = client.chat("real braintrust logger")
            assert result.receipt_verified is True

            bad = make_receipt()
            bad["seq"] = 42
            out = record_receipt_in_braintrust(lg, bad, attach_receipt=True)
            assert out.reason == "invalid_signature"
            with lg.start_span(name="case") as span:
                record_receipt_in_braintrust(span, make_receipt())
            lg.flush()
            rows = list(bgl.pop())
    finally:
        test_helpers.simulate_logout()

    assert rows, "expected logged rows in the memory background logger"
    dumped = json.dumps(rows, default=str, sort_keys=True)
    assert "idemcore_receipt_verified" in dumped
    assert "idemcore.receipt.reason" in dumped
    assert "invalid_signature" in dumped
    receipt = make_receipt()
    assert receipt["signature"] not in dumped
    assert PUB_B64 not in dumped
    assert DUMMY_KEY not in dumped
