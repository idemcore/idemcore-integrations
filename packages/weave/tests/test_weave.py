"""Mocked unit tests for idemcore-weave (offline; SDK tests skipped without weave)."""

from __future__ import annotations

import base64
import importlib.util
import json
import threading
from typing import Any

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

import idemcore_weave as iw
from idemcore_weave import (
    FallbackWeaveCall,
    FallbackWeaveClient,
    IdemcoreAPIError,
    IdemcoreConfigError,
    IdemcoreReceiptError,
    IdemcoreReceiptScorer,
    IdemcoreWeaveClient,
    ReceiptLedger,
    canonical_payload_path,
    classify_target,
    compute_receipt_sha256,
    payload_receipt,
    record_receipt_in_weave,
    sanitize_metadata,
    verify_receipt,
)
from idemcore_weave._weave import WEAVE_AVAILABLE
from idemcore_weave.receipts import canonical_receipt_bytes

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


def make_client(recorder: Any, **kwargs: Any) -> IdemcoreWeaveClient:
    kwargs.setdefault("api_key", DUMMY_KEY)
    kwargs.setdefault("max_retries", 2)
    if "http_client" not in kwargs and "async_http_client" not in kwargs:
        kwargs.setdefault("http_client", httpx.Client(transport=httpx.MockTransport(recorder)))
        kwargs.setdefault(
            "async_http_client", httpx.AsyncClient(transport=httpx.MockTransport(recorder))
        )
    if not any(k in kwargs for k in ("weave_client", "call")):
        kwargs.setdefault("weave_client", FallbackWeaveClient())
    return IdemcoreWeaveClient(**kwargs)


def state(wc: FallbackWeaveClient) -> str:
    return json.dumps(wc.to_dict(), default=str, sort_keys=True)


def scores(wc: FallbackWeaveClient) -> list[float]:
    return [
        f["payload"]["idemcore_receipt_verified"]
        for f in wc.feedback
        if f["feedback_type"] == "idemcore.receipt"
    ]


# ------------------------------------------------------------------ package
def test_version_and_exports() -> None:
    assert iw.__version__ == "0.1.0"
    assert iw.DEFAULT_BASE_URL == "https://api.idemcore.net/v1"
    assert iw.DEFAULT_MODEL == "qwen3-30b-a3b-fp8"
    assert iw.SUPPORTED_MODELS == (
        "qwen3-30b-a3b-fp8",
        "qwen3-coder-30b-a3b-fp8",
        "qwen3-vl-30b-a3b-fp8",
    )
    assert isinstance(WEAVE_AVAILABLE, bool)
    for name in (
        "IdemcoreWeaveClient",
        "record_receipt_in_weave",
        "IdemcoreReceiptScorer",
        "FallbackWeaveClient",
        "FallbackWeaveCall",
        "ReceiptLedger",
        "verify_receipt",
    ):
        assert name in iw.__all__


# ------------------------------------------------------------------ config
def test_api_key_required(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("IDEMCORE_API_KEY", raising=False)
    with pytest.raises(IdemcoreConfigError):
        IdemcoreWeaveClient()


def test_api_key_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("IDEMCORE_API_KEY", "env-key")
    client = IdemcoreWeaveClient()
    assert client._headers()["Authorization"] == "Bearer env-key"


def test_unsupported_model_rejected() -> None:
    with pytest.raises(IdemcoreConfigError):
        IdemcoreWeaveClient(api_key=DUMMY_KEY, model="not-a-model")


def test_temperature_nonzero_rejected() -> None:
    client = IdemcoreWeaveClient(api_key=DUMMY_KEY)
    with pytest.raises(IdemcoreConfigError):
        client.build_payload("hi", temperature=0.7)
    with pytest.raises(IdemcoreConfigError):
        client.build_payload("hi", extra_body={"temperature": 1.0})


def test_default_target_is_fallback() -> None:
    client = IdemcoreWeaveClient(api_key=DUMMY_KEY)
    assert isinstance(client.weave_target, FallbackWeaveClient)


# ------------------------------------------------------------------ chat
def test_chat_sync_records_attributes_summary_and_feedback() -> None:
    rec = Recorder()
    wc = FallbackWeaveClient(project="p")
    client = make_client(rec, weave_client=wc)
    result = client.chat("hello")

    assert result.content == "answer: hello"
    assert result.receipt_verified is True
    assert result.model == "qwen3-30b-a3b-fp8"
    assert rec.requests[0]["url"] == "https://api.idemcore.net/v1/chat/completions"
    assert rec.requests[0]["body"]["temperature"] == 0.0
    assert rec.requests[0]["body"]["model"] == "qwen3-30b-a3b-fp8"
    assert rec.requests[0]["headers"]["authorization"] == f"Bearer {DUMMY_KEY}"

    digest = compute_receipt_sha256(make_receipt())
    assert len(wc.calls) == 1
    call = wc.calls[0]
    assert call.op_name == "idemcore.chat"
    assert call.ended_at is not None
    for meta in (call.attributes, call.summary):
        assert meta["idemcore.receipt.present"] is True
        assert meta["idemcore.receipt.sha256"] == digest
        assert meta["idemcore.receipt.verified"] is True
        assert meta["idemcore.receipt.key_id"] == "idemcore-key-1"
        assert meta["idemcore.temperature"] == 0.0
        assert meta["idemcore.model"] == "qwen3-30b-a3b-fp8"
        assert "idemcore.receipt.reason" not in meta
    assert call.inputs == {"messages": [{"role": "user", "content": "hello"}]}
    assert call.output == "answer: hello"
    assert scores(wc) == [1.0]
    assert wc.feedback[0]["payload"]["idemcore.receipt.verified"] is True
    assert result.score_value == 1.0
    assert result.call_id == call.id
    assert result.trace_id == call.trace_id
    assert len(client.ledger) == 1
    assert client.last_receipt is not None


def test_finish_call_disabled_leaves_call_open() -> None:
    wc = FallbackWeaveClient()
    client = make_client(Recorder(), weave_client=wc, finish_call=False)
    client.chat("open")
    assert wc.calls[0].ended_at is None
    assert wc.calls[0].summary["idemcore.receipt.verified"] is True
    assert scores(wc) == [1.0]


async def test_chat_async_works() -> None:
    rec = Recorder()
    wc = FallbackWeaveClient()
    client = make_client(rec, weave_client=wc)
    result = await client.achat("async hello")
    assert result.content == "answer: async hello"
    assert result.receipt_verified is True
    assert rec.requests[0]["body"]["temperature"] == 0.0
    assert scores(wc) == [1.0]


@pytest.mark.parametrize("model", ["qwen3-30b-a3b-fp8", "qwen3-coder-30b-a3b-fp8", "qwen3-vl-30b-a3b-fp8"])
def test_all_models_supported(model: str) -> None:
    rec = Recorder()
    client = make_client(rec, model=model)
    result = client.chat("m")
    assert rec.requests[0]["body"]["model"] == model
    assert result.model == model


def test_per_call_model_override() -> None:
    rec = Recorder()
    client = make_client(rec)
    client.chat("m", model="qwen3-vl-30b-a3b-fp8")
    assert rec.requests[0]["body"]["model"] == "qwen3-vl-30b-a3b-fp8"
    with pytest.raises(IdemcoreConfigError):
        client.chat("m", model="unknown")


def test_temperature_enforced_even_if_zero_passed() -> None:
    rec = Recorder()
    client = make_client(rec)
    client.chat("z", temperature=0)
    assert rec.requests[0]["body"]["temperature"] == 0.0


def test_custom_base_url() -> None:
    rec = Recorder()
    client = make_client(rec, base_url="https://example.invalid/v1/")
    client.chat("u")
    assert rec.requests[0]["url"] == "https://example.invalid/v1/chat/completions"


def test_header_receipt_extracted() -> None:
    client = make_client(Recorder(header_receipt=True))
    assert client.chat("h").receipt_verified is True


def test_retry_on_503() -> None:
    rec = Recorder(fail_times=1)
    client = make_client(rec)
    assert client.chat("r").receipt_verified is True
    assert len(rec.requests) == 2


async def test_async_retry_on_503() -> None:
    rec = Recorder(fail_times=1)
    client = make_client(rec)
    assert (await client.achat("r")).receipt_verified is True
    assert len(rec.requests) == 2


def test_api_error_raises() -> None:
    client = make_client(Recorder(status=401))
    with pytest.raises(IdemcoreAPIError) as exc:
        client.chat("e")
    assert exc.value.status_code == 401


def test_invalid_json_raises() -> None:
    client = make_client(Recorder(body=b"not json"))
    with pytest.raises(IdemcoreAPIError):
        client.chat("e")


async def test_context_managers() -> None:
    with make_client(Recorder()) as client:
        assert client.chat("c").receipt_verified is True
    async with make_client(Recorder()) as client:
        assert (await client.achat("c")).receipt_verified is True


# ------------------------------------------------------------- failures
def test_missing_receipt_records_zero_score() -> None:
    wc = FallbackWeaveClient()
    client = make_client(Recorder(receipt=None), weave_client=wc)
    result = client.chat("no receipt")
    assert result.receipt_verified is False
    call = wc.calls[0]
    assert call.summary["idemcore.receipt.present"] is False
    assert call.summary["idemcore.receipt.reason"] == "missing_receipt"
    assert call.attributes["idemcore.receipt.reason"] == "missing_receipt"
    assert scores(wc) == [0.0]
    notes = [f for f in wc.feedback if f["feedback_type"] == "wandb.note"]
    assert notes and "missing_receipt" in notes[0]["payload"]["note"]


def test_tampered_receipt_records_reason() -> None:
    bad = make_receipt()
    bad["seq"] = 999
    wc = FallbackWeaveClient()
    client = make_client(Recorder(receipt=bad), weave_client=wc)
    result = client.chat("tampered")
    assert result.receipt_verified is False
    assert wc.calls[0].summary["idemcore.receipt.reason"] == "invalid_signature"
    assert scores(wc) == [0.0]


def test_malformed_receipt_records_zero() -> None:
    wc = FallbackWeaveClient()
    client = make_client(Recorder(receipt={"foo": "bar"}), weave_client=wc)
    result = client.chat("malformed")
    assert result.receipt_verified is False
    assert scores(wc) == [0.0]


def test_wrong_public_key_fails() -> None:
    wc = FallbackWeaveClient()
    other_pub = OTHER_KEY.public_key().public_bytes_raw()
    client = make_client(Recorder(), weave_client=wc, public_key=other_pub)
    result = client.chat("wrong key")
    assert result.receipt_verified is False
    assert scores(wc) == [0.0]


def test_strict_mode_records_then_raises() -> None:
    bad = make_receipt()
    bad["output_sha256"] = "f" * 64
    wc = FallbackWeaveClient()
    client = make_client(Recorder(receipt=bad), weave_client=wc, strict_receipts=True)
    with pytest.raises(IdemcoreReceiptError) as exc:
        client.chat("strict")
    assert exc.value.verification is not None
    assert exc.value.verification.valid is False
    assert wc.calls[0].summary["idemcore.receipt.verified"] is False
    assert "idemcore.receipt.reason" in wc.calls[0].attributes
    assert scores(wc) == [0.0]


async def test_async_strict_missing_receipt_raises() -> None:
    wc = FallbackWeaveClient()
    client = make_client(Recorder(receipt=None), weave_client=wc, strict_receipts=True)
    with pytest.raises(IdemcoreReceiptError):
        await client.achat("strict-async")
    assert scores(wc) == [0.0]
    assert wc.calls[0].summary["idemcore.receipt.present"] is False


def test_strict_mode_passes_on_valid_receipt() -> None:
    client = make_client(Recorder(), strict_receipts=True)
    assert client.chat("ok").receipt_verified is True


def test_strict_on_existing_call_records_then_raises() -> None:
    call = FallbackWeaveCall(op="pipeline")
    client = make_client(Recorder(receipt=None), call=call, strict_receipts=True)
    with pytest.raises(IdemcoreReceiptError):
        client.chat("strict call")
    assert call.summary["idemcore.receipt.reason"] == "missing_receipt"
    assert call.feedback_entries[0]["payload"]["idemcore_receipt_verified"] == 0.0


# -------------------------------------------------------------- payloads
def test_payload_stored_redacted() -> None:
    receipt = make_receipt(api_key="leak-me", internal_compute_node="node-x")
    wc = FallbackWeaveClient()
    client = make_client(Recorder(receipt=receipt), weave_client=wc, attach_receipts=True)
    result = client.chat("payload")
    path = f"receipts/{compute_receipt_sha256(receipt)}.json"
    assert result.payload_path == path
    assert result.attachment_path == path
    call = wc.calls[0]
    assert list(call.payloads) == [path]
    stored = call.payloads[path]
    assert call.summary[path]["content_type"] == "application/json"
    assert call.summary[path]["content"] == stored
    assert "signature" not in stored
    assert "public_key" not in stored
    assert "api_key" not in stored
    assert "internal_compute_node" not in stored
    assert stored["key_id"] == "idemcore-key-1"
    assert list(wc.payloads()) == [f"{call.id}/{path}"]


def test_no_payload_by_default() -> None:
    wc = FallbackWeaveClient()
    client = make_client(Recorder(), weave_client=wc)
    result = client.chat("none")
    assert result.payload_path is None
    assert wc.calls[0].payloads == {}
    assert wc.payloads() == {}


def test_payload_receipt_helper() -> None:
    receipt = make_receipt(authorization="Bearer abc")
    cleaned = payload_receipt(receipt)
    assert "signature" not in cleaned and "public_key" not in cleaned
    assert "authorization" not in cleaned
    assert canonical_payload_path("XYZ") is None
    assert canonical_payload_path(None) is None
    digest = compute_receipt_sha256(receipt)
    assert canonical_payload_path(digest.upper()) == f"receipts/{digest}.json"


# ---------------------------------------------------------- no leakage
def test_no_secret_leakage_into_weave() -> None:
    receipt = make_receipt(
        authorization="Bearer leaked-token",
        api_key=DUMMY_KEY,
        compute_backend="internal-xyz",
    )
    wc = FallbackWeaveClient()
    client = make_client(
        Recorder(receipt=receipt),
        weave_client=wc,
        attach_receipts=True,
        metadata={"api_key": DUMMY_KEY, "Authorization": f"Bearer {DUMMY_KEY}", "note": "ok"},
    )
    client.chat("leak check", metadata={"note2": f"Bearer {DUMMY_KEY}"})
    client.chat("leak check again", metadata={"secret": DUMMY_KEY})
    bad = make_receipt()
    bad["signature"] = base64.b64encode(b"\x00" * 64).decode()
    record_receipt_in_weave(
        wc,
        bad,
        attach_receipt=True,
        inputs={"api_key": DUMMY_KEY},
        outputs={"signature": bad["signature"], "public_key": PUB_B64},
    )
    record_receipt_in_weave(wc, None, attach_receipt=True)
    existing = FallbackWeaveCall(op="manual")
    record_receipt_in_weave(existing, receipt, attach_receipt=True, outputs=receipt)
    record_receipt_in_weave(existing, bad, attach_receipt=True, outputs=receipt)
    record_receipt_in_weave(existing, None, attach_receipt=True)
    target: dict[str, Any] = {}
    record_receipt_in_weave(target, receipt, attach_receipt=True)
    scorer_rows = [
        IdemcoreReceiptScorer().score(output={"idemcore_receipt": receipt}),
        IdemcoreReceiptScorer().score(output=bad),
    ]
    # calls, attributes, summary, inputs, outputs, feedback, scores, and payloads are all covered
    snap = (
        state(wc)
        + json.dumps(existing.to_dict(), default=str, sort_keys=True)
        + json.dumps(target, default=str, sort_keys=True)
        + json.dumps(scorer_rows, default=str, sort_keys=True)
    )
    assert len(wc.calls) == 4
    assert wc.feedback and wc.payloads()
    assert existing.feedback_entries and existing.payloads
    assert all(c.attributes and c.summary for c in wc.calls)
    assert DUMMY_KEY not in snap
    assert "Bearer leaked-token" not in snap
    assert "internal-xyz" not in snap
    assert receipt["signature"] not in snap
    assert PUB_B64 not in snap
    assert bad["signature"] not in snap
    assert "leak-me" not in snap


def test_sanitize_metadata() -> None:
    cleaned = sanitize_metadata(
        {
            "api_key": "x",
            "nested": {"Authorization": "y", "keep": "Bearer tok-123"},
            "signature": "s",
            "list": [{"secret": 1, "ok": 2}],
        }
    )
    assert "api_key" not in cleaned
    assert "signature" not in cleaned
    assert "Authorization" not in cleaned["nested"]
    assert cleaned["nested"]["keep"] == "[redacted]"
    assert cleaned["list"] == [{"ok": 2}]


# --------------------------------------------------------------- ledger
def test_jsonl_receipt_log(tmp_path: Any) -> None:
    path = tmp_path / "logs" / "receipts.jsonl"
    client = make_client(Recorder(), receipt_log_path=path)
    client.chat("a")
    client.chat("b")
    lines = path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    row = json.loads(lines[0])
    assert row["receipt_sha256"] == compute_receipt_sha256(make_receipt())
    assert row["response_id"] == "chatcmpl-1"


def test_ledger_thread_safe() -> None:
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
    ledger.clear_receipts()
    assert len(ledger) == 0


def test_ledger_returns_copies() -> None:
    ledger = ReceiptLedger()
    ledger.record(make_receipt())
    got = ledger.last_receipt
    assert got is not None
    got["seq"] = -1
    assert ledger.last_receipt is not None
    assert ledger.last_receipt["seq"] == 1
    entry = ledger.last_receipt_entry
    assert entry is not None and entry.receipt_sha256
    assert len(ledger.receipts) == 1 and len(ledger.receipt_entries) == 1


def test_concurrent_chats_record_all_calls() -> None:
    wc = FallbackWeaveClient()
    client = make_client(Recorder(), weave_client=wc)
    threads = [threading.Thread(target=client.chat, args=(f"m{i}",)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(wc.calls) == 8
    assert scores(wc) == [1.0] * 8
    assert len(client.ledger) == 8


def test_shared_ledger() -> None:
    ledger = ReceiptLedger()
    client = make_client(Recorder(), ledger=ledger)
    client.chat("s")
    assert len(ledger) == 1
    assert client.receipts == ledger.receipts
    assert client.receipt_entries and client.last_receipt_entry
    client.clear_receipts()
    assert len(ledger) == 0


def test_verify_receipt_cases() -> None:
    receipt = make_receipt()
    assert verify_receipt(receipt).valid is True
    assert verify_receipt(None).reason == "missing_receipt"
    assert verify_receipt({"a": 1}).reason == "missing_signature"
    bad = dict(receipt, seq=5)
    assert verify_receipt(bad).reason == "invalid_signature"
    assert verify_receipt(receipt, expected_sha256="0" * 64).reason == "sha256_mismatch"
    assert verify_receipt(dict(receipt, signature="zzz")).reason == "invalid_signature_encoding"


def test_verify_receipt_with_supplied_key() -> None:
    receipt = make_receipt()
    assert verify_receipt(receipt, public_key=PUB_B64).valid is True
    unsigned = {k: v for k, v in receipt.items() if k != "public_key"}
    resigned = KEY.sign(canonical_receipt_bytes(unsigned))
    stripped = {**unsigned, "signature": base64.b64encode(resigned).decode()}
    assert verify_receipt(stripped).reason == "missing_public_key"
    assert verify_receipt(stripped, public_key=KEY.public_key()).valid is True


# ------------------------------------------------------------- fallback
def test_fallback_client_lifecycle() -> None:
    wc = FallbackWeaveClient(project="proj")
    call = wc.create_call("op", {"a": 1}, attributes={"k": "v"})
    assert call.attributes == {"k": "v"}
    assert call.inputs == {"a": 1}
    call.feedback.add("custom", payload={"x": 1})
    call.feedback.add_note("hello")
    assert len(list(call.feedback)) == 2
    wc.finish_call(call, {"out": 1})
    assert call.output == {"out": 1}
    assert call.ended_at is not None
    assert wc.get_call(call.id) is call
    assert wc.get_call("missing") is None
    assert wc.calls == [call]
    assert wc.to_dict()["project"] == "proj"
    child = wc.create_call("child", {}, parent=call)
    assert child.parent_id == call.id
    assert child.trace_id == call.trace_id


def test_classify_target() -> None:
    assert classify_target(None) is None
    assert classify_target({}) == "dict"
    assert classify_target(FallbackWeaveClient()) == "client"
    assert classify_target(FallbackWeaveCall()) == "call"
    assert classify_target(object()) is None


def test_existing_call_target_updates_summary() -> None:
    call = FallbackWeaveCall(op="pipeline", attributes={"user": "a"})
    out = record_receipt_in_weave(call, make_receipt(), attach_receipt=True, outputs="done")
    assert out.target_kind == "call"
    assert out.recorded is True
    assert out.call_id == call.id
    assert call.summary["idemcore.receipt.verified"] is True
    assert call.attributes["user"] == "a"
    assert call.attributes["idemcore.receipt.verified"] is True
    assert out.payload_written is True
    assert call.output == "done"
    assert call.feedback_entries[0]["payload"]["idemcore_receipt_verified"] == 1.0


def test_dict_target_recording() -> None:
    target: dict[str, Any] = {}
    out = record_receipt_in_weave(target, make_receipt(), attach_receipt=True)
    assert out.recorded and out.feedback_recorded and out.payload_written
    assert target["calls"][0]["summary"]["idemcore.receipt.verified"] is True
    assert target["feedback"][0]["payload"]["idemcore_receipt_verified"] == 1.0


def test_none_target_verifies_without_recording() -> None:
    out = record_receipt_in_weave(None, make_receipt())
    assert out.valid is True
    assert out.recorded is False


def test_verify_disabled_records_unverified() -> None:
    wc = FallbackWeaveClient()
    out = record_receipt_in_weave(wc, make_receipt(), verify=False)
    assert out.reason == "not_verified"
    assert out.score_value is None
    assert wc.calls[0].summary["idemcore.receipt.verified"] is False
    assert wc.feedback == []


def test_precomputed_verification_used() -> None:
    wc = FallbackWeaveClient()
    ver = verify_receipt(None)
    out = record_receipt_in_weave(wc, make_receipt(), verification=ver)
    assert out.valid is False
    assert wc.calls[0].summary["idemcore.receipt.reason"] == "missing_receipt"


class MinimalFeedback:
    def __init__(self) -> None:
        self.added: list[Any] = []

    def add(self, feedback_type: str, payload: dict[str, Any] | None = None) -> str:
        self.added.append((feedback_type, payload))
        return "fb"


class MinimalCall:
    def __init__(self) -> None:
        self.id = "call-min"
        self.summary: dict[str, Any] = {}
        self.feedback = MinimalFeedback()


class MinimalClient:
    def __init__(self) -> None:
        self.calls: list[MinimalCall] = []
        self.finished: list[Any] = []

    def create_call(self, op: Any, inputs: Any) -> MinimalCall:
        call = MinimalCall()
        call.inputs = inputs
        self.calls.append(call)
        return call

    def finish_call(self, call: Any, output: Any = None) -> None:
        call.output = output
        self.finished.append(call)


def test_duck_typed_minimal_client() -> None:
    duck = MinimalClient()
    out = record_receipt_in_weave(duck, make_receipt(), outputs="o")
    assert out.recorded is True
    call = duck.calls[0]
    assert call.summary["idemcore.receipt.verified"] is True
    assert duck.finished == [call]
    assert call.output == "o"
    assert call.feedback.added[0][1]["idemcore_receipt_verified"] == 1.0


class Broken:
    def create_call(self, *args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("nope")


def test_failing_target_never_breaks_chat() -> None:
    client = make_client(Recorder(), weave_client=Broken())
    assert client.chat("b").receipt_verified is True


class ExplodingFeedbackCall:
    id = "x"

    @property
    def feedback(self) -> Any:
        raise ValueError("no id")

    summary: dict[str, Any] | None = None


def test_call_without_feedback_still_records_summary() -> None:
    call = ExplodingFeedbackCall()
    call.summary = {}
    out = record_receipt_in_weave(call, make_receipt())
    assert out.recorded is True
    assert out.feedback_recorded is False
    assert call.summary["idemcore.receipt.verified"] is True


# --------------------------------------------------------------- scorer
def test_scorer_verified_output_dict() -> None:
    scorer = IdemcoreReceiptScorer()
    row = scorer.score(output={"output": "a", "idemcore_receipt": make_receipt()})
    assert row["idemcore_receipt_verified"] == 1.0
    assert row["idemcore.receipt.verified"] is True
    assert row["idemcore.receipt.key_id"] == "idemcore-key-1"
    assert "idemcore.receipt.reason" not in row


def test_scorer_missing_and_tampered() -> None:
    scorer = IdemcoreReceiptScorer()
    missing = scorer.score(output="plain text")
    assert missing["idemcore_receipt_verified"] == 0.0
    assert missing["idemcore.receipt.reason"] == "missing_receipt"
    bad = make_receipt()
    bad["seq"] = 7
    tampered = scorer(output={"receipt": bad})
    assert tampered["idemcore_receipt_verified"] == 0.0
    assert tampered["idemcore.receipt.reason"] == "invalid_signature"
    malformed = scorer.score(output={"receipt": {"x": 1}})
    assert malformed["idemcore_receipt_verified"] == 0.0


def test_scorer_receipt_mapping_and_kwargs_and_model_output() -> None:
    scorer = IdemcoreReceiptScorer()
    assert scorer.score(output=make_receipt())["idemcore_receipt_verified"] == 1.0
    assert scorer.score(output="x", receipt=make_receipt())["idemcore_receipt_verified"] == 1.0
    assert (
        scorer.score(model_output={"receipt": make_receipt()})["idemcore_receipt_verified"] == 1.0
    )
    nested = {"idemcore": {"receipt": make_receipt()}}
    assert scorer.score(output=nested)["idemcore_receipt_verified"] == 1.0
    custom = IdemcoreReceiptScorer(receipt_key="signed")
    assert custom.score(output={"signed": make_receipt()})["idemcore_receipt_verified"] == 1.0


def test_scorer_result_object() -> None:
    client = make_client(Recorder())
    result = client.chat("obj")
    assert IdemcoreReceiptScorer().score(output=result)["idemcore_receipt_verified"] == 1.0


def test_scorer_expected_sha_mismatch() -> None:
    row = IdemcoreReceiptScorer().score(output=make_receipt(), receipt_sha256="0" * 64)
    assert row["idemcore_receipt_verified"] == 0.0
    assert row["idemcore.receipt.reason"] == "sha256_mismatch"


def test_scorer_public_key() -> None:
    other = OTHER_KEY.public_key().public_bytes_raw()
    row = IdemcoreReceiptScorer(public_key=other).score(output=make_receipt())
    assert row["idemcore_receipt_verified"] == 0.0


def test_scorer_summarize() -> None:
    scorer = IdemcoreReceiptScorer()
    rows = [
        scorer.score(output=make_receipt()),
        scorer.score(output=None),
        scorer.score(output=make_receipt()),
        scorer.score(output=make_receipt()),
    ]
    summary = IdemcoreReceiptScorer.summarize(rows)
    assert summary["idemcore_receipt_verified"]["verified"] == 3
    assert summary["idemcore_receipt_verified"]["total"] == 4
    assert summary["idemcore_receipt_verified"]["mean"] == 0.75
    assert IdemcoreReceiptScorer.summarize([])["idemcore_receipt_verified"]["mean"] == 0.0
    assert IdemcoreReceiptScorer.summarize(None)["idemcore_receipt_verified"]["total"] == 0


# ------------------------------------------------------------- real SDK
requires_sdk = pytest.mark.skipif(
    importlib.util.find_spec("weave") is None, reason="weave SDK not installed"
)


@requires_sdk
def test_real_weave_client_offline(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    from weave.trace import feedback as weave_feedback
    from weave.trace.context import weave_client_context
    from weave.trace.weave_client import WeaveClient
    from weave.trace_server_bindings.remote_http_trace_server import RemoteHTTPTraceServer

    monkeypatch.setenv("WEAVE_DIR", str(tmp_path / "weave"))
    ends: list[Any] = []
    feedback: list[dict[str, Any]] = []
    server = RemoteHTTPTraceServer("https://example.invalid")
    server.call_end = lambda req: ends.append(req) or {}

    def fake_add(
        self: Any,
        feedback_type: str,
        payload: dict[str, Any],
        creator: str | None,
        annotation_ref: str | None = None,
    ) -> str:
        feedback.append({"ref": self.weave_ref, "type": feedback_type, "payload": dict(payload)})
        return f"fb-{len(feedback)}"

    monkeypatch.setattr(weave_feedback.RefFeedbackQuery, "_add", fake_add)

    wc = WeaveClient("entity", "project", server, ensure_project_exists=False)
    weave_client_context.set_weave_client_global(wc)
    created: list[Any] = []
    original_create = wc.create_call

    def tracking_create(*args: Any, **kwargs: Any) -> Any:
        call = original_create(*args, **kwargs)
        created.append(call)
        return call

    monkeypatch.setattr(wc, "create_call", tracking_create)
    try:
        receipt = make_receipt(api_key=DUMMY_KEY)
        client = make_client(Recorder(receipt=receipt), weave_client=wc, attach_receipts=True)
        result = client.chat("real client")
        assert result.receipt_verified is True
        assert result.call_id is not None
        call = created[-1]
        assert call.id == result.call_id
        digest = compute_receipt_sha256(receipt)
        assert call.attributes["idemcore.receipt.sha256"] == digest
        assert call.summary["idemcore.receipt.verified"] is True
        assert call.summary["idemcore_receipt_verified"] == 1.0
        path = f"receipts/{digest}.json"
        assert result.payload_path == path
        assert "signature" not in call.summary[path]["content"]
        assert "public_key" not in call.summary[path]["content"]

        bad = make_receipt()
        bad["seq"] = 42
        out = record_receipt_in_weave(wc, bad)
        assert out.reason == "invalid_signature"
        assert out.recorded is True
        assert out.feedback_recorded is True
        assert created[-1].summary["idemcore.receipt.reason"] == "invalid_signature"
        assert created[-1].summary["idemcore_receipt_verified"] == 0.0

        existing = original_create("pipeline", {"q": 1}, use_stack=False)
        out2 = record_receipt_in_weave(existing, receipt, attach_receipt=True)
        assert out2.call_id == existing.id
        assert existing.summary["idemcore.receipt.verified"] is True
        wc.finish_call(existing, "done")
        wc.flush()
    finally:
        weave_client_context.set_weave_client_global(None)

    import time

    time.sleep(1.0)
    dumped = json.dumps([ends, feedback], default=str)
    assert len(ends) == 3
    assert "idemcore_receipt_verified" in dumped
    assert "invalid_signature" in dumped
    assert "idemcore.receipt.sha256" in dumped
    assert receipt["signature"] not in dumped
    assert PUB_B64 not in dumped
    assert DUMMY_KEY not in dumped
    types = [f["type"] for f in feedback]
    assert types.count("idemcore.receipt") == 3
    assert [
        f["payload"]["idemcore_receipt_verified"]
        for f in feedback
        if f["type"] == "idemcore.receipt"
    ] == [
        1.0,
        0.0,
        1.0,
    ]


@requires_sdk
def test_real_weave_evaluation_with_scorer(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    import asyncio

    import weave

    monkeypatch.setenv("WEAVE_DIR", str(tmp_path / "weave"))
    from weave.trace.context import weave_client_context
    from weave.trace.weave_client import WeaveClient
    from weave.trace_server_bindings.remote_http_trace_server import RemoteHTTPTraceServer

    server = RemoteHTTPTraceServer("https://example.invalid")
    server.call_end = lambda req: {}
    wc = WeaveClient("entity", "project", server, ensure_project_exists=False)
    weave_client_context.set_weave_client_global(wc)
    try:
        bad = make_receipt()
        bad["seq"] = 9
        rows = [{"item": make_receipt()}, {"item": bad}]
        evaluation = weave.Evaluation(dataset=rows, scorers=[IdemcoreReceiptScorer().score])
        summary = asyncio.run(evaluation.evaluate(weave.op()(lambda item: {"receipt": item})))
    finally:
        weave_client_context.set_weave_client_global(None)
    dumped = json.dumps(summary, default=str)
    assert "idemcore_receipt_verified" in dumped
