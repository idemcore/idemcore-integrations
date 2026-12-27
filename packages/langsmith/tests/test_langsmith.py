"""Mocked unit tests for idemcore-langsmith (offline; SDK tests skipped without langsmith)."""

from __future__ import annotations

import base64
import importlib.util
import json
import threading
from typing import Any, ClassVar

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

import idemcore_langsmith as il
from idemcore_langsmith import (
    FallbackLangsmithClient,
    FallbackRunTree,
    IdemcoreAPIError,
    IdemcoreConfigError,
    IdemcoreLangsmithClient,
    IdemcoreReceiptError,
    ReceiptLedger,
    artifact_receipt,
    canonical_artifact_path,
    compute_receipt_sha256,
    record_receipt_in_langsmith,
    sanitize_metadata,
    verify_receipt,
)
from idemcore_langsmith._langsmith import LANGSMITH_AVAILABLE
from idemcore_langsmith.receipts import canonical_receipt_bytes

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


def make_client(recorder: Any, **kwargs: Any) -> IdemcoreLangsmithClient:
    kwargs.setdefault("api_key", DUMMY_KEY)
    kwargs.setdefault("max_retries", 2)
    if "http_client" not in kwargs and "async_http_client" not in kwargs:
        kwargs.setdefault("http_client", httpx.Client(transport=httpx.MockTransport(recorder)))
        kwargs.setdefault(
            "async_http_client", httpx.AsyncClient(transport=httpx.MockTransport(recorder))
        )
    if "langsmith_client" not in kwargs and "run" not in kwargs:
        kwargs.setdefault("langsmith_client", FallbackLangsmithClient())
    return IdemcoreLangsmithClient(**kwargs)


def state(ls: FallbackLangsmithClient) -> str:
    return json.dumps(ls.to_dict(), default=str, sort_keys=True)


def metas(ls: FallbackLangsmithClient) -> list[dict[str, Any]]:
    out = []
    for run in ls.runs:
        extra = run.get("extra") or {}
        if isinstance(extra.get("metadata"), dict):
            out.append(extra["metadata"])
    return out


def scores(ls: FallbackLangsmithClient) -> list[float]:
    return [f["score"] for f in ls.feedback if f["key"] == "idemcore_receipt_verified"]


# ------------------------------------------------------------------ package
def test_version_and_exports() -> None:
    assert il.__version__ == "0.1.0"
    assert il.DEFAULT_BASE_URL == "https://api.idemcore.net/v1"
    assert il.DEFAULT_MODEL == "qwen3-30b-a3b-fp8"
    assert il.SUPPORTED_MODELS == (
        "qwen3-30b-a3b-fp8",
        "qwen3-coder-30b-a3b-fp8",
        "qwen3-vl-30b-a3b-fp8",
    )
    assert isinstance(LANGSMITH_AVAILABLE, bool)


# ------------------------------------------------------------------ config
def test_api_key_required(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("IDEMCORE_API_KEY", raising=False)
    with pytest.raises(IdemcoreConfigError):
        IdemcoreLangsmithClient()


def test_api_key_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("IDEMCORE_API_KEY", "env-key")
    client = IdemcoreLangsmithClient()
    assert client._headers()["Authorization"] == "Bearer env-key"


def test_unsupported_model_rejected() -> None:
    with pytest.raises(IdemcoreConfigError):
        IdemcoreLangsmithClient(api_key=DUMMY_KEY, model="not-a-model")


def test_temperature_nonzero_rejected() -> None:
    client = IdemcoreLangsmithClient(api_key=DUMMY_KEY)
    with pytest.raises(IdemcoreConfigError):
        client.build_payload("hi", temperature=0.7)
    with pytest.raises(IdemcoreConfigError):
        client.build_payload("hi", extra_body={"temperature": 1.0})


def test_default_target_is_fallback() -> None:
    client = IdemcoreLangsmithClient(api_key=DUMMY_KEY)
    assert isinstance(client.langsmith_target, FallbackLangsmithClient)


# ------------------------------------------------------------------ chat
def test_chat_sync_records_metadata_and_feedback() -> None:
    rec = Recorder()
    ls = FallbackLangsmithClient(project_name="p")
    client = make_client(rec, langsmith_client=ls)
    result = client.chat("hello")

    assert result.content == "answer: hello"
    assert result.receipt_verified is True
    assert result.model == "qwen3-30b-a3b-fp8"
    assert rec.requests[0]["url"] == "https://api.idemcore.net/v1/chat/completions"
    assert rec.requests[0]["body"]["temperature"] == 0.0
    assert rec.requests[0]["body"]["model"] == "qwen3-30b-a3b-fp8"
    assert rec.requests[0]["headers"]["authorization"] == f"Bearer {DUMMY_KEY}"

    digest = compute_receipt_sha256(make_receipt())
    assert len(ls.runs) == 1
    run = ls.runs[0]
    assert run["name"] == "idemcore.chat"
    assert run["run_type"] == "llm"
    assert run["project_name"] == "p"
    assert run["end_time"] is not None
    meta = ls.run_metadata(run["id"])
    assert meta["idemcore.receipt.present"] is True
    assert meta["idemcore.receipt.sha256"] == digest
    assert meta["idemcore.receipt.verified"] is True
    assert meta["idemcore.receipt.key_id"] == "idemcore-key-1"
    assert meta["idemcore.temperature"] == 0.0
    assert meta["idemcore.model"] == "qwen3-30b-a3b-fp8"
    assert "idemcore.receipt.reason" not in meta
    assert run["inputs"] == {"messages": [{"role": "user", "content": "hello"}]}
    assert run["outputs"] == {"output": "answer: hello"}
    assert scores(ls) == [1.0]
    assert ls.feedback[0]["run_id"] == run["id"]
    assert ls.feedback[0]["comment"] is None
    assert result.score_value == 1.0
    assert result.run_id == run["id"]
    assert len(client.ledger) == 1
    assert client.last_receipt is not None


async def test_chat_async_works() -> None:
    rec = Recorder()
    ls = FallbackLangsmithClient()
    client = make_client(rec, langsmith_client=ls)
    result = await client.achat([{"role": "user", "content": "async hi"}], stop=["\n"])
    assert result.content == "answer: async hi"
    assert result.receipt_verified is True
    assert rec.requests[0]["body"]["stop"] == ["\n"]
    assert scores(ls) == [1.0]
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


def test_context_managers() -> None:
    rec = Recorder()
    with make_client(rec) as client:
        assert client.chat("c").receipt_verified is True


# ------------------------------------------------------------- failures
def test_missing_receipt_records_zero_score() -> None:
    rec = Recorder(receipt=None)
    ls = FallbackLangsmithClient()
    client = make_client(rec, langsmith_client=ls)
    result = client.chat("no receipt")
    assert result.receipt_verified is False
    meta = metas(ls)[0]
    assert meta["idemcore.receipt.present"] is False
    assert meta["idemcore.receipt.reason"] == "missing_receipt"
    assert scores(ls) == [0.0]
    assert "missing_receipt" in ls.feedback[0]["comment"]


def test_tampered_receipt_records_reason() -> None:
    bad = make_receipt()
    bad["seq"] = 999
    rec = Recorder(receipt=bad)
    ls = FallbackLangsmithClient()
    client = make_client(rec, langsmith_client=ls)
    result = client.chat("tampered")
    assert result.receipt_verified is False
    assert metas(ls)[0]["idemcore.receipt.reason"] == "invalid_signature"
    assert scores(ls) == [0.0]


def test_malformed_receipt_records_zero() -> None:
    rec = Recorder(receipt={"foo": "bar"})
    ls = FallbackLangsmithClient()
    client = make_client(rec, langsmith_client=ls)
    result = client.chat("malformed")
    assert result.receipt_verified is False
    assert scores(ls) == [0.0]


def test_wrong_public_key_fails() -> None:
    rec = Recorder()
    ls = FallbackLangsmithClient()
    other_pub = OTHER_KEY.public_key().public_bytes_raw()
    client = make_client(rec, langsmith_client=ls, public_key=other_pub)
    result = client.chat("wrong key")
    assert result.receipt_verified is False
    assert scores(ls) == [0.0]


def test_strict_mode_records_then_raises() -> None:
    bad = make_receipt()
    bad["output_sha256"] = "f" * 64
    rec = Recorder(receipt=bad)
    ls = FallbackLangsmithClient()
    client = make_client(rec, langsmith_client=ls, strict_receipts=True)
    with pytest.raises(IdemcoreReceiptError) as exc:
        client.chat("strict")
    assert exc.value.verification is not None
    assert exc.value.verification.valid is False
    assert metas(ls)[0]["idemcore.receipt.verified"] is False
    assert "idemcore.receipt.reason" in metas(ls)[0]
    assert scores(ls) == [0.0]


async def test_async_strict_missing_receipt_raises() -> None:
    rec = Recorder(receipt=None)
    ls = FallbackLangsmithClient()
    client = make_client(rec, langsmith_client=ls, strict_receipts=True)
    with pytest.raises(IdemcoreReceiptError):
        await client.achat("strict-async")
    assert scores(ls) == [0.0]
    assert metas(ls)[0]["idemcore.receipt.present"] is False


def test_strict_mode_passes_on_valid_receipt() -> None:
    rec = Recorder()
    client = make_client(rec, strict_receipts=True)
    assert client.chat("ok").receipt_verified is True


# -------------------------------------------------------------- attachments
def test_attachment_logged_redacted() -> None:
    receipt = make_receipt(api_key="leak-me", internal_compute_node="node-x")
    rec = Recorder(receipt=receipt)
    ls = FallbackLangsmithClient()
    client = make_client(rec, langsmith_client=ls, attach_receipts=True)
    result = client.chat("attachment")
    assert result.attachment_path is not None
    assert result.attachment_path.startswith("receipts/")
    assert result.attachment_path.endswith(".json")
    atts = ls.attachments(result.run_id)
    assert list(atts) == [result.attachment_path]
    stored = json.loads(atts[result.attachment_path]["data"])
    assert atts[result.attachment_path]["content_type"] == "application/json"
    assert "signature" not in stored
    assert "public_key" not in stored
    assert "api_key" not in stored
    assert "internal_compute_node" not in stored
    assert stored["key_id"] == "idemcore-key-1"
    assert result.attachment_path == f"receipts/{compute_receipt_sha256(receipt)}.json"


def test_no_attachment_by_default() -> None:
    rec = Recorder()
    ls = FallbackLangsmithClient()
    client = make_client(rec, langsmith_client=ls)
    result = client.chat("no attachment")
    assert result.attachment_path is None
    assert ls.attachments() == {}


def test_artifact_receipt_helper() -> None:
    cleaned = artifact_receipt(make_receipt(secret="s"))
    assert "signature" not in cleaned
    assert "public_key" not in cleaned
    assert "secret" not in cleaned
    assert canonical_artifact_path("XYZ") is None
    assert canonical_artifact_path("a" * 64) == f"receipts/{'a' * 64}.json"


# ---------------------------------------------------------------- leakage
def test_no_secret_leakage_into_langsmith() -> None:
    receipt = make_receipt(
        authorization="Bearer leaked-token",
        api_key=DUMMY_KEY,
        compute_backend="internal-xyz",
    )
    rec = Recorder(receipt=receipt)
    ls = FallbackLangsmithClient()
    client = make_client(
        rec,
        langsmith_client=ls,
        attach_receipts=True,
        metadata={"api_key": DUMMY_KEY, "Authorization": f"Bearer {DUMMY_KEY}", "note": "ok"},
    )
    client.chat("leak check", metadata={"note2": f"Bearer {DUMMY_KEY}"})
    bad = make_receipt()
    bad["signature"] = base64.b64encode(b"\x00" * 64).decode()
    record_receipt_in_langsmith(
        ls,
        bad,
        attach_receipt=True,
        inputs={"api_key": DUMMY_KEY},
        outputs={"signature": bad["signature"], "public_key": PUB_B64},
    )
    record_receipt_in_langsmith(ls, receipt, attach_receipt=True)
    tree = FallbackRunTree()
    record_receipt_in_langsmith(tree, receipt, attach_receipt=True, outputs=receipt)
    snap = state(ls) + json.dumps(tree.to_dict(), default=str, sort_keys=True)
    # runs, extra.metadata, inputs, outputs, feedback, and attachments are all covered
    assert ls.runs and ls.feedback and ls.attachments()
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


def test_concurrent_chats_record_all_runs() -> None:
    rec = Recorder()
    ls = FallbackLangsmithClient()
    client = make_client(rec, langsmith_client=ls)
    threads = [threading.Thread(target=client.chat, args=(f"m{i}",)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(ls.runs) == 8
    assert scores(ls) == [1.0] * 8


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
    ls = FallbackLangsmithClient(project_name="proj")
    rid = ls.create_run("r", {"q": 1}, "llm", extra={"metadata": {"a": 1}})
    ls.update_run(rid, outputs={"o": 2}, extra={"metadata": {"b": 2}})
    fb = ls.create_feedback(rid, "k", score=0.5, comment="c")
    ls.flush()
    assert ls.flush_count == 1
    assert ls.run_metadata(rid) == {"a": 1, "b": 2}
    assert ls.get_run(rid)["outputs"] == {"o": 2}
    assert fb["run_id"] == rid
    assert ls.feedback_for(rid)[0]["score"] == 0.5
    assert ls.get_run("missing") is None
    ls.update_run("late", outputs={"x": 1})
    assert ls.get_run("late") is not None
    ls.clear()
    assert ls.runs == [] and ls.feedback == []
    assert "FallbackLangsmithClient" in repr(ls)


def test_fallback_run_tree() -> None:
    tree = FallbackRunTree(inputs={})
    out = record_receipt_in_langsmith(tree, make_receipt(), attach_receipt=True)
    assert out.valid is True
    assert out.run is tree
    assert out.run_id == tree.id
    assert tree.metadata["idemcore.receipt.verified"] is True
    assert tree.feedback[0]["score"] == 1.0
    assert tree.end_time is not None
    assert out.attachment_path in tree.attachments


def test_run_tree_target_on_client() -> None:
    tree = FallbackRunTree()
    rec = Recorder(receipt=None)
    client = make_client(rec, run=tree, strict_receipts=True)
    with pytest.raises(IdemcoreReceiptError):
        client.chat("tree")
    assert tree.metadata["idemcore.receipt.reason"] == "missing_receipt"
    assert tree.feedback[0]["score"] == 0.0


def test_existing_run_id_updated() -> None:
    ls = FallbackLangsmithClient()
    rid = ls.create_run("existing", {"q": "x"}, "llm")
    out = record_receipt_in_langsmith(ls, make_receipt(), run_id=rid)
    assert out.run_id == rid
    assert len(ls.runs) == 1
    assert ls.run_metadata(rid)["idemcore.receipt.verified"] is True
    assert ls.feedback_for(rid)[0]["score"] == 1.0


def test_dict_target_recording() -> None:
    target: dict[str, Any] = {}
    out = record_receipt_in_langsmith(target, make_receipt())
    assert out.valid is True
    assert target["runs"][0]["extra"]["metadata"]["idemcore.receipt.present"] is True
    assert target["feedback"][0]["score"] == 1.0


def test_none_target_verifies_without_recording() -> None:
    out = record_receipt_in_langsmith(None, make_receipt())
    assert out.valid is True
    assert out.run_recorded is False


class MinimalClient:
    """Duck-typed client that rejects newer create_run keyword arguments."""

    def __init__(self) -> None:
        self.created: list[dict[str, Any]] = []
        self.updated: list[dict[str, Any]] = []
        self.feedback: list[dict[str, Any]] = []

    def create_run(self, name: str, inputs: Any, run_type: str, extra: Any = None) -> None:
        self.created.append({"name": name, "inputs": inputs, "extra": extra})

    def update_run(self, run_id: Any, **kwargs: Any) -> None:
        self.updated.append({"run_id": run_id, **kwargs})

    def create_feedback(self, run_id: Any, key: str, **kwargs: Any) -> None:
        self.feedback.append({"run_id": run_id, "key": key, **kwargs})


def test_duck_typed_minimal_client() -> None:
    duck = MinimalClient()
    out = record_receipt_in_langsmith(duck, make_receipt(), attach_receipt=True)
    assert duck.created[0]["extra"]["metadata"]["idemcore.receipt.verified"] is True
    assert out.feedback_recorded is True
    assert duck.feedback[0]["score"] == 1.0


class Broken:
    def create_run(self, *a: Any, **k: Any) -> None:
        raise RuntimeError("broken")

    def update_run(self, *a: Any, **k: Any) -> None:
        raise RuntimeError("broken")

    def create_feedback(self, *a: Any, **k: Any) -> None:
        raise RuntimeError("broken")


def test_failing_target_never_breaks_chat() -> None:
    client = make_client(Recorder(), langsmith_client=Broken())
    assert client.chat("broken").receipt_verified is True


def test_verify_disabled_records_unverified() -> None:
    ls = FallbackLangsmithClient()
    out = record_receipt_in_langsmith(ls, make_receipt(), verify=False)
    assert out.metadata["idemcore.receipt.verified"] is False
    assert ls.feedback == []


# ---------------------------------------------------------- optional real SDK
requires_sdk = pytest.mark.skipif(
    importlib.util.find_spec("langsmith") is None, reason="langsmith SDK not installed"
)


class _FakeResponse:
    status_code = 200
    headers: ClassVar[dict[str, str]] = {}
    text = "{}"
    content = b"{}"

    def json(self) -> dict[str, Any]:
        return {}

    def raise_for_status(self) -> None:
        return None


class _FakeSession:
    """requests.Session stand-in that records calls without any network access."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str, Any]] = []
        self.headers: dict[str, str] = {}

    def request(self, method: str, url: str, **kwargs: Any) -> _FakeResponse:
        self.calls.append((method, url, kwargs.get("json") or kwargs.get("data")))
        return _FakeResponse()

    def __getattr__(self, name: str) -> Any:
        if name in ("get", "post", "patch", "put", "delete"):

            def call(url: str, **kwargs: Any) -> _FakeResponse:
                return self.request(name.upper(), url, **kwargs)

            return call
        raise AttributeError(name)

    def mount(self, *a: Any, **k: Any) -> None:
        return None

    def close(self) -> None:
        return None


@requires_sdk
def test_real_langsmith_client_offline(monkeypatch: pytest.MonkeyPatch) -> None:
    from langsmith import Client

    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    session = _FakeSession()
    ls = Client(
        api_url="https://example.invalid",
        api_key="lsv2-test-not-a-real-key",
        session=session,  # type: ignore[arg-type]
        auto_batch_tracing=False,
    )
    receipt = make_receipt(api_key=DUMMY_KEY)
    client = make_client(Recorder(receipt=receipt), langsmith_client=ls, attach_receipts=True)
    result = client.chat("real client")
    assert result.receipt_verified is True
    assert result.run_id is not None
    bad = make_receipt()
    bad["seq"] = 42
    out = record_receipt_in_langsmith(ls, bad, attach_receipt=True)
    assert out.reason == "invalid_signature"
    assert out.run_recorded is True
    ls.flush()
    dumped = json.dumps(session.calls, default=str)
    assert "idemcore_receipt_verified" in dumped
    assert "invalid_signature" in dumped
    assert receipt["signature"] not in dumped
    assert PUB_B64 not in dumped
    assert DUMMY_KEY not in dumped


@requires_sdk
def test_real_runtree_offline(monkeypatch: pytest.MonkeyPatch) -> None:
    from langsmith import Client
    from langsmith.run_trees import RunTree

    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    session = _FakeSession()
    ls = Client(
        api_url="https://example.invalid",
        api_key="lsv2-test-not-a-real-key",
        session=session,  # type: ignore[arg-type]
        auto_batch_tracing=False,
    )
    tree = RunTree(name="idemcore.chat", run_type="llm", inputs={}, client=ls)
    receipt = make_receipt()
    client = make_client(Recorder(receipt=receipt), run=tree, attach_receipts=True)
    result = client.chat("real tree")
    assert result.receipt_verified is True
    meta = tree.extra["metadata"]
    assert meta["idemcore.receipt.verified"] is True
    assert meta["idemcore.receipt.sha256"] == compute_receipt_sha256(receipt)
    assert tree.end_time is not None
    assert f"receipts/{compute_receipt_sha256(receipt)}.json" in tree.attachments
    assert result.run_id == str(tree.id)
    dumped = json.dumps(session.calls, default=str) + json.dumps(tree.attachments, default=str)
    assert receipt["signature"] not in dumped
    assert PUB_B64 not in dumped
