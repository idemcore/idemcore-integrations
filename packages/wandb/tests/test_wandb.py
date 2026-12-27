"""Mocked unit tests for idemcore-wandb (offline, without the wandb package)."""

from __future__ import annotations

import base64
import importlib.util
import json
import threading
from typing import Any

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

import idemcore_wandb as iw
from idemcore_wandb import (
    FallbackTable,
    FallbackWandbClient,
    IdemcoreAPIError,
    IdemcoreConfigError,
    IdemcoreReceiptError,
    IdemcoreWandbClient,
    ReceiptLedger,
    artifact_receipt,
    canonical_artifact_path,
    compute_receipt_sha256,
    record_receipt_in_wandb,
    sanitize_metadata,
    verify_receipt,
)
from idemcore_wandb._wandb import WANDB_AVAILABLE
from idemcore_wandb.receipts import canonical_receipt_bytes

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


def make_client(recorder: Any, **kwargs: Any) -> IdemcoreWandbClient:
    kwargs.setdefault("api_key", DUMMY_KEY)
    kwargs.setdefault("max_retries", 2)
    if "http_client" not in kwargs and "async_http_client" not in kwargs:
        kwargs.setdefault("http_client", httpx.Client(transport=httpx.MockTransport(recorder)))
        kwargs.setdefault(
            "async_http_client", httpx.AsyncClient(transport=httpx.MockTransport(recorder))
        )
    kwargs.setdefault("wandb_client", FallbackWandbClient())
    return IdemcoreWandbClient(**kwargs)


def dump(obj: Any) -> str:
    def default(o: Any) -> Any:
        if hasattr(o, "to_dict"):
            return o.to_dict()
        if isinstance(o, (FallbackWandbClient,)):
            return None
        return str(o)

    return json.dumps(obj, default=default, sort_keys=True)


def wb_state(wb: FallbackWandbClient) -> str:
    return dump(
        {
            "runs": [r.to_dict() for r in wb.runs],
            "default": wb.default_run.to_dict(),
        }
    )


def logged_metrics(wb: FallbackWandbClient) -> list[float]:
    out: list[float] = []
    for run in [*wb.runs, wb.default_run]:
        for entry in run.logs:
            value = entry["data"].get("idemcore_receipt_verified")
            if value is not None:
                out.append(value)
    return out


# ------------------------------------------------------------------ package
def test_version_and_exports() -> None:
    assert iw.__version__ == "0.1.1"
    assert iw.DEFAULT_BASE_URL == "https://api.idemcore.net/v1"
    assert iw.DEFAULT_MODEL == "qwen3-30b-a3b-fp8"
    assert iw.SUPPORTED_MODELS == (
        "qwen3-30b-a3b-fp8",
        "qwen3-coder-30b-a3b-fp8",
        "qwen3-vl-30b-a3b-fp8",
    )
    assert isinstance(WANDB_AVAILABLE, bool)


# ------------------------------------------------------------------ config
def test_api_key_required(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("IDEMCORE_API_KEY", raising=False)
    with pytest.raises(IdemcoreConfigError):
        IdemcoreWandbClient()


def test_api_key_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("IDEMCORE_API_KEY", "env-key")
    client = IdemcoreWandbClient()
    assert client._headers()["Authorization"] == "Bearer env-key"


def test_unsupported_model_rejected() -> None:
    with pytest.raises(IdemcoreConfigError):
        IdemcoreWandbClient(api_key=DUMMY_KEY, model="not-a-model")


def test_temperature_nonzero_rejected() -> None:
    client = IdemcoreWandbClient(api_key=DUMMY_KEY)
    with pytest.raises(IdemcoreConfigError):
        client.build_payload("hi", temperature=0.7)
    with pytest.raises(IdemcoreConfigError):
        client.build_payload("hi", extra_body={"temperature": 1.0})


# ------------------------------------------------------------------ chat
def test_chat_sync_records_metadata_metric_and_table() -> None:
    rec = Recorder()
    wb = FallbackWandbClient()
    run = wb.init(project="p")
    client = make_client(rec, run=run)
    result = client.chat("hello")

    assert result.content == "answer: hello"
    assert result.receipt_verified is True
    assert result.model == "qwen3-30b-a3b-fp8"
    assert rec.requests[0]["url"] == "https://api.idemcore.net/v1/chat/completions"
    assert rec.requests[0]["body"]["temperature"] == 0.0
    assert rec.requests[0]["body"]["model"] == "qwen3-30b-a3b-fp8"
    assert rec.requests[0]["headers"]["authorization"] == f"Bearer {DUMMY_KEY}"

    digest = compute_receipt_sha256(make_receipt())
    assert run.summary["idemcore.receipt.present"] is True
    assert run.summary["idemcore.receipt.sha256"] == digest
    assert run.summary["idemcore.receipt.verified"] is True
    assert run.summary["idemcore.receipt.key_id"] == "idemcore-key-1"
    assert "idemcore.receipt.reason" not in run.summary
    assert run.config["idemcore.model"] == "qwen3-30b-a3b-fp8"
    assert run.config["idemcore.temperature"] == 0.0
    assert logged_metrics(wb) == [1.0]
    table = run.tables["idemcore_receipts"]
    assert isinstance(table, FallbackTable)
    assert len(table.data) == 1
    assert table.data[0][4] == digest
    assert len(client.ledger) == 1
    assert client.last_receipt is not None


async def test_chat_async_works() -> None:
    rec = Recorder()
    wb = FallbackWandbClient()
    client = make_client(rec, wandb_client=wb)
    result = await client.achat([{"role": "user", "content": "async hi"}], stop=["\n"])
    assert result.content == "answer: async hi"
    assert result.receipt_verified is True
    assert rec.requests[0]["body"]["stop"] == ["\n"]
    assert logged_metrics(wb) == [1.0]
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
def test_missing_receipt_records_zero_metric() -> None:
    rec = Recorder(receipt=None)
    wb = FallbackWandbClient()
    client = make_client(rec, wandb_client=wb)
    result = client.chat("no receipt")
    assert result.receipt_verified is False
    assert wb.summary["idemcore.receipt.present"] is False
    assert wb.summary["idemcore.receipt.reason"] == "missing_receipt"
    assert logged_metrics(wb) == [0.0]


def test_tampered_receipt_records_reason() -> None:
    bad = make_receipt()
    bad["seq"] = 999
    rec = Recorder(receipt=bad)
    wb = FallbackWandbClient()
    client = make_client(rec, wandb_client=wb)
    result = client.chat("tampered")
    assert result.receipt_verified is False
    assert wb.summary["idemcore.receipt.reason"] == "invalid_signature"
    assert logged_metrics(wb) == [0.0]


def test_wrong_public_key_fails() -> None:
    rec = Recorder()
    wb = FallbackWandbClient()
    other_pub = OTHER_KEY.public_key().public_bytes_raw()
    client = make_client(rec, wandb_client=wb, public_key=other_pub)
    result = client.chat("wrong key")
    assert result.receipt_verified is False
    assert logged_metrics(wb) == [0.0]


def test_strict_mode_records_then_raises() -> None:
    bad = make_receipt()
    bad["output_sha256"] = "f" * 64
    rec = Recorder(receipt=bad)
    wb = FallbackWandbClient()
    client = make_client(rec, wandb_client=wb, strict_receipts=True)
    with pytest.raises(IdemcoreReceiptError) as exc:
        client.chat("strict")
    assert exc.value.verification is not None
    assert exc.value.verification.valid is False
    assert wb.summary["idemcore.receipt.verified"] is False
    assert "idemcore.receipt.reason" in wb.summary
    assert logged_metrics(wb) == [0.0]


async def test_async_strict_missing_receipt_raises() -> None:
    rec = Recorder(receipt=None)
    wb = FallbackWandbClient()
    client = make_client(rec, wandb_client=wb, strict_receipts=True)
    with pytest.raises(IdemcoreReceiptError):
        await client.achat("strict-async")
    assert logged_metrics(wb) == [0.0]


def test_strict_mode_passes_on_valid_receipt() -> None:
    rec = Recorder()
    client = make_client(rec, strict_receipts=True)
    assert client.chat("ok").receipt_verified is True


# -------------------------------------------------------------- artifacts
def test_artifact_logged_redacted() -> None:
    receipt = make_receipt(api_key="leak-me", internal_compute_node="node-x")
    rec = Recorder(receipt=receipt)
    wb = FallbackWandbClient()
    client = make_client(rec, wandb_client=wb, log_receipt_artifacts=True)
    result = client.chat("artifact")
    assert result.artifact_path is not None
    assert result.artifact_path.startswith("receipts/")
    assert result.artifact_path.endswith(".json")
    files = wb.artifact_files
    assert result.artifact_path in files
    stored = files[result.artifact_path]
    assert "signature" not in stored
    assert "public_key" not in stored
    assert "api_key" not in stored
    assert "internal_compute_node" not in stored
    assert stored["key_id"] == "idemcore-key-1"
    assert len(wb.artifacts) == 1
    assert wb.artifacts[0].type == "idemcore-receipt"


def test_no_artifact_by_default() -> None:
    rec = Recorder()
    wb = FallbackWandbClient()
    client = make_client(rec, wandb_client=wb)
    result = client.chat("no artifact")
    assert result.artifact_path is None
    assert wb.artifacts == []


def test_artifact_receipt_helper() -> None:
    cleaned = artifact_receipt(make_receipt(secret="s"))
    assert "signature" not in cleaned
    assert "public_key" not in cleaned
    assert "secret" not in cleaned
    assert canonical_artifact_path("XYZ") is None
    assert canonical_artifact_path("a" * 64) == f"receipts/{'a' * 64}.json"


# ---------------------------------------------------------------- leakage
def test_no_secret_leakage_into_wandb() -> None:
    receipt = make_receipt(
        authorization="Bearer leaked-token",
        api_key=DUMMY_KEY,
        compute_backend="internal-xyz",
    )
    rec = Recorder(receipt=receipt)
    wb = FallbackWandbClient()
    client = make_client(
        rec,
        wandb_client=wb,
        log_receipt_artifacts=True,
        metadata={"api_key": DUMMY_KEY, "Authorization": f"Bearer {DUMMY_KEY}", "note": "ok"},
    )
    client.chat("leak check", metadata={"note2": f"Bearer {DUMMY_KEY}"})
    bad = make_receipt()
    bad["signature"] = base64.b64encode(b"\x00" * 64).decode()
    record_receipt_in_wandb(wb, bad, record_table=True, log_artifact=True)
    state = wb_state(wb)
    assert DUMMY_KEY not in state
    assert "Bearer leaked-token" not in state
    assert "internal-xyz" not in state
    assert receipt["signature"] not in state
    assert PUB_B64 not in state
    assert "leak-me" not in state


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
    pem = None
    del pem


def test_verify_receipt_with_supplied_key() -> None:
    good = make_receipt()
    assert verify_receipt(good, public_key=KEY.public_key()).valid is True
    assert verify_receipt(good, public_key=KEY.public_key().public_bytes_raw()).valid is True


# --------------------------------------------------------------- fallback
def test_fallback_client_lifecycle() -> None:
    wb = FallbackWandbClient()
    assert wb.run is None
    run = wb.init(project="proj", name="n", config={"a": 1})
    assert wb.run is run
    assert run.config["a"] == 1
    run.config.update({"b": 2}, allow_val_change=True)
    assert run.config["b"] == 2
    wb.log({"loss": 0.5}, step=1)
    assert run.summary["loss"] == 0.5
    art = wb.Artifact("art", type="t", metadata={"k": "v"})
    with art.new_file("x.json") as f:
        f.write('{"hello": "world"}')
    wb.log_artifact(art)
    assert wb.artifact_files["x.json"] == {"hello": "world"}
    table = wb.Table(columns=["a"], data=[[1]])
    table.add_data(2)
    assert table.to_dict()["data"] == [[1], [2]]
    wb.finish()
    assert wb.run is None
    assert run.finished is True
    wb.clear()
    assert wb.runs == []


def test_dict_target_recording() -> None:
    target: dict[str, Any] = {}
    res = record_receipt_in_wandb(
        target, make_receipt(), record_config=True, record_table=True, log_artifact=True
    )
    assert res.valid is True
    assert target["summary"]["idemcore.receipt.verified"] is True
    assert target["config"]["idemcore.receipt.key_id"] == "idemcore-key-1"
    assert target["logs"][0]["data"]["idemcore_receipt_verified"] == 1.0
    assert target["tables"]["idemcore_receipts"]["data"][0][5] is True
    assert res.artifact_written is True
    assert len(target["artifacts"]) == 1


class DuckRun:
    """Minimal duck-typed stand-in for wandb.Run."""

    def __init__(self) -> None:
        self.summary: dict[str, Any] = {}
        self.config: dict[str, Any] = {}
        self.logs: list[dict[str, Any]] = []

    def log(self, data: dict[str, Any], step: int | None = None) -> None:
        self.logs.append({"data": data, "step": step})


def test_duck_typed_run() -> None:
    run = DuckRun()
    client = make_client(Recorder(), run=run)
    client.chat("duck")
    assert run.summary["idemcore.receipt.verified"] is True
    assert run.logs[0]["data"]["idemcore_receipt_verified"] == 1.0


def test_failing_target_never_breaks_chat() -> None:
    class Broken:
        @property
        def summary(self) -> Any:
            raise RuntimeError("broken")

        def log(self, *a: Any, **k: Any) -> None:
            raise RuntimeError("broken")

    client = make_client(Recorder(), run=Broken())
    assert client.chat("broken").receipt_verified is True


# ---------------------------------------------------------- optional real SDK
@pytest.mark.skipif(importlib.util.find_spec("wandb") is None, reason="wandb SDK not installed")
def test_real_wandb_offline_run(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WANDB_MODE", "offline")
    monkeypatch.setenv("WANDB_DIR", str(tmp_path))
    monkeypatch.setenv("WANDB_SILENT", "true")
    import wandb

    run = wandb.init(project="idemcore-wandb-test", dir=str(tmp_path), mode="offline")
    try:
        client = make_client(Recorder(), run=run, log_receipt_artifacts=True)
        result = client.chat("real wandb")
        assert result.receipt_verified is True
        assert run.summary["idemcore.receipt.verified"] is True
        bad = make_receipt()
        bad["seq"] = 42
        record_receipt_in_wandb(wandb, bad, step=2, record_table=True)
        assert run.summary["idemcore.receipt.reason"] == "invalid_signature"
    finally:
        run.finish()
