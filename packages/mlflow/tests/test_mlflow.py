"""Mocked unit tests for idemcore-mlflow (offline, without the mlflow package)."""

from __future__ import annotations

import base64
import importlib.util
import json
import threading
from typing import Any

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

import idemcore_mlflow as im
from idemcore_mlflow import (
    FallbackMlflowClient,
    IdemcoreAPIError,
    IdemcoreConfigError,
    IdemcoreMlflowClient,
    IdemcoreReceiptError,
    ReceiptLedger,
    canonical_artifact_path,
    compute_receipt_sha256,
    record_receipt_in_mlflow,
    sanitize_metadata,
    verify_receipt,
)
from idemcore_mlflow._mlflow import MLFLOW_AVAILABLE
from idemcore_mlflow.receipts import canonical_receipt_bytes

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


def make_client(recorder: Any, **kwargs: Any) -> IdemcoreMlflowClient:
    kwargs.setdefault("api_key", DUMMY_KEY)
    kwargs.setdefault("max_retries", 0)
    if isinstance(recorder, Recorder):
        kwargs.setdefault("transport", httpx.MockTransport(recorder))
        kwargs.setdefault("async_transport", httpx.MockTransport(recorder))
    kwargs.setdefault("mlflow", FallbackMlflowClient())
    return IdemcoreMlflowClient(**kwargs)


def dump(obj: Any) -> str:
    def default(o: Any) -> Any:
        if hasattr(o, "to_dict"):
            return o.to_dict()
        if isinstance(o, FallbackMlflowClient):
            return None
        return str(o)

    return json.dumps(obj, default=default, sort_keys=True)


def state(mf: FallbackMlflowClient) -> str:
    return dump(
        {
            "runs": [r.to_dict() for r in mf.runs],
            "default": mf.default_run.to_dict(),
            "spans": [s.to_dict() for s in mf.spans],
        }
    )


def metric_values(mf: FallbackMlflowClient) -> list[float]:
    out = []
    for run in [*mf.runs, mf.default_run]:
        out += [m["value"] for m in run.metrics if m["key"] == "idemcore_receipt_verified"]
    return out


# ------------------------------------------------------------------ basics
def test_version_and_exports():
    assert im.__version__ == "0.1.1"
    assert im.DEFAULT_BASE_URL == "https://api.idemcore.net/v1"
    assert im.SUPPORTED_MODELS == ("qwen3-30b-a3b-fp8", "qwen3-coder-30b-a3b-fp8", "qwen3-vl-30b-a3b-fp8")
    for name in (
        "IdemcoreMlflowClient",
        "record_receipt_in_mlflow",
        "FallbackMlflowClient",
        "ReceiptLedger",
        "verify_receipt",
    ):
        assert name in im.__all__


def test_default_client_uses_fallback():
    client = IdemcoreMlflowClient(api_key=DUMMY_KEY)
    assert isinstance(client.mlflow, FallbackMlflowClient)


def test_mlflow_available_flag_matches_environment():
    assert MLFLOW_AVAILABLE is (importlib.util.find_spec("mlflow") is not None)


def test_defaults_and_endpoint():
    client = make_client(Recorder())
    assert client.model == "qwen3-30b-a3b-fp8"
    assert client.endpoint == "https://api.idemcore.net/v1/chat/completions"
    assert client.temperature == 0.0


def test_base_url_option_and_env(monkeypatch):
    client = make_client(Recorder(), base_url="https://example.test/v1/")
    assert client.endpoint == "https://example.test/v1/chat/completions"
    monkeypatch.setenv("IDEMCORE_BASE_URL", "https://env.test/v1")
    client = make_client(Recorder())
    assert client.endpoint == "https://env.test/v1/chat/completions"
    client = make_client(Recorder(), base_url="https://full.test/v1/chat/completions")
    assert client.endpoint == "https://full.test/v1/chat/completions"


def test_missing_api_key(monkeypatch):
    monkeypatch.delenv("IDEMCORE_API_KEY", raising=False)
    client = make_client(Recorder(), api_key=None)
    with pytest.raises(IdemcoreConfigError):
        client.chat("hi")


def test_api_key_from_env(monkeypatch):
    monkeypatch.setenv("IDEMCORE_API_KEY", DUMMY_KEY)
    rec = Recorder()
    client = make_client(rec, api_key=None)
    client.chat("hi")
    assert rec.requests[0]["headers"]["authorization"] == f"Bearer {DUMMY_KEY}"


def test_strict_models_rejects_unknown():
    with pytest.raises(IdemcoreConfigError):
        make_client(Recorder(), model="other-model", strict_models=True)


def test_unknown_model_allowed_with_warning():
    client = make_client(Recorder(), model="other-model")
    assert client.model == "other-model"


# ------------------------------------------------------------ request shape
def test_chat_request_shape_and_temperature_enforced():
    rec = Recorder()
    client = make_client(rec, temperature=0.9, extra_body={"temperature": 0.7, "top_p": 0.5})
    result = client.chat("hello", temperature=0.4, extra_body={"temperature": 1.0})
    req = rec.requests[0]
    assert req["url"] == "https://api.idemcore.net/v1/chat/completions"
    assert req["body"]["temperature"] == 0.0
    assert req["body"]["model"] == "qwen3-30b-a3b-fp8"
    assert req["body"]["messages"] == [{"role": "user", "content": "hello"}]
    assert req["body"]["stream"] is False
    assert req["body"]["top_p"] == 0.5
    assert req["headers"]["user-agent"].startswith("idemcore-mlflow/")
    assert result.content == "answer: hello"
    assert result.receipt_verified
    assert result.response_id == "chatcmpl-1"
    assert result.finish_reason == "stop"
    assert result.usage == {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}


@pytest.mark.parametrize("model", ["qwen3-30b-a3b-fp8", "qwen3-coder-30b-a3b-fp8", "qwen3-vl-30b-a3b-fp8"])
def test_all_hosted_models(model):
    rec = Recorder()
    client = make_client(rec)
    result = client.chat("hi", model=model)
    assert rec.requests[0]["body"]["model"] == model
    assert result.model == model


def test_stop_max_tokens_and_system_prompt():
    rec = Recorder()
    client = make_client(rec, system_prompt="Be brief.", max_tokens=16)
    client.chat([{"role": "user", "content": "hello"}], stop="END")
    body = rec.requests[0]["body"]
    assert body["messages"][0] == {"role": "system", "content": "Be brief."}
    assert body["stop"] == ["END"]
    assert body["max_tokens"] == 16


def test_invalid_max_tokens():
    with pytest.raises(IdemcoreConfigError):
        make_client(Recorder(), max_tokens=0)


async def test_achat_request_and_recording():
    rec = Recorder()
    mf = FallbackMlflowClient()
    client = make_client(rec, mlflow=mf)
    result = await client.achat("async hello", temperature=0.8)
    assert rec.requests[0]["body"]["temperature"] == 0.0
    assert result.content == "answer: async hello"
    assert result.receipt_verified
    assert mf.tags["idemcore.receipt.verified"] == "true"
    assert metric_values(mf) == [1.0]
    await client.aclose()


def test_custom_http_clients_injection():
    rec = Recorder()
    sync = httpx.Client(transport=httpx.MockTransport(rec))
    client = make_client(rec, http_client=sync)
    client.chat("hi")
    client.close()
    assert not sync.is_closed
    sync.close()


# ---------------------------------------------------------- tags / metrics
def test_tags_span_attributes_and_metric_verified():
    receipt = make_receipt()
    mf = FallbackMlflowClient()
    client = make_client(Recorder(receipt=receipt), mlflow=mf)
    result = client.chat("hello")
    tags = mf.tags
    assert tags["idemcore.receipt.present"] == "true"
    assert tags["idemcore.receipt.sha256"] == compute_receipt_sha256(receipt)
    assert tags["idemcore.receipt.verified"] == "true"
    assert tags["idemcore.receipt.key_id"] == "idemcore-key-1"
    assert "idemcore.receipt.reason" not in tags
    assert metric_values(mf) == [1.0]
    assert len(mf.spans) == 1
    span = mf.spans[0]
    assert span.name == "idemcore.chat"
    assert span.attributes["idemcore.receipt.verified"] == "true"
    assert span.attributes["gen_ai.request.model"] == "qwen3-30b-a3b-fp8"
    assert span.attributes["gen_ai.request.temperature"] == 0.0
    assert span.outputs == "answer: hello"
    assert result.span is span
    assert result.tags["idemcore.receipt.sha256"] == compute_receipt_sha256(receipt)
    assert mf.artifacts == {}


@pytest.mark.parametrize(
    ("receipt", "reason"),
    [
        (None, "missing_receipt"),
        ({"model": "x", "signature": "zz"}, "invalid_signature_encoding"),
    ],
)
def test_missing_or_malformed_receipt_records_zero(receipt, reason):
    mf = FallbackMlflowClient()
    client = make_client(Recorder(receipt=receipt), mlflow=mf)
    result = client.chat("hello")
    assert not result.receipt_verified
    assert mf.tags["idemcore.receipt.verified"] == "false"
    assert mf.tags["idemcore.receipt.reason"] == result.verification.reason
    assert metric_values(mf) == [0.0]
    if receipt is None:
        assert mf.tags["idemcore.receipt.present"] == "false"
        assert mf.tags["idemcore.receipt.reason"] == reason


def test_tampered_receipt_records_zero():
    bad = make_receipt()
    bad["seq"] = 99
    mf = FallbackMlflowClient()
    client = make_client(Recorder(receipt=bad), mlflow=mf)
    result = client.chat("hello")
    assert result.verification.reason == "invalid_signature"
    assert mf.tags["idemcore.receipt.verified"] == "false"
    assert mf.tags["idemcore.receipt.reason"] == "invalid_signature"
    assert mf.spans[0].attributes["idemcore.receipt.reason"] == "invalid_signature"
    assert metric_values(mf) == [0.0]


def test_wrong_public_key_pin_fails():
    mf = FallbackMlflowClient()
    other = base64.b64encode(OTHER_KEY.public_key().public_bytes_raw()).decode()
    client = make_client(Recorder(), mlflow=mf, public_key=other)
    result = client.chat("hello")
    assert not result.receipt_verified
    assert metric_values(mf) == [0.0]


def test_receipt_from_header():
    mf = FallbackMlflowClient()
    client = make_client(Recorder(header_receipt=True), mlflow=mf)
    assert client.chat("hello").receipt_verified


def test_sha256_mismatch_fails():
    mf = FallbackMlflowClient()
    client = make_client(Recorder(digest_header="0" * 64), mlflow=mf)
    result = client.chat("hello")
    assert result.verification.reason == "sha256_mismatch"
    assert metric_values(mf) == [0.0]


@pytest.mark.parametrize("receipt", [None, {"bad": "receipt"}])
def test_strict_receipts_records_then_raises(receipt):
    mf = FallbackMlflowClient()
    client = make_client(Recorder(receipt=receipt), mlflow=mf, strict_receipts=True)
    with pytest.raises(IdemcoreReceiptError) as info:
        client.chat("hello")
    assert info.value.verification is not None
    assert mf.tags["idemcore.receipt.verified"] == "false"
    assert "idemcore.receipt.reason" in mf.tags
    assert metric_values(mf) == [0.0]
    assert mf.spans[0].status == "ERROR"


def test_strict_receipts_tampered_raises():
    bad = make_receipt()
    bad["seq"] = 42
    mf = FallbackMlflowClient()
    client = make_client(Recorder(receipt=bad), mlflow=mf, strict_receipts=True)
    with pytest.raises(IdemcoreReceiptError):
        client.chat("hello")
    assert mf.tags["idemcore.receipt.reason"] == "invalid_signature"
    assert metric_values(mf) == [0.0]
    assert len(client.ledger) == 1


def test_strict_receipts_valid_passes():
    client = make_client(Recorder(), strict_receipts=True)
    assert client.chat("hello").receipt_verified


async def test_strict_receipts_async_raises():
    mf = FallbackMlflowClient()
    client = make_client(Recorder(receipt=None), mlflow=mf, strict_receipts=True)
    with pytest.raises(IdemcoreReceiptError):
        await client.achat("hello")
    assert metric_values(mf) == [0.0]


def test_verify_receipts_disabled():
    mf = FallbackMlflowClient()
    client = make_client(Recorder(), mlflow=mf, verify_receipts=False)
    client.chat("hello")
    assert mf.tags["idemcore.receipt.present"] == "true"
    assert mf.tags["idemcore.receipt.verified"] == ""
    assert metric_values(mf) == []


def test_tags_inside_active_run():
    mf = FallbackMlflowClient()
    client = make_client(Recorder(), mlflow=mf)
    with mf.start_run(run_name="eval") as run:
        assert mf.active_run() is run
        client.chat("hello")
        assert run.tags["idemcore.receipt.verified"] == "true"
        assert [m["value"] for m in run.metrics] == [1.0]
    assert mf.active_run() is None
    assert run.status == "FINISHED"
    assert mf.default_run.tags == {}


def test_existing_span_receives_attributes():
    mf = FallbackMlflowClient()
    client = make_client(Recorder(), mlflow=mf)
    with mf.start_span("outer") as outer:
        result = client.chat("hello", span=outer)
        assert outer.attributes["idemcore.receipt.verified"] == "true"
    assert result.span is outer
    assert len(mf.spans) == 1


def test_tracing_disabled():
    mf = FallbackMlflowClient()
    client = make_client(Recorder(), mlflow=mf, enable_tracing=False)
    client.chat("hello")
    assert mf.spans == []
    assert mf.tags["idemcore.receipt.verified"] == "true"


def test_custom_tags_are_sanitized():
    mf = FallbackMlflowClient()
    client = make_client(Recorder(), mlflow=mf, tags={"team": "eval", "api_key": "leak"})
    client.chat("hello", tags={"step": "judge", "authorization": "Bearer abc"})
    assert mf.tags["team"] == "eval"
    assert mf.tags["step"] == "judge"
    assert "api_key" not in mf.tags
    assert "authorization" not in mf.tags


def test_api_error_marks_span_error():
    mf = FallbackMlflowClient()
    client = make_client(Recorder(status=500), mlflow=mf)
    with pytest.raises(IdemcoreAPIError) as info:
        client.chat("hello")
    assert info.value.status_code == 500
    assert mf.spans[0].status == "ERROR"


def test_retry_on_transient_error():
    rec = Recorder(fail_times=1)
    client = make_client(rec, max_retries=2)
    assert client.chat("hello").content == "answer: hello"
    assert len(rec.requests) == 2


def test_non_json_response():
    client = make_client(Recorder(body=b"not json"))
    with pytest.raises(IdemcoreAPIError):
        client.chat("hello")


def test_flush_and_context_manager():
    with make_client(Recorder()) as client:
        client.chat("hello")
        client.flush()


# ---------------------------------------------------------------- artifacts
def test_optional_receipt_artifact():
    receipt = make_receipt()
    mf = FallbackMlflowClient()
    client = make_client(Recorder(receipt=receipt), mlflow=mf, log_artifact=True)
    result = client.chat("hello")
    digest = compute_receipt_sha256(receipt)
    path = f"receipts/{digest}.json"
    assert result.artifact_path == path
    artifact = mf.artifacts[path]
    assert "signature" not in artifact
    assert "public_key" not in artifact
    assert artifact == {k: v for k, v in receipt.items() if k not in ("signature", "public_key")}
    # The file name carries the canonical SHA-256 of the full receipt.
    assert path == f"receipts/{compute_receipt_sha256(receipt)}.json"


def test_artifact_skipped_when_receipt_missing():
    mf = FallbackMlflowClient()
    client = make_client(Recorder(receipt=None), mlflow=mf, log_artifact=True)
    result = client.chat("hello")
    assert result.artifact_path is None
    assert mf.artifacts == {}


def test_canonical_artifact_path_validation():
    assert canonical_artifact_path("a" * 64) == "receipts/" + "a" * 64 + ".json"
    assert canonical_artifact_path("../etc") is None
    assert canonical_artifact_path(None) is None
    assert canonical_artifact_path("A" * 63) is None


# ------------------------------------------------------------ duck typing
class ModuleStyleMlflow:
    """Mimics the mlflow module: fluent API bound to an active run."""

    def __init__(self) -> None:
        self.tags: dict[str, str] = {}
        self.metrics: list[tuple[str, float]] = []
        self.artifacts: dict[str, Any] = {}
        self.run = None

    def active_run(self):
        return self.run

    def set_tag(self, key, value, synchronous=False):
        self.tags[key] = str(value)

    def set_tags(self, tags):
        self.tags.update({k: str(v) for k, v in tags.items()})

    def log_metric(self, key, value, step=None, synchronous=False):
        self.metrics.append((key, float(value)))

    def log_dict(self, dictionary, artifact_file):
        self.artifacts[artifact_file] = dictionary


class FakeRunInfo:
    run_id = "abc123"


class FakeRun:
    info = FakeRunInfo()


class MlflowClient:
    """Mimics mlflow.tracking.MlflowClient: every call takes a run id."""

    def __init__(self) -> None:
        self.calls: list[tuple[Any, ...]] = []
        self.tags: dict[str, str] = {}
        self.metrics: list[tuple[str, float]] = []
        self.artifacts: dict[str, Any] = {}

    def set_tag(self, run_id, key, value, synchronous=False):
        assert run_id == "run-xyz"
        self.tags[key] = str(value)

    def log_metric(self, run_id, key, value, timestamp=None, step=None, synchronous=False):
        assert run_id == "run-xyz"
        self.metrics.append((key, float(value)))

    def log_dict(self, run_id, dictionary, artifact_file):
        assert run_id == "run-xyz"
        self.artifacts[artifact_file] = dictionary


def test_duck_typed_module_style():
    mf = ModuleStyleMlflow()
    mf.run = FakeRun()
    client = make_client(Recorder(), mlflow=mf, log_artifact=True)
    result = client.chat("hello")
    assert mf.tags["idemcore.receipt.verified"] == "true"
    assert mf.metrics == [("idemcore_receipt_verified", 1.0)]
    assert f"receipts/{result.receipt_sha256}.json" in mf.artifacts


def test_duck_typed_mlflow_client_with_run_id():
    mf = MlflowClient()
    client = make_client(Recorder(receipt=None), mlflow=mf, run_id="run-xyz", log_artifact=True)
    client.chat("hello")
    assert mf.tags["idemcore.receipt.present"] == "false"
    assert mf.metrics == [("idemcore_receipt_verified", 0.0)]


def test_tracking_target_errors_do_not_break_chat():
    class Broken:
        def set_tags(self, tags):
            raise RuntimeError("tracking down")

        def log_metric(self, key, value):
            raise RuntimeError("tracking down")

    client = make_client(Recorder(), mlflow=Broken())
    assert client.chat("hello").receipt_verified


def test_record_helper_on_dict_and_span():
    target: dict[str, Any] = {}
    res = record_receipt_in_mlflow(target, make_receipt(), log_artifact=True)
    assert res.valid
    assert target["tags"]["idemcore.receipt.verified"] == "true"
    assert target["metrics"][0]["value"] == 1.0
    assert next(iter(target["artifacts"])).startswith("receipts/")
    mf = FallbackMlflowClient()
    with mf.start_span("s") as span:
        record_receipt_in_mlflow(None, None, span=span)
        assert span.attributes["idemcore.receipt.present"] == "false"
        assert span.attributes["idemcore_receipt_verified"] == 0.0


def test_record_helper_with_fallback_client_style_calls():
    mf = FallbackMlflowClient()
    with mf.start_run() as run:
        mf.set_tag(run.run_id, "k", "v")
        mf.log_metric(run.run_id, "m", 2.0)
        mf.log_dict(run.run_id, "notes/a.json", {"a": 1})
        mf.log_text("hello", "notes/b.txt")
        mf.set_tags(run.run_id, {"k2": "v2"})
        assert run.tags == {"k": "v", "k2": "v2"}
        assert run.metrics[0]["value"] == 2.0
        assert run.artifacts == {"notes/a.json": {"a": 1}, "notes/b.txt": "hello"}
    span = mf.start_span("x")
    with span as s:
        s.set_attribute("a", 1)
        s.set_attributes({"b": 2})
        s.set_status("OK")
        assert s.attributes == {"a": 1, "b": 2}
        assert s.status == "OK"
    mf.clear()
    assert mf.runs == [] and mf.spans == []


# ---------------------------------------------------------------- leakage
def test_no_secret_leakage_into_mlflow():
    receipt = make_receipt()
    mf = FallbackMlflowClient()
    with mf.start_run():
        client = make_client(
            Recorder(receipt=receipt), mlflow=mf, api_key=DUMMY_KEY, log_artifact=True
        )
        client.chat("hello")
        bad = make_receipt()
        bad["seq"] = 5
        client2 = make_client(
            Recorder(receipt=bad), mlflow=mf, strict_receipts=True, log_artifact=True
        )
        with pytest.raises(IdemcoreReceiptError):
            client2.chat("hello")
        client3 = make_client(Recorder(status=500), mlflow=mf)
        with pytest.raises(IdemcoreAPIError):
            client3.chat("hello")
        client4 = make_client(Recorder(receipt=None), mlflow=mf, log_artifact=True)
        client4.chat("hello")
    artifacts = dump([r.artifacts for r in [*mf.runs, mf.default_run]])
    assert "receipts/" in artifacts  # artifact was written
    text = dump(
        {
            "runs": [{"tags": r.tags, "metrics": r.metrics} for r in [*mf.runs, mf.default_run]],
            "spans": [s.to_dict() for s in mf.spans],
        }
    )
    for secret in (
        DUMMY_KEY,
        "Bearer",
        receipt["signature"],
        bad["signature"],
        PUB_B64,
        "public_key",
        "signature",
    ):
        assert secret not in artifacts, secret
    for secret in (
        DUMMY_KEY,
        "Bearer",
        "authorization",
        "Authorization",
        receipt["signature"],
        bad["signature"],
        PUB_B64,
        "public_key",
    ):
        assert secret not in text, secret


def test_sanitize_metadata_removes_sensitive_fields():
    cleaned = sanitize_metadata(
        {
            "api_key": "x",
            "Authorization": "Bearer y",
            "signature": "s",
            "public_key": "p",
            "compute_unit": "c",
            "nested": {"secret": "z", "ok": "Bearer abc"},
            "keep": 1,
        }
    )
    assert cleaned == {"nested": {"ok": "[redacted]"}, "keep": 1}


# ------------------------------------------------------------------ ledger
def test_ledger_and_jsonl(tmp_path):
    log = tmp_path / "sub" / "receipts.jsonl"
    client = make_client(Recorder(), receipt_log_path=log)
    client.chat("one")
    client.chat("two")
    assert len(client.ledger) == 2
    assert len(client.receipts) == 2
    assert client.last_receipt is not None
    assert client.last_receipt_entry is not None
    lines = log.read_text().strip().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[1])["receipt_verified"] is True
    client.clear_receipts()
    assert len(client.ledger) == 0


def test_ledger_thread_safety():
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


def test_concurrent_chat_calls():
    mf = FallbackMlflowClient()
    client = make_client(Recorder(), mlflow=mf)
    threads = [threading.Thread(target=client.chat, args=("hi",)) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(client.ledger) == 8
    assert len(mf.spans) == 8
    assert metric_values(mf) == [1.0] * 8
    client.close()


def test_verify_receipt_offline():
    receipt = make_receipt()
    assert verify_receipt(receipt).valid
    assert verify_receipt(None).reason == "missing_receipt"
    bad = dict(receipt, signature=base64.b64encode(b"\0" * 64).decode())
    assert not verify_receipt(bad).valid
