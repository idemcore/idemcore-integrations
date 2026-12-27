"""Mocked unit tests for idemcore-helicone (offline, no network)."""

from __future__ import annotations

import base64
import json
import threading
from typing import Any

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

import idemcore_helicone as ih
from idemcore_helicone import (
    FallbackHeliconeLogger,
    HeliconeLogClient,
    IdemcoreAPIError,
    IdemcoreConfigError,
    IdemcoreHeliconeClient,
    IdemcoreReceiptError,
    ReceiptLedger,
    canonical_payload_path,
    classify_target,
    compute_receipt_sha256,
    property_headers,
    record_receipt_in_helicone,
    redacted_receipt,
    sanitize_metadata,
    verify_receipt,
)
from idemcore_helicone.receipts import canonical_receipt_bytes

KEY = Ed25519PrivateKey.generate()
PUB_B64 = base64.b64encode(KEY.public_key().public_bytes_raw()).decode()
OTHER_KEY = Ed25519PrivateKey.generate()
DUMMY_KEY = "test-idemcore-secret-value"
DUMMY_HK = "test-helicone-secret-value"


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
        helicone_id: str | None = None,
    ) -> None:
        self.requests: list[dict[str, Any]] = []
        self.receipt = make_receipt() if receipt == "default" else receipt
        self.status = status
        self.header_receipt = header_receipt
        self.fail_times = fail_times
        self.body = body
        self.helicone_id = helicone_id
        self.lock = threading.Lock()

    def __call__(self, request: httpx.Request) -> httpx.Response:
        payload_in = json.loads(request.content.decode())
        with self.lock:
            self.requests.append(
                {"url": str(request.url), "body": payload_in, "headers": request.headers}
            )
            index = len(self.requests)
        if (
            "properties" in payload_in
            and "providerRequest" not in payload_in
            and "model" not in payload_in
        ):
            return httpx.Response(200, json={"ok": True})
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
        headers: dict[str, str] = {}
        if self.helicone_id:
            headers["Helicone-Id"] = self.helicone_id
        if self.receipt is not None:
            if self.header_receipt:
                headers["x-idemcore-receipt"] = json.dumps(self.receipt)
            else:
                payload["idemcore_receipt"] = self.receipt
        return httpx.Response(200, json=payload, headers=headers)


def make_client(recorder: Any, **kwargs: Any) -> IdemcoreHeliconeClient:
    kwargs.setdefault("api_key", DUMMY_KEY)
    kwargs.setdefault("max_retries", 2)
    if "http_client" not in kwargs and "async_http_client" not in kwargs:
        kwargs.setdefault("http_client", httpx.Client(transport=httpx.MockTransport(recorder)))
        kwargs.setdefault(
            "async_http_client", httpx.AsyncClient(transport=httpx.MockTransport(recorder))
        )
    kwargs.setdefault("helicone_logger", FallbackHeliconeLogger())
    return IdemcoreHeliconeClient(**kwargs)


def snapshot(obj: Any) -> str:
    if hasattr(obj, "to_dict"):
        obj = obj.to_dict()
    return json.dumps(obj, default=str, sort_keys=True)


# ------------------------------------------------------------------ package
def test_version_and_exports() -> None:
    assert ih.__version__ == "0.1.0"
    for name in (
        "IdemcoreHeliconeClient",
        "record_receipt_in_helicone",
        "FallbackHeliconeLogger",
        "ReceiptLedger",
        "verify_receipt",
    ):
        assert name in ih.__all__
        assert hasattr(ih, name)


def test_api_key_required(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("IDEMCORE_API_KEY", raising=False)
    with pytest.raises(IdemcoreConfigError):
        IdemcoreHeliconeClient()


def test_api_key_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("IDEMCORE_API_KEY", DUMMY_KEY)
    client = IdemcoreHeliconeClient()
    assert client.mode == "direct"
    assert isinstance(client.helicone_logger, FallbackHeliconeLogger)


def test_helicone_key_from_env_selects_http_logger(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("IDEMCORE_API_KEY", DUMMY_KEY)
    monkeypatch.setenv("HELICONE_API_KEY", DUMMY_HK)
    client = IdemcoreHeliconeClient()
    assert isinstance(client.helicone_logger, HeliconeLogClient)
    assert DUMMY_HK not in repr(client.helicone_logger)


def test_unsupported_model_rejected() -> None:
    with pytest.raises(IdemcoreConfigError):
        make_client(Recorder(), model="other-model")


def test_unsupported_mode_rejected() -> None:
    with pytest.raises(IdemcoreConfigError):
        make_client(Recorder(), mode="sideways")


def test_temperature_nonzero_rejected() -> None:
    client = make_client(Recorder())
    with pytest.raises(IdemcoreConfigError):
        client.chat("hi", temperature=0.7)
    with pytest.raises(IdemcoreConfigError):
        client.build_payload("hi", extra_body={"temperature": 0.5})


def test_proxy_requires_helicone_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HELICONE_API_KEY", raising=False)
    with pytest.raises(IdemcoreConfigError):
        make_client(Recorder(), mode="proxy")


# ------------------------------------------------------------------ direct
def test_direct_sync_records_properties_and_score() -> None:
    rec = Recorder()
    logger = FallbackHeliconeLogger()
    client = make_client(rec, helicone_logger=logger)
    result = client.chat("hello")
    assert result.content == "answer: hello"
    assert result.mode == "direct"
    assert rec.requests[0]["url"] == "https://api.idemcore.net/v1/chat/completions"
    assert rec.requests[0]["body"]["temperature"] == 0.0
    assert rec.requests[0]["headers"]["authorization"] == f"Bearer {DUMMY_KEY}"
    assert "helicone-auth" not in rec.requests[0]["headers"]
    props = result.properties
    assert props["idemcore.receipt.present"] is True
    assert props["idemcore.receipt.sha256"] == compute_receipt_sha256(make_receipt())
    assert props["idemcore.receipt.verified"] is True
    assert props["idemcore.receipt.key_id"] == "idemcore-key-1"
    assert "idemcore.receipt.reason" not in props
    assert result.score_value == 1.0
    assert result.scores == {"idemcore_receipt_verified": 1.0}
    assert result.logged is True
    assert len(logger) == 1
    entry = logger.entries[0]
    assert entry["properties"]["idemcore.receipt.verified"] is True
    assert entry["scores"]["idemcore_receipt_verified"] == 1.0
    assert len(client.ledger) == 1
    assert result.receipt_verified


async def test_direct_async_records() -> None:
    rec = Recorder()
    logger = FallbackHeliconeLogger()
    client = make_client(rec, helicone_logger=logger)
    result = await client.achat("hello async")
    assert result.content == "answer: hello async"
    assert result.score_value == 1.0
    assert len(logger) == 1


@pytest.mark.parametrize("model", ih.SUPPORTED_MODELS)
def test_all_models_supported(model: str) -> None:
    rec = Recorder()
    client = make_client(rec, model=model)
    result = client.chat("m")
    assert rec.requests[0]["body"]["model"] == model
    assert result.model == model


def test_three_models() -> None:
    assert ih.SUPPORTED_MODELS == ("qwen3-30b-a3b-fp8", "qwen3-coder-30b-a3b-fp8", "qwen3-vl-30b-a3b-fp8")
    assert ih.DEFAULT_MODEL == "qwen3-30b-a3b-fp8"


def test_per_call_model_override() -> None:
    rec = Recorder()
    client = make_client(rec)
    client.chat("m", model="qwen3-vl-30b-a3b-fp8")
    assert rec.requests[0]["body"]["model"] == "qwen3-vl-30b-a3b-fp8"


def test_custom_base_url() -> None:
    rec = Recorder()
    client = make_client(rec, base_url="https://example.test/v1/")
    client.chat("m")
    assert rec.requests[0]["url"] == "https://example.test/v1/chat/completions"


def test_header_receipt_extracted() -> None:
    client = make_client(Recorder(header_receipt=True))
    assert client.chat("h").receipt_verified


def test_retry_on_503() -> None:
    rec = Recorder(fail_times=1)
    client = make_client(rec)
    assert client.chat("r").receipt_verified
    assert len(rec.requests) == 2


async def test_async_retry_on_503() -> None:
    rec = Recorder(fail_times=1)
    client = make_client(rec)
    assert (await client.achat("r")).receipt_verified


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
    async with make_client(Recorder()) as client:
        assert client.chat("c").receipt_verified
    with make_client(Recorder()) as client:
        assert client.chat("c").receipt_verified


# ------------------------------------------------------------------- proxy
def test_proxy_headers_sent() -> None:
    rec = Recorder(helicone_id="hc-123")
    logger = FallbackHeliconeLogger()
    client = make_client(
        rec,
        mode="proxy",
        helicone_api_key=DUMMY_HK,
        helicone_logger=logger,
        properties={"team": "evals", "api_key": DUMMY_KEY},
        user_id="user-1",
        session_id="sess-1",
    )
    result = client.chat("p", properties={"step": 2, "flag": True})
    req = rec.requests[0]
    assert req["url"] == "https://gateway.helicone.ai/v1/chat/completions"
    h = req["headers"]
    assert h["helicone-auth"] == f"Bearer {DUMMY_HK}"
    assert h["helicone-target-url"] == "https://api.idemcore.net/v1"
    assert h["authorization"] == f"Bearer {DUMMY_KEY}"
    assert h["helicone-property-team"] == "evals"
    assert h["helicone-property-step"] == "2"
    assert h["helicone-property-flag"] == "true"
    assert h["helicone-user-id"] == "user-1"
    assert h["helicone-session-id"] == "sess-1"
    assert not any(k.startswith("helicone-property-api") for k in h)
    assert result.mode == "proxy"
    assert result.helicone_id == "hc-123"
    assert len(logger) == 1
    entry = logger.entries[0]
    assert entry["helicone_id"] == "hc-123"
    assert entry["properties"]["idemcore.receipt.verified"] is True
    assert entry["properties"]["team"] == "evals"
    assert entry["scores"]["idemcore_receipt_verified"] == 1.0


async def test_proxy_async() -> None:
    rec = Recorder(helicone_id="hc-async")
    logger = FallbackHeliconeLogger()
    client = make_client(rec, use_proxy=True, helicone_api_key=DUMMY_HK, helicone_logger=logger)
    result = await client.achat("pa")
    assert rec.requests[0]["url"].startswith("https://gateway.helicone.ai/v1/")
    assert result.helicone_id == "hc-async"
    assert logger.entries[0]["helicone_id"] == "hc-async"


def test_custom_proxy_url_enables_proxy() -> None:
    rec = Recorder()
    client = make_client(
        rec, helicone_proxy_url="https://proxy.example.test/v1", helicone_api_key=DUMMY_HK
    )
    assert client.mode == "proxy"
    result = client.chat("c")
    assert rec.requests[0]["url"] == "https://proxy.example.test/v1/chat/completions"
    assert result.helicone_id is None
    assert isinstance(client.helicone_logger, FallbackHeliconeLogger)


def test_post_call_record_after_proxy() -> None:
    rec = Recorder(helicone_id="hc-post")
    client = make_client(rec, mode="proxy", helicone_api_key=DUMMY_HK)
    result = client.chat("post")
    target = FallbackHeliconeLogger()
    outcome = client.record_receipt(result.receipt, helicone_id=result.helicone_id, target=target)
    assert outcome.valid
    assert target.entries[0]["helicone_id"] == "hc-post"


def test_property_header_sanitization() -> None:
    headers = property_headers(
        {"bad key!": "a\r\nb", "Helicone-Property-x": "y", "secret": "s", "": "z"}
    )
    assert headers["Helicone-Property-bad-key"] == "a  b"
    assert headers["Helicone-Property-x"] == "y"
    assert headers["Helicone-Property-property"] == "z"
    assert "Helicone-Property-secret" not in headers
    assert all("\n" not in v and "\r" not in v for v in headers.values())


# ------------------------------------------------------------- failures
def test_missing_receipt_records_zero_score() -> None:
    logger = FallbackHeliconeLogger()
    client = make_client(Recorder(receipt=None), helicone_logger=logger)
    result = client.chat("none")
    assert result.properties["idemcore.receipt.present"] is False
    assert result.properties["idemcore.receipt.verified"] is False
    assert result.properties["idemcore.receipt.reason"] == "missing_receipt"
    assert result.score_value == 0.0
    assert logger.entries[0]["scores"]["idemcore_receipt_verified"] == 0.0


def test_tampered_receipt_records_reason() -> None:
    bad = make_receipt()
    bad["seq"] = 99
    logger = FallbackHeliconeLogger()
    client = make_client(Recorder(receipt=bad), helicone_logger=logger)
    result = client.chat("t")
    assert result.score_value == 0.0
    assert result.properties["idemcore.receipt.reason"] == "invalid_signature"


def test_malformed_receipt_records_zero() -> None:
    bad = make_receipt()
    bad["signature"] = "!!not-a-signature!!"
    result = make_client(Recorder(receipt=bad)).chat("m")
    assert result.score_value == 0.0
    assert result.properties["idemcore.receipt.reason"] == "invalid_signature_encoding"


def test_wrong_public_key_fails() -> None:
    other = base64.b64encode(OTHER_KEY.public_key().public_bytes_raw()).decode()
    result = make_client(Recorder(), public_key=other).chat("w")
    assert result.score_value == 0.0


def test_strict_mode_records_then_raises() -> None:
    logger = FallbackHeliconeLogger()
    client = make_client(Recorder(receipt=None), helicone_logger=logger, strict_receipts=True)
    with pytest.raises(IdemcoreReceiptError) as exc:
        client.chat("s")
    assert exc.value.verification is not None
    assert len(logger) == 1
    assert logger.entries[0]["scores"]["idemcore_receipt_verified"] == 0.0
    assert logger.entries[0]["properties"]["idemcore.receipt.reason"] == "missing_receipt"


async def test_async_strict_missing_receipt_raises() -> None:
    logger = FallbackHeliconeLogger()
    client = make_client(Recorder(receipt=None), helicone_logger=logger, strict_receipts=True)
    with pytest.raises(IdemcoreReceiptError):
        await client.achat("s")
    assert len(logger) == 1


def test_strict_mode_passes_on_valid_receipt() -> None:
    client = make_client(Recorder(), strict_receipts=True)
    assert client.chat("ok").receipt_verified


def test_strict_proxy_mode_records_then_raises() -> None:
    bad = make_receipt()
    bad["seq"] = 5
    logger = FallbackHeliconeLogger()
    client = make_client(
        Recorder(receipt=bad),
        mode="proxy",
        helicone_api_key=DUMMY_HK,
        helicone_logger=logger,
        strict_receipts=True,
    )
    with pytest.raises(IdemcoreReceiptError):
        client.chat("s")
    assert logger.entries[0]["scores"]["idemcore_receipt_verified"] == 0.0


def test_helper_strict_records_then_raises() -> None:
    logger = FallbackHeliconeLogger()
    with pytest.raises(IdemcoreReceiptError):
        record_receipt_in_helicone(logger, None, strict_receipts=True)
    assert len(logger) == 1


def test_verify_disabled_records_unverified() -> None:
    result = make_client(Recorder(), verify_receipts=False).chat("v")
    assert result.properties["idemcore.receipt.verified"] is False
    assert result.score_value is None


# ---------------------------------------------------------------- payload
def test_payload_stored_redacted() -> None:
    receipt = make_receipt(authorization="Bearer leaked", compute_node="internal-node")
    logger = FallbackHeliconeLogger()
    client = make_client(Recorder(receipt=receipt), helicone_logger=logger, attach_receipts=True)
    result = client.chat("p")
    path = canonical_payload_path(result.receipt_sha256)
    assert result.payload_path == path
    assert path is not None and path.startswith("receipts/") and path.endswith(".json")
    stored = logger.entries[0]["payloads"][path]
    text = json.dumps(stored)
    assert receipt["signature"] not in text
    assert PUB_B64 not in text
    assert "signature" not in stored and "public_key" not in stored
    assert "authorization" not in stored and "compute_node" not in stored
    assert stored["key_id"] == "idemcore-key-1"


def test_no_payload_by_default() -> None:
    logger = FallbackHeliconeLogger()
    result = make_client(Recorder(), helicone_logger=logger).chat("p")
    assert result.payload_path is None
    assert "payloads" not in logger.entries[0]


def test_redacted_receipt_helper() -> None:
    receipt = make_receipt()
    out = redacted_receipt(receipt)
    assert "signature" not in out and "public_key" not in out
    assert out["model"] == "qwen3-30b-a3b-fp8"
    assert canonical_payload_path("zz") is None


# ---------------------------------------------------------- leakage test
def test_no_api_key_or_secret_leakage() -> None:
    receipt = make_receipt(
        authorization="Bearer leaked-token",
        api_key=DUMMY_KEY,
        helicone_api_key=DUMMY_HK,
        compute_backend="internal-xyz",
    )
    logger = FallbackHeliconeLogger()
    rec = Recorder(receipt=receipt, helicone_id="hc-leak")
    client = make_client(
        rec,
        mode="proxy",
        helicone_api_key=DUMMY_HK,
        helicone_logger=logger,
        attach_receipts=True,
        properties={"note": f"Bearer {DUMMY_HK}", "helicone_api_key": DUMMY_HK},
    )
    result = client.chat("leak", properties={"api_key": DUMMY_KEY, "n2": DUMMY_KEY})

    # HTTP manual logging path
    sent: list[httpx.Request] = []

    def log_handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200, json={"ok": True})

    http_logger = HeliconeLogClient(
        DUMMY_HK,
        log_url="https://logs.example.test/custom/v1/log",
        http_client=httpx.Client(transport=httpx.MockTransport(log_handler)),
    )
    direct = make_client(
        Recorder(receipt=receipt), helicone_logger=http_logger, attach_receipts=True
    )
    direct_result = direct.chat("leak http", properties={"token": DUMMY_HK})

    bad = make_receipt()
    bad["signature"] = base64.b64encode(b"\x00" * 64).decode()
    dict_target: dict[str, Any] = {}
    list_target: list[Any] = []

    class Props:
        def __init__(self) -> None:
            self.properties: dict[str, Any] = {}
            self.metadata: dict[str, Any] = {}

    props_obj = Props()
    record_receipt_in_helicone(
        dict_target, receipt, attach_receipt=True, inputs={"api_key": DUMMY_KEY}, outputs=receipt
    )
    record_receipt_in_helicone(list_target, bad, attach_receipt=True, outputs=receipt)
    record_receipt_in_helicone(props_obj, receipt, attach_receipt=True)
    record_receipt_in_helicone(logger, None, attach_receipt=True)
    record_receipt_in_helicone(
        logger, bad, attach_receipt=True, extra_metadata={"authorization": DUMMY_HK}
    )

    logged = (
        snapshot(logger)
        + json.dumps(dict_target, default=str)
        + json.dumps(list_target, default=str)
        + json.dumps(props_obj.properties)
        + json.dumps(props_obj.metadata)
        + json.dumps(result.properties)
        + json.dumps(result.scores)
        + json.dumps(direct_result.properties)
        + json.dumps([r.content.decode() for r in sent])
        + json.dumps(
            {
                k: v
                for k, v in rec.requests[0]["headers"].items()
                if k.startswith("helicone-property")
            }
        )
        + json.dumps(rec.requests[0]["body"])
    )
    assert len(logger) >= 3
    assert logger.payloads()
    assert len(sent) == 1
    assert sent[0].headers["authorization"] == f"Bearer {DUMMY_HK}"
    for secret in (
        DUMMY_KEY,
        DUMMY_HK,
        "Bearer leaked-token",
        "internal-xyz",
        receipt["signature"],
        PUB_B64,
        bad["signature"],
    ):
        assert secret not in logged


def test_sanitize_metadata() -> None:
    out = sanitize_metadata(
        {"a": 1, "Authorization": "x", "nested": {"api-key": "y", "b": "Bearer abc"}, "sig": "z"}
    )
    assert out == {"a": 1, "nested": {"b": "[redacted]"}}


# ------------------------------------------------------- ledger and log
def test_jsonl_receipt_log(tmp_path: Any) -> None:
    path = tmp_path / "logs" / "receipts.jsonl"
    client = make_client(Recorder(), receipt_log_path=path)
    client.chat("a")
    client.chat("b")
    lines = path.read_text().strip().splitlines()
    assert len(lines) == 2
    row = json.loads(lines[0])
    assert row["receipt_sha256"] == compute_receipt_sha256(row["receipt"])
    assert verify_receipt(row["receipt"]).valid


def test_ledger_thread_safe() -> None:
    ledger = ReceiptLedger()
    client = make_client(Recorder(), ledger=ledger)
    threads = [threading.Thread(target=client.chat, args=(f"t{i}",)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(ledger) == 8
    assert len(client.helicone_logger) == 8


def test_ledger_returns_copies() -> None:
    client = make_client(Recorder())
    client.chat("a")
    last = client.last_receipt
    assert last is not None
    last["model"] = "changed"
    assert client.last_receipt is not None
    assert client.last_receipt["model"] != "changed"
    assert client.last_receipt_entry is not None
    assert len(client.receipts) == 1 and len(client.receipt_entries) == 1
    client.clear_receipts()
    assert client.last_receipt is None


def test_verify_receipt_cases() -> None:
    receipt = make_receipt()
    assert verify_receipt(receipt).valid
    assert verify_receipt(None).reason == "missing_receipt"
    bad = dict(receipt)
    bad["seq"] = 3
    assert not verify_receipt(bad).valid
    digest = compute_receipt_sha256(receipt)
    assert verify_receipt(receipt, expected_sha256=digest).valid
    assert not verify_receipt(receipt, expected_sha256="0" * 64).valid


# --------------------------------------------------------------- targets
def test_classify_target() -> None:
    assert classify_target(None) is None
    assert classify_target({}) == "dict"
    assert classify_target([]) == "list"
    assert classify_target(FallbackHeliconeLogger()) == "logger"
    assert classify_target(HeliconeLogClient("x")) == "http"

    class P:
        def __init__(self) -> None:
            self.metadata: dict[str, Any] = {}

    assert classify_target(P()) == "properties"


def test_duck_typed_loggers() -> None:
    class RecordOnly:
        def __init__(self) -> None:
            self.rows: list[Any] = []

        def record(self, entry: Any) -> str:
            self.rows.append(entry)
            return "row-1"

    target = RecordOnly()
    out = record_receipt_in_helicone(target, make_receipt())
    assert out.recorded and out.log_id == "row-1"

    class Failing:
        def log(self, entry: Any) -> None:
            raise RuntimeError("down")

    client = make_client(Recorder(), helicone_logger=Failing())
    result = client.chat("f")
    assert result.receipt_verified and result.logged is False


def test_http_log_client_failure_does_not_break_chat() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down")

    http_logger = HeliconeLogClient(
        DUMMY_HK, http_client=httpx.Client(transport=httpx.MockTransport(handler))
    )
    client = make_client(Recorder(), helicone_logger=http_logger)
    result = client.chat("f")
    assert result.receipt_verified and result.logged is False
    assert http_logger.failures == 1


def test_http_log_client_posts_entry() -> None:
    sent: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(500)

    http_logger = HeliconeLogClient(
        DUMMY_HK,
        log_url="https://logs.example.test/custom/v1/log",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    out = record_receipt_in_helicone(http_logger, make_receipt())
    assert out.recorded is False and http_logger.last_status == 500
    assert str(sent[0].url) == "https://logs.example.test/custom/v1/log"
    body = json.loads(sent[0].content)
    assert body["properties"]["idemcore.receipt.verified"] is True


async def test_async_http_log_client() -> None:
    sent: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200, json={})

    http_logger = HeliconeLogClient(
        DUMMY_HK, async_http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )
    client = make_client(Recorder(), helicone_logger=http_logger, attach_receipts=True)
    result = await client.achat("async http")
    assert result.logged is True
    assert len(sent) == 1
    body = json.loads(sent[0].content)
    assert body["scores"]["idemcore_receipt_verified"] == 1.0
    assert "payloads" in body


def test_custom_log_url_builds_http_logger() -> None:
    client = IdemcoreHeliconeClient(
        api_key=DUMMY_KEY, helicone_api_key=DUMMY_HK, helicone_log_url="https://logs.example.test/l"
    )
    assert isinstance(client.helicone_logger, HeliconeLogClient)
    assert client.helicone_logger.log_url == "https://logs.example.test/l"


def test_fallback_logger_helpers() -> None:
    logger = FallbackHeliconeLogger()
    logger.log({"properties": {"a": 1}})
    logger.record({"scores": {"s": 1.0}})
    assert len(logger.entries) == 2
    assert logger.properties[0] == {"a": 1}
    assert logger.scores[1] == {"s": 1.0}
    logger.clear()
    assert len(logger) == 0
