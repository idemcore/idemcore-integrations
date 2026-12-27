"""Mocked unit tests for idemcore-portkey (offline, no network)."""

from __future__ import annotations

import base64
import json
import subprocess
import sys
import threading
from typing import Any

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

import idemcore_portkey as ip
from idemcore_portkey import (
    AsyncIdemcorePortkeyClient,
    AsyncPortkeyFeedbackClient,
    FallbackPortkeyLogger,
    HttpResponse,
    IdemcoreAPIError,
    IdemcoreConfigError,
    IdemcorePortkeyClient,
    IdemcoreReceiptError,
    PortkeyFeedbackClient,
    ReceiptLedger,
    arecord_receipt_in_portkey,
    canonical_payload_path,
    classify_target,
    compute_receipt_sha256,
    metadata_header_value,
    record_receipt_in_portkey,
    redacted_receipt,
    sanitize_metadata,
    verify_receipt,
)
from idemcore_portkey import receipts as receipts_mod
from idemcore_portkey.receipts import canonical_receipt_bytes

KEY = Ed25519PrivateKey.generate()
PUB_B64 = base64.b64encode(KEY.public_key().public_bytes_raw()).decode()
OTHER_KEY = Ed25519PrivateKey.generate()
DUMMY_KEY = "test-idemcore-secret-value"
DUMMY_PK = "test-portkey-secret-value"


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
    """Sync transport callable standing in for the network."""

    def __init__(
        self,
        receipt: Any = "default",
        status: int = 200,
        header_receipt: bool = False,
        fail_times: int = 0,
        body: Any = None,
        response_trace: str | None = None,
        feedback_status: int = 200,
    ) -> None:
        self.requests: list[dict[str, Any]] = []
        self.receipt = make_receipt() if receipt == "default" else receipt
        self.status = status
        self.header_receipt = header_receipt
        self.fail_times = fail_times
        self.body = body
        self.response_trace = response_trace
        self.feedback_status = feedback_status
        self.lock = threading.Lock()
        self.raise_times = 0

    @property
    def chat_requests(self) -> list[dict[str, Any]]:
        return [r for r in self.requests if r["url"].endswith("/chat/completions")]

    @property
    def feedback_requests(self) -> list[dict[str, Any]]:
        return [r for r in self.requests if r["url"].endswith("/feedback")]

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
            index = len(self.chat_requests)
        if url.endswith("/feedback"):
            return HttpResponse(self.feedback_status, {}, b'{"status":"success"}')
        if index <= self.fail_times:
            return HttpResponse(503, {}, b'{"error":{"message":"busy"}}')
        if self.status != 200:
            return HttpResponse(self.status, {}, b'{"error":{"message":"boom"}}')
        if self.body is not None:
            raw = self.body if isinstance(self.body, bytes) else str(self.body).encode()
            return HttpResponse(200, {}, raw)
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
        resp_headers: dict[str, str] = {}
        if self.response_trace:
            resp_headers["X-Portkey-Trace-Id"] = self.response_trace
        if self.receipt is not None:
            if self.header_receipt:
                resp_headers["x-idemcore-receipt"] = json.dumps(self.receipt)
            else:
                payload["idemcore_receipt"] = self.receipt
        return HttpResponse(200, resp_headers, json.dumps(payload).encode())


def make_client(recorder: Any, **kwargs: Any) -> IdemcorePortkeyClient:
    kwargs.setdefault("api_key", DUMMY_KEY)
    kwargs.setdefault("max_retries", 2)
    kwargs.setdefault("transport", recorder)
    kwargs.setdefault("portkey_logger", FallbackPortkeyLogger())
    return IdemcorePortkeyClient(**kwargs)


def make_async_client(recorder: Any, **kwargs: Any) -> AsyncIdemcorePortkeyClient:
    kwargs.setdefault("api_key", DUMMY_KEY)
    kwargs.setdefault("max_retries", 2)
    kwargs.setdefault("transport", recorder)
    kwargs.setdefault("portkey_logger", FallbackPortkeyLogger())
    return AsyncIdemcorePortkeyClient(**kwargs)


def snapshot(obj: Any) -> str:
    if hasattr(obj, "to_dict"):
        obj = obj.to_dict()
    return json.dumps(obj, default=str, sort_keys=True)


# ------------------------------------------------------------------ package
def test_version_and_exports() -> None:
    assert ip.__version__ == "0.1.0"
    for name in (
        "IdemcorePortkeyClient",
        "AsyncIdemcorePortkeyClient",
        "record_receipt_in_portkey",
        "PortkeyFeedbackClient",
        "AsyncPortkeyFeedbackClient",
        "FallbackPortkeyLogger",
        "ReceiptLedger",
        "verify_receipt",
    ):
        assert name in ip.__all__
        assert hasattr(ip, name)


def test_api_key_required(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("IDEMCORE_API_KEY", raising=False)
    with pytest.raises(IdemcoreConfigError):
        IdemcorePortkeyClient()


def test_api_key_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("IDEMCORE_API_KEY", DUMMY_KEY)
    monkeypatch.delenv("PORTKEY_API_KEY", raising=False)
    client = IdemcorePortkeyClient()
    assert client.mode == "direct"
    assert isinstance(client.portkey_logger, FallbackPortkeyLogger)


def test_portkey_key_from_env_selects_feedback_client(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("IDEMCORE_API_KEY", DUMMY_KEY)
    monkeypatch.setenv("PORTKEY_API_KEY", DUMMY_PK)
    client = IdemcorePortkeyClient()
    assert isinstance(client.portkey_logger, PortkeyFeedbackClient)
    assert DUMMY_PK not in repr(client.portkey_logger)
    aclient = AsyncIdemcorePortkeyClient()
    assert isinstance(aclient.portkey_logger, AsyncPortkeyFeedbackClient)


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
    payload = client.build_payload("hi", temperature=0, extra_body={"temperature": 0.0})
    assert payload["temperature"] == 0.0


def test_proxy_requires_portkey_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PORTKEY_API_KEY", raising=False)
    with pytest.raises(IdemcoreConfigError):
        make_client(Recorder(), mode="proxy")


# ------------------------------------------------------------------ direct
def test_direct_sync_records_metadata_and_feedback() -> None:
    rec = Recorder()
    logger = FallbackPortkeyLogger()
    client = make_client(rec, portkey_logger=logger)
    result = client.chat("hello")
    assert result.content == "answer: hello"
    assert result.mode == "direct"
    req = rec.requests[0]
    assert req["url"] == "https://api.idemcore.net/v1/chat/completions"
    assert req["headers"]["authorization"] == f"Bearer {DUMMY_KEY}"
    assert "x-portkey-api-key" not in req["headers"]
    assert req["body"]["temperature"] == 0.0
    assert req["body"]["model"] == "qwen3-30b-a3b-fp8"
    assert result.receipt_verified
    assert len(logger) == 1
    entry = logger.entries[0]
    md = entry["metadata"]
    assert md["idemcore.receipt.present"] is True
    assert md["idemcore.receipt.verified"] is True
    assert md["idemcore.receipt.sha256"] == compute_receipt_sha256(result.receipt)
    assert md["idemcore.receipt.key_id"] == "idemcore-key-1"
    assert "idemcore.receipt.reason" not in md
    assert md["idemcore_receipt_verified"] == 1
    fb = entry["feedback"]
    assert fb["value"] == 1 and fb["weight"] == 1.0
    assert fb["metadata"]["idemcore.receipt.verified"] is True
    assert result.score_value == 1
    assert result.recorded
    assert len(client.ledger) == 1


async def test_direct_async_records() -> None:
    rec = Recorder()
    logger = FallbackPortkeyLogger()
    client = make_async_client(rec, portkey_logger=logger)
    result = await client.chat("hello async")
    assert result.content == "answer: hello async"
    result2 = await client.achat("again")
    assert result2.content == "answer: again"
    assert len(logger) == 2
    assert logger.feedbacks[0]["value"] == 1


async def test_async_transport_injection() -> None:
    rec = Recorder()
    calls: list[str] = []

    async def atransport(method: str, url: str, headers: Any, body: Any, timeout: float) -> Any:
        calls.append(url)
        return rec(method, url, headers, body, timeout)

    client = make_async_client(rec, async_transport=atransport, transport=None)
    result = await client.achat("at")
    assert result.receipt_verified
    assert calls == ["https://api.idemcore.net/v1/chat/completions"]


@pytest.mark.parametrize("model", list(ip.SUPPORTED_MODELS))
def test_all_models_supported(model: str) -> None:
    rec = Recorder()
    client = make_client(rec, model=model)
    client.chat("m")
    assert rec.requests[0]["body"]["model"] == model


def test_three_models() -> None:
    assert ip.SUPPORTED_MODELS == (
        "qwen3-30b-a3b-fp8",
        "qwen3-coder-30b-a3b-fp8",
        "qwen3-vl-30b-a3b-fp8",
    )
    assert ip.DEFAULT_MODEL == "qwen3-30b-a3b-fp8"


def test_per_call_model_override() -> None:
    rec = Recorder()
    client = make_client(rec)
    client.chat("m", model="qwen3-vl-30b-a3b-fp8")
    assert rec.requests[0]["body"]["model"] == "qwen3-vl-30b-a3b-fp8"
    with pytest.raises(IdemcoreConfigError):
        client.chat("m", model="nope")


def test_message_forms_and_options() -> None:
    rec = Recorder()
    client = make_client(rec, system_prompt="sys")
    client.chat([{"role": "user", "content": [{"type": "text", "text": "parts"}]}], stop="x")
    body = rec.requests[0]["body"]
    assert body["messages"][0] == {"role": "system", "content": "sys"}
    assert body["messages"][1]["content"] == "parts"
    assert body["stop"] == "x"
    client.chat({"role": "user", "content": "one"}, max_tokens=5, extra_body={"seed_x": 1})
    assert rec.requests[1]["body"]["max_tokens"] == 5
    client.chat(["a", {"role": "assistant", "content": "b"}])
    with pytest.raises(IdemcoreConfigError):
        client.build_payload([123])


def test_custom_base_url() -> None:
    rec = Recorder()
    client = make_client(rec, base_url="https://api.example.test/v1/")
    client.chat("c")
    assert rec.requests[0]["url"] == "https://api.example.test/v1/chat/completions"


def test_header_receipt_extracted() -> None:
    rec = Recorder(header_receipt=True)
    result = make_client(rec).chat("h")
    assert result.receipt_verified


def test_retry_on_503() -> None:
    rec = Recorder(fail_times=2)
    result = make_client(rec).chat("r")
    assert result.receipt_verified
    assert len(rec.requests) == 3


def test_retry_on_transport_error() -> None:
    rec = Recorder()
    rec.raise_times = 1
    result = make_client(rec).chat("r")
    assert result.receipt_verified


def test_transport_error_exhausted() -> None:
    rec = Recorder()
    rec.raise_times = 5
    with pytest.raises(IdemcoreAPIError):
        make_client(rec, max_retries=1).chat("r")


async def test_async_retry_on_503() -> None:
    rec = Recorder(fail_times=1)
    result = await make_async_client(rec).achat("r")
    assert result.receipt_verified
    assert len(rec.requests) == 2


async def test_async_transport_error_exhausted() -> None:
    rec = Recorder()
    rec.raise_times = 5
    with pytest.raises(IdemcoreAPIError):
        await make_async_client(rec, max_retries=0).achat("r")


def test_api_error_raises() -> None:
    rec = Recorder(status=401)
    with pytest.raises(IdemcoreAPIError) as info:
        make_client(rec).chat("e")
    assert info.value.status_code == 401


def test_invalid_json_raises() -> None:
    rec = Recorder(body=b"not json")
    with pytest.raises(IdemcoreAPIError):
        make_client(rec).chat("e")
    rec = Recorder(body=b"[1, 2]")
    with pytest.raises(IdemcoreAPIError):
        make_client(rec).chat("e")


def test_tuple_transport_response() -> None:
    inner = Recorder()

    def tuple_transport(*args: Any) -> Any:
        r = inner(*args)
        return (r.status_code, r.headers, r.content.decode())

    result = make_client(inner, transport=tuple_transport).chat("t")
    assert result.receipt_verified


def test_bad_transport_response() -> None:
    with pytest.raises(IdemcoreAPIError):
        make_client(Recorder(), transport=lambda *a: "bad", max_retries=0).chat("t")


async def test_context_managers() -> None:
    with make_client(Recorder()) as client:
        assert client.chat("c").receipt_verified
    async with make_async_client(Recorder()) as aclient:
        assert (await aclient.achat("c")).receipt_verified


# ------------------------------------------------------------------- proxy
def test_proxy_headers_sent() -> None:
    rec = Recorder(response_trace="trace-resp")
    logger = FallbackPortkeyLogger()
    client = make_client(
        rec,
        mode="proxy",
        portkey_api_key=DUMMY_PK,
        portkey_logger=logger,
        metadata={"team": "evals", "api_key": DUMMY_KEY},
        portkey_config={"retry": {"attempts": 1}},
    )
    result = client.chat("p", metadata={"step": 2, "flag": True}, trace_id="trace-req")
    req = rec.requests[0]
    assert req["url"] == "https://api.portkey.ai/v1/chat/completions"
    h = req["headers"]
    assert h["x-portkey-api-key"] == DUMMY_PK
    assert h["x-portkey-provider"] == "custom"
    assert h["x-portkey-custom-host"] == "https://api.idemcore.net/v1"
    assert h["x-portkey-trace-id"] == "trace-req"
    assert h["authorization"] == f"Bearer {DUMMY_KEY}"
    md = json.loads(h["x-portkey-metadata"])
    assert md["team"] == "evals" and md["step"] == 2 and md["flag"] is True
    assert md["idemcore.temperature"] == 0.0
    assert "api_key" not in md
    assert json.loads(h["x-portkey-config"]) == {"retry": {"attempts": 1}}
    assert result.mode == "proxy"
    assert result.trace_id == "trace-resp"
    assert len(logger) == 1
    entry = logger.entries[0]
    assert entry["trace_id"] == "trace-resp"
    assert entry["feedback"]["trace_id"] == "trace-resp"
    assert entry["metadata"]["idemcore.receipt.verified"] is True
    assert entry["metadata"]["team"] == "evals"
    assert entry["metadata"]["idemcore_receipt_verified"] == 1


def test_proxy_auto_trace_id() -> None:
    rec = Recorder()
    client = make_client(rec, use_proxy=True, portkey_api_key=DUMMY_PK, trace_id=None)
    r1 = client.chat("a")
    r2 = client.chat("b")
    t1 = rec.chat_requests[0]["headers"]["x-portkey-trace-id"]
    t2 = rec.chat_requests[1]["headers"]["x-portkey-trace-id"]
    assert t1 and t2 and t1 != t2
    assert r1.trace_id == t1 and r2.trace_id == t2
    assert "x-portkey-config" not in rec.chat_requests[0]["headers"]


def test_proxy_client_trace_id_default() -> None:
    rec = Recorder()
    client = make_client(rec, use_proxy=True, portkey_api_key=DUMMY_PK, trace_id="fixed")
    client.chat("a")
    assert rec.chat_requests[0]["headers"]["x-portkey-trace-id"] == "fixed"


async def test_proxy_async() -> None:
    rec = Recorder(response_trace="trace-async")
    logger = FallbackPortkeyLogger()
    client = make_async_client(rec, use_proxy=True, portkey_api_key=DUMMY_PK, portkey_logger=logger)
    result = await client.achat("pa")
    assert rec.requests[0]["url"].startswith("https://api.portkey.ai/v1/")
    assert rec.requests[0]["headers"]["x-portkey-provider"] == "custom"
    assert result.trace_id == "trace-async"
    assert logger.entries[0]["trace_id"] == "trace-async"


def test_custom_gateway_url_enables_proxy() -> None:
    rec = Recorder()
    client = make_client(
        rec, portkey_gateway_url="https://gw.example.test/v1", portkey_api_key=DUMMY_PK
    )
    assert client.mode == "proxy"
    result = client.chat("c", portkey_config="pc-config-id")
    assert rec.requests[0]["url"] == "https://gw.example.test/v1/chat/completions"
    assert rec.requests[0]["headers"]["x-portkey-config"] == "pc-config-id"
    assert result.trace_id is not None
    assert isinstance(client.portkey_logger, FallbackPortkeyLogger)


def test_post_call_record_after_proxy() -> None:
    rec = Recorder(response_trace="trace-post")
    client = make_client(rec, mode="proxy", portkey_api_key=DUMMY_PK)
    result = client.chat("post")
    target = FallbackPortkeyLogger()
    outcome = client.record_receipt(result.receipt, trace_id=result.trace_id, target=target)
    assert outcome.valid
    assert target.entries[0]["trace_id"] == "trace-post"
    target2 = FallbackPortkeyLogger()
    client.record_receipt(result.receipt, target=target2)
    assert "trace_id" not in target2.entries[0]


async def test_async_post_call_record_after_proxy() -> None:
    rec = Recorder(response_trace="trace-apost")
    client = make_async_client(rec, mode="proxy", portkey_api_key=DUMMY_PK)
    result = await client.achat("post")
    target = FallbackPortkeyLogger()
    outcome = await client.record_receipt(result.receipt, trace_id=result.trace_id, target=target)
    assert outcome.valid
    assert target.entries[0]["trace_id"] == "trace-apost"


def test_metadata_header_sanitization() -> None:
    text = metadata_header_value(
        {"a": "x\ny", "token": "t", "n": DUMMY_PK, "obj": {"k": 1}}, secrets=[DUMMY_PK]
    )
    parsed = json.loads(text)
    assert "token" not in parsed
    assert DUMMY_PK not in text
    assert parsed["obj"] == {"k": 1}


# ---------------------------------------------------------- failures/strict
def test_missing_receipt_records_zero_feedback() -> None:
    rec = Recorder(receipt=None)
    logger = FallbackPortkeyLogger()
    result = make_client(rec, portkey_logger=logger).chat("m")
    assert not result.receipt_verified
    md = logger.entries[0]["metadata"]
    assert md["idemcore.receipt.present"] is False
    assert md["idemcore.receipt.verified"] is False
    assert md["idemcore.receipt.reason"] == "missing_receipt"
    assert logger.entries[0]["feedback"]["value"] == 0
    assert result.score_value == 0


def test_tampered_receipt_records_reason() -> None:
    bad = make_receipt()
    bad["seq"] = 99
    logger = FallbackPortkeyLogger()
    make_client(Recorder(receipt=bad), portkey_logger=logger).chat("t")
    md = logger.entries[0]["metadata"]
    assert md["idemcore.receipt.verified"] is False
    assert md["idemcore.receipt.reason"] == "invalid_signature"
    assert md["idemcore_receipt_verified"] == 0


def test_malformed_receipt_records_zero() -> None:
    bad = make_receipt()
    bad["signature"] = "!!!"
    logger = FallbackPortkeyLogger()
    make_client(Recorder(receipt=bad), portkey_logger=logger).chat("t")
    assert logger.entries[0]["metadata"]["idemcore.receipt.reason"] == "invalid_signature_encoding"


def test_wrong_public_key_fails() -> None:
    other = base64.b64encode(OTHER_KEY.public_key().public_bytes_raw()).decode()
    result = make_client(Recorder(), public_key=other).chat("w")
    assert not result.receipt_verified


def test_strict_mode_records_then_raises() -> None:
    logger = FallbackPortkeyLogger()
    client = make_client(Recorder(receipt=None), portkey_logger=logger, strict_receipts=True)
    with pytest.raises(IdemcoreReceiptError):
        client.chat("s")
    assert len(logger) == 1
    assert logger.entries[0]["feedback"]["value"] == 0
    assert logger.entries[0]["metadata"]["idemcore.receipt.reason"] == "missing_receipt"


async def test_async_strict_missing_receipt_raises() -> None:
    logger = FallbackPortkeyLogger()
    client = make_async_client(Recorder(receipt=None), portkey_logger=logger, strict_receipts=True)
    with pytest.raises(IdemcoreReceiptError):
        await client.achat("s")
    assert logger.entries[0]["feedback"]["value"] == 0


def test_strict_mode_passes_on_valid_receipt() -> None:
    assert make_client(Recorder(), strict_receipts=True).chat("s").receipt_verified


def test_strict_proxy_mode_records_then_raises() -> None:
    logger = FallbackPortkeyLogger()
    bad = make_receipt()
    bad["signature"] = base64.b64encode(b"\x00" * 64).decode()
    client = make_client(
        Recorder(receipt=bad),
        mode="proxy",
        portkey_api_key=DUMMY_PK,
        portkey_logger=logger,
        strict_receipts=True,
    )
    with pytest.raises(IdemcoreReceiptError):
        client.chat("s")
    assert logger.entries[0]["metadata"]["idemcore_receipt_verified"] == 0


def test_helper_strict_records_then_raises() -> None:
    logger = FallbackPortkeyLogger()
    with pytest.raises(IdemcoreReceiptError):
        record_receipt_in_portkey(logger, None, strict_receipts=True)
    assert len(logger) == 1


async def test_async_helper_strict() -> None:
    logger = FallbackPortkeyLogger()
    with pytest.raises(IdemcoreReceiptError):
        await arecord_receipt_in_portkey(logger, None, strict_receipts=True)
    assert len(logger) == 1
    ok = await arecord_receipt_in_portkey(logger, make_receipt())
    assert ok.valid


def test_verify_disabled_records_unverified() -> None:
    logger = FallbackPortkeyLogger()
    make_client(Recorder(), portkey_logger=logger, verify_receipts=False).chat("v")
    md = logger.entries[0]["metadata"]
    assert md["idemcore.receipt.verified"] is False
    assert "idemcore_receipt_verified" not in md


# ---------------------------------------------------------------- payloads
def test_payload_stored_redacted() -> None:
    receipt = make_receipt(compute_node="node-secret")
    logger = FallbackPortkeyLogger()
    result = make_client(
        Recorder(receipt=receipt), portkey_logger=logger, attach_receipts=True
    ).chat("p")
    digest = compute_receipt_sha256(receipt)
    path = f"receipts/{digest}.json"
    assert result.payload_path == path
    stored = logger.payloads()
    content = next(v for k, v in stored.items() if k.endswith(path))
    text = json.dumps(content)
    assert "signature" not in content and "public_key" not in content
    assert receipt["signature"] not in text and PUB_B64 not in text
    assert "node-secret" not in text
    assert content["key_id"] == "idemcore-key-1"


def test_no_payload_by_default() -> None:
    logger = FallbackPortkeyLogger()
    result = make_client(Recorder(), portkey_logger=logger).chat("p")
    assert result.payload_path is None
    assert logger.payloads() == {}


def test_redacted_receipt_helper() -> None:
    receipt = make_receipt(authorization="Bearer abc")
    out = redacted_receipt(receipt)
    assert "signature" not in out and "public_key" not in out and "authorization" not in out
    assert canonical_payload_path("xyz") is None
    assert canonical_payload_path(compute_receipt_sha256(receipt)).startswith("receipts/")


# ---------------------------------------------------------------- leakage
def test_no_api_key_or_secret_leakage() -> None:
    receipt = make_receipt(
        authorization="Bearer leaked-token",
        api_key=DUMMY_KEY,
        portkey_api_key=DUMMY_PK,
        compute_backend="internal-xyz",
    )
    logger = FallbackPortkeyLogger()
    rec = Recorder(receipt=receipt, response_trace="trace-leak")
    client = make_client(
        rec,
        mode="proxy",
        portkey_api_key=DUMMY_PK,
        portkey_logger=logger,
        attach_receipts=True,
        metadata={"note": f"Bearer {DUMMY_PK}", "portkey_api_key": DUMMY_PK},
    )
    result = client.chat("leak", metadata={"api_key": DUMMY_KEY, "n2": DUMMY_KEY, "p2": DUMMY_PK})

    # HTTP feedback path
    fb = Recorder(receipt=receipt)
    fb_client = PortkeyFeedbackClient(DUMMY_PK, transport=fb)
    direct = make_client(Recorder(receipt=receipt), portkey_logger=fb_client, attach_receipts=True)
    direct_result = direct.chat("leak http", metadata={"token": DUMMY_PK})

    bad = make_receipt()
    bad["signature"] = base64.b64encode(b"\x00" * 64).decode()
    dict_target: dict[str, Any] = {}
    list_target: list[Any] = []

    class Meta:
        def __init__(self) -> None:
            self.properties: dict[str, Any] = {}
            self.metadata: dict[str, Any] = {}

    meta_obj = Meta()
    calls: list[Any] = []
    record_receipt_in_portkey(
        dict_target, receipt, attach_receipt=True, inputs={"api_key": DUMMY_KEY}, outputs=receipt
    )
    record_receipt_in_portkey(list_target, bad, attach_receipt=True, outputs=receipt)
    record_receipt_in_portkey(meta_obj, receipt, attach_receipt=True)
    record_receipt_in_portkey(logger, None, attach_receipt=True)
    record_receipt_in_portkey(
        logger, bad, attach_receipt=True, extra_metadata={"authorization": DUMMY_PK}
    )
    record_receipt_in_portkey(calls.append, receipt, attach_receipt=True, secrets=[DUMMY_KEY])

    sent_feedback = fb.feedback_requests
    logged = (
        snapshot(logger)
        + json.dumps(dict_target, default=str)
        + json.dumps(list_target, default=str)
        + json.dumps(meta_obj.properties)
        + json.dumps(meta_obj.metadata)
        + json.dumps(calls, default=str)
        + json.dumps(result.portkey_metadata)
        + json.dumps(result.feedback)
        + json.dumps(direct_result.portkey_metadata)
        + json.dumps([r["body"] for r in sent_feedback])
        + rec.chat_requests[0]["headers"].get("x-portkey-metadata", "")
        + json.dumps(rec.chat_requests[0]["body"])
    )
    assert len(logger) >= 3
    assert logger.payloads()
    assert len(sent_feedback) == 1
    assert sent_feedback[0]["headers"]["x-portkey-api-key"] == DUMMY_PK
    assert "authorization" not in sent_feedback[0]["headers"]
    for secret in (
        DUMMY_KEY,
        DUMMY_PK,
        "Bearer leaked-token",
        "internal-xyz",
        receipt["signature"],
        PUB_B64,
        bad["signature"],
    ):
        assert secret not in logged


def test_sanitize_metadata() -> None:
    out = sanitize_metadata(
        {
            "a": 1,
            "Authorization": "x",
            "nested": {"api-key": "y", "b": "Bearer abc", "password": "p", "secret": "s"},
            "sig": "z",
            "token": "t",
        }
    )
    assert out == {"a": 1, "nested": {"b": "[redacted]"}}


def test_api_error_detail_redacts_keys() -> None:
    def transport(*args: Any) -> Any:
        return HttpResponse(400, {}, json.dumps({"error": f"bad {DUMMY_KEY}"}).encode())

    with pytest.raises(IdemcoreAPIError) as info:
        make_client(Recorder(), transport=transport).chat("e")
    assert DUMMY_KEY not in str(info.value)


# ------------------------------------------------------- ledger and log
def test_jsonl_receipt_log(tmp_path: Any) -> None:
    path = tmp_path / "logs" / "receipts.jsonl"
    client = make_client(Recorder(), receipt_log_path=path)
    client.chat("j")
    client.chat("j2")
    lines = path.read_text().strip().splitlines()
    assert len(lines) == 2
    assert "signature" in json.loads(lines[0])["receipt"]


def test_ledger_thread_safe() -> None:
    ledger = ReceiptLedger()
    threads = [
        threading.Thread(target=lambda i=i: ledger.record(make_receipt(i))) for i in range(20)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(ledger) == 20


def test_ledger_returns_copies() -> None:
    client = make_client(Recorder())
    client.chat("l")
    last = client.last_receipt
    assert last is not None
    last["seq"] = -1
    assert client.last_receipt["seq"] == 1
    assert len(client.receipts) == 1
    assert client.ledger.last_receipt_entry is not None
    assert len(client.ledger.receipt_entries) == 1
    client.clear_receipts()
    assert client.last_receipt is None
    assert ReceiptLedger().last_receipt_entry is None


def test_verify_receipt_cases() -> None:
    receipt = make_receipt()
    assert verify_receipt(receipt).valid
    assert verify_receipt(receipt, expected_sha256=compute_receipt_sha256(receipt)).valid
    assert verify_receipt(receipt, expected_sha256="0" * 64).reason == "sha256_mismatch"
    assert verify_receipt(None).reason == "missing_receipt"
    no_sig = {k: v for k, v in receipt.items() if k != "signature"}
    assert verify_receipt(no_sig).reason == "missing_signature"
    no_key = {k: v for k, v in receipt.items() if k != "public_key"}
    assert verify_receipt(no_key).reason == "missing_public_key"
    assert verify_receipt({**receipt, "public_key": "zz"}).reason == "invalid_public_key"


# ----------------------------------------------------------------- targets
def test_classify_target() -> None:
    assert classify_target(None) is None
    assert classify_target(PortkeyFeedbackClient()) == "http"
    assert classify_target({}) == "dict"
    assert classify_target([]) == "list"
    assert classify_target(FallbackPortkeyLogger()) == "logger"
    assert classify_target(lambda e: None) == "callable"

    class M:
        metadata: dict[str, Any]

        def __init__(self) -> None:
            self.metadata = {}

    assert classify_target(M()) == "properties"
    assert classify_target(object()) is None


def test_duck_typed_loggers() -> None:
    receipt = make_receipt()

    class KwLogger:
        def __init__(self) -> None:
            self.seen: list[Any] = []

        def record(self, entry: Any = None) -> str:
            if entry is None:
                raise TypeError("entry required")
            self.seen.append(entry)
            return "kw-id"

    class Failing:
        def log(self, entry: Any) -> None:
            raise RuntimeError("nope")

    kw = KwLogger()
    out = record_receipt_in_portkey(kw, receipt)
    assert out.recorded and out.log_id == "kw-id"
    assert not record_receipt_in_portkey(Failing(), receipt).recorded
    got: list[Any] = []
    assert record_receipt_in_portkey(got.append, receipt).recorded
    assert len(got) == 1
    d: dict[str, Any] = {}
    record_receipt_in_portkey(d, receipt)
    assert d["logs"] and d["metadata"]["idemcore.receipt.verified"] is True
    lst: list[Any] = []
    record_receipt_in_portkey(lst, receipt)
    assert len(lst) == 1
    assert record_receipt_in_portkey(None, receipt).recorded is False


def test_fallback_logger_helpers() -> None:
    logger = FallbackPortkeyLogger()
    logger.add_feedback({"metadata": {"a": 1}, "feedback": {"value": 1}})
    assert logger.metadata == [{"a": 1}]
    assert logger.feedbacks == [{"value": 1}]
    assert logger.logs == logger.entries
    assert "entries" in logger.to_dict()
    assert "FallbackPortkeyLogger" in repr(logger)
    logger.clear()
    assert len(logger) == 0


def test_feedback_client_posts_feedback() -> None:
    rec = Recorder()
    fb = PortkeyFeedbackClient(DUMMY_PK, transport=rec)
    out = record_receipt_in_portkey(fb, make_receipt(), trace_id="tr-1", attach_receipt=True)
    assert out.recorded
    sent = rec.feedback_requests[0]
    assert sent["url"] == "https://api.portkey.ai/v1/feedback"
    assert sent["method"] == "POST"
    assert sent["headers"]["x-portkey-api-key"] == DUMMY_PK
    body = sent["body"]
    assert body["trace_id"] == "tr-1"
    assert body["value"] == 1 and body["weight"] == 1.0
    assert body["metadata"]["idemcore.receipt.verified"] is True
    assert out.payload_written


def test_feedback_client_failure_does_not_break_chat() -> None:
    rec = Recorder(feedback_status=500)
    fb = PortkeyFeedbackClient(DUMMY_PK, transport=rec)
    result = make_client(rec, portkey_logger=fb).chat("f")
    assert result.receipt_verified
    assert result.recorded is False
    assert fb.failures == 1 and fb.last_status == 500

    def broken(*args: Any) -> Any:
        raise OSError("down")

    fb2 = PortkeyFeedbackClient(DUMMY_PK, transport=broken)
    assert fb2.log({"feedback": {"value": 0}}) is False


async def test_async_http_feedback_client() -> None:
    rec = Recorder()
    fb = AsyncPortkeyFeedbackClient(DUMMY_PK, transport=rec)
    client = make_async_client(rec, portkey_logger=fb, attach_receipts=True)
    result = await client.achat("af")
    assert result.recorded
    body = rec.feedback_requests[0]["body"]
    assert body["value"] == 1
    assert rec.feedback_requests[0]["headers"]["x-portkey-api-key"] == DUMMY_PK

    async def atransport(*args: Any) -> Any:
        return rec(*args)

    fb2 = AsyncPortkeyFeedbackClient(
        DUMMY_PK, gateway_url="https://gw.example.test/v1", async_transport=atransport
    )
    out = await arecord_receipt_in_portkey(fb2, make_receipt(), trace_id="t2")
    assert out.recorded
    assert rec.feedback_requests[-1]["url"] == "https://gw.example.test/v1/feedback"

    async def broken(*args: Any) -> Any:
        raise OSError("down")

    fb3 = AsyncPortkeyFeedbackClient(DUMMY_PK, async_transport=broken)
    assert await fb3.alog({"metadata": {}}) is False


def test_default_feedback_client_when_portkey_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PORTKEY_API_KEY", DUMMY_PK)
    rec = Recorder()
    client = IdemcorePortkeyClient(api_key=DUMMY_KEY, transport=rec)
    result = client.chat("d")
    assert result.recorded
    assert len(rec.feedback_requests) == 1


async def test_async_default_feedback_client(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PORTKEY_API_KEY", DUMMY_PK)
    rec = Recorder()
    client = AsyncIdemcorePortkeyClient(api_key=DUMMY_KEY, transport=rec)
    result = await client.achat("d")
    assert result.recorded
    assert len(rec.feedback_requests) == 1


def test_stdlib_urllib_transport_local_server() -> None:
    import http.server

    receipt = make_receipt()

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode())
            if self.path.endswith("/feedback"):
                data = b'{"status":"success"}'
            else:
                data = json.dumps(
                    {
                        "id": "chatcmpl-local",
                        "model": body["model"],
                        "choices": [{"message": {"content": "local"}, "finish_reason": "stop"}],
                        "idemcore_receipt": receipt,
                    }
                ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args: Any) -> None:
            return

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{server.server_address[1]}/v1"
        client = IdemcorePortkeyClient(api_key=DUMMY_KEY, base_url=base)
        assert client.chat("u").content == "local"
        fb = PortkeyFeedbackClient(DUMMY_PK, gateway_url=base)
        assert fb.log({"feedback": {"value": 1, "weight": 1.0}}) is True
    finally:
        server.shutdown()
        server.server_close()


def test_urllib_transport_connection_error() -> None:
    from idemcore_portkey._http import TransportError, urllib_transport

    with pytest.raises(TransportError):
        urllib_transport("POST", "http://127.0.0.1:9/x", {}, b"{}", 2.0)


# ------------------------------------------------------ optional crypto
def test_stdlib_without_cryptography(monkeypatch: pytest.MonkeyPatch) -> None:
    receipt = make_receipt()
    digest = compute_receipt_sha256(receipt)
    monkeypatch.setattr(receipts_mod, "_CRYPTOGRAPHY_AVAILABLE", False)
    assert receipts_mod.cryptography_available() is False
    res = verify_receipt(receipt, expected_sha256=digest)
    assert not res.valid
    assert res.reason == "signature_verification_unavailable"
    assert res.hash_verified is True
    assert res.receipt_sha256 == digest
    assert verify_receipt(receipt, expected_sha256="0" * 64).reason == "sha256_mismatch"
    logger = FallbackPortkeyLogger()
    out = record_receipt_in_portkey(logger, receipt)
    assert out.metadata["idemcore.receipt.reason"] == "signature_verification_unavailable"
    assert out.feedback["value"] == 0


def test_pure_stdlib_import_in_subprocess() -> None:
    code = (
        "import sys\n"
        "class Block:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name.split('.')[0] in ('cryptography', 'httpx', 'requests'):\n"
        "            raise ImportError(name)\n"
        "        return None\n"
        "sys.meta_path.insert(0, Block())\n"
        "import idemcore_portkey as p\n"
        "r = {'a': 1, 'signature': 'A' * 86}\n"
        "d = p.compute_receipt_sha256(r)\n"
        "res = p.verify_receipt(r, expected_sha256=d)\n"
        "assert res.hash_verified and res.reason == 'signature_verification_unavailable', res\n"
        "lg = p.FallbackPortkeyLogger()\n"
        "p.record_receipt_in_portkey(lg, r)\n"
        "assert len(lg) == 1\n"
        "p.IdemcorePortkeyClient(api_key='k')\n"
        "p.AsyncIdemcorePortkeyClient(api_key='k')\n"
        "assert not p.cryptography_available()\n"
        "print('stdlib-ok')\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert "stdlib-ok" in proc.stdout
