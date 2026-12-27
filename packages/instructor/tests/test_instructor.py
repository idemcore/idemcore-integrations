"""Mocked unit tests for idemcore-instructor."""

from __future__ import annotations

import base64
import json
import threading
from typing import Any

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from instructor import Mode
from pydantic import BaseModel, field_validator

import idemcore_instructor as ii
from idemcore_instructor import (
    AsyncIdemcoreInstructorClient,
    IdemcoreConfigError,
    IdemcoreInstructorClient,
    ReceiptLedger,
    async_from_idemcore,
    compute_receipt_sha256,
    from_idemcore,
    verify_receipt,
)
from idemcore_instructor.receipts import canonical_receipt_bytes

KEY = Ed25519PrivateKey.generate()
PUB_B64 = base64.b64encode(KEY.public_key().public_bytes_raw()).decode()


def make_receipt(n: int, **extra: Any) -> dict[str, Any]:
    payload = {"model": "qwen3-30b-a3b-fp8", "seq": n, "output_sha256": f"{n:064x}", **extra}
    sig = KEY.sign(canonical_receipt_bytes(payload))
    return {**payload, "signature": base64.b64encode(sig).decode()}


class User(BaseModel):
    name: str
    age: int

    @field_validator("age")
    @classmethod
    def non_negative(cls, v: int) -> int:
        if v < 0:
            raise ValueError("age must be non-negative")
        return v


class Recorder:
    def __init__(self, responses: list[dict[str, Any]], mode: str = "tools") -> None:
        self.responses = responses
        self.mode = mode
        self.requests: list[dict[str, Any]] = []
        self.paths: list[str] = []

    def _body(self, req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        self.requests.append(body)
        self.paths.append(req.url.path)
        spec = self.responses[min(len(self.requests) - 1, len(self.responses) - 1)]
        if "status" in spec:
            return httpx.Response(spec["status"], json={"error": {"message": "boom"}})
        n = len(self.requests)
        args = json.dumps(spec["args"])
        msg: dict[str, Any] = {"role": "assistant", "content": None}
        finish = "tool_calls"
        if self.mode == "tools":
            msg["tool_calls"] = [
                {
                    "id": f"call_{n}",
                    "type": "function",
                    "function": {"name": "User", "arguments": args},
                }
            ]
        else:
            msg["content"] = args
            finish = "stop"
        payload: dict[str, Any] = {
            "id": f"chatcmpl-{n}",
            "object": "chat.completion",
            "created": 1,
            "model": body.get("model"),
            "choices": [{"index": 0, "finish_reason": finish, "message": msg}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7},
        }
        if spec.get("receipt", True):
            payload["idemcore_receipt"] = make_receipt(n)
            payload["receipt_sha256"] = compute_receipt_sha256(payload["idemcore_receipt"])
        return httpx.Response(200, json=payload)

    def sync(self) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(self._body))

    async def _abody(self, req: httpx.Request) -> httpx.Response:
        return self._body(req)

    def aio(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=httpx.MockTransport(self._abody))


OK = {"args": {"name": "An", "age": 31}}
BAD = {"args": {"name": "An", "age": -1}}
MSGS = [{"role": "user", "content": "An is 31."}]


def sync_client(rec: Recorder, **kw: Any) -> IdemcoreInstructorClient:
    return from_idemcore("test-key", http_client=rec.sync(), **kw)


# ---------------------------------------------------------------- factories


def test_from_idemcore_returns_client_with_defaults():
    rec = Recorder([OK])
    c = sync_client(rec)
    assert isinstance(c, IdemcoreInstructorClient)
    assert c.model == "qwen3-30b-a3b-fp8"
    assert c.base_url == "https://api.idemcore.net/v1"
    assert str(c.openai_client.base_url).startswith("https://api.idemcore.net/v1")
    assert c.mode == Mode.TOOLS
    assert isinstance(c.ledger, ReceiptLedger)


def test_env_configuration(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("IDEMCORE_API_KEY", "env-key")
    monkeypatch.setenv("IDEMCORE_BASE_URL", "https://gateway.example.test/v1/")
    c = from_idemcore()
    assert c.base_url == "https://gateway.example.test/v1"


def test_missing_api_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("IDEMCORE_API_KEY", raising=False)
    with pytest.raises(IdemcoreConfigError):
        from_idemcore()
    with pytest.raises(IdemcoreConfigError):
        async_from_idemcore()


def test_unsupported_model_rejected():
    with pytest.raises(IdemcoreConfigError):
        from_idemcore("k", model="other-model")
    c = from_idemcore("k")
    with pytest.raises(IdemcoreConfigError):
        c.create(response_model=User, messages=MSGS, model="other-model")


def test_async_factory():
    rec = Recorder([OK])
    c = async_from_idemcore("test-key", http_client=rec.aio())
    assert isinstance(c, AsyncIdemcoreInstructorClient)
    with pytest.raises(IdemcoreConfigError):
        AsyncIdemcoreInstructorClient(api_key="k", http_client=rec.sync())


# ---------------------------------------------------------------- sync calls


@pytest.mark.parametrize("model", list(ii.SUPPORTED_MODELS))
def test_sync_create_all_models(model: str):
    rec = Recorder([OK])
    c = sync_client(rec)
    user = c.create(response_model=User, messages=MSGS, model=model, temperature=0.9)
    assert user.model_dump() == {"name": "An", "age": 31}
    assert rec.requests[0]["model"] == model
    assert rec.requests[0]["temperature"] == 0.0
    assert rec.paths[0].endswith("/chat/completions")
    assert len(c.receipts) == 1
    assert c.last_receipt_entry.model == model
    assert c.last_receipt_entry.response_id == "chatcmpl-1"


def test_sync_default_model_used():
    rec = Recorder([OK])
    c = sync_client(rec, model="qwen3-vl-30b-a3b-fp8")
    c.create(response_model=User, messages=MSGS)
    assert rec.requests[0]["model"] == "qwen3-vl-30b-a3b-fp8"


def test_sync_create_with_completion():
    rec = Recorder([OK])
    c = sync_client(rec)
    user, completion = c.create_with_completion(response_model=User, messages=MSGS, temperature=0.5)
    assert user.age == 31
    assert completion.usage.total_tokens == 7
    assert completion.model_extra["idemcore_receipt"] == c.last_receipt
    assert rec.requests[0]["temperature"] == 0.0


def test_sync_chat_completions_namespace():
    rec = Recorder([OK])
    c = sync_client(rec)
    user = c.chat.completions.create(response_model=User, messages=MSGS, temperature=1.0)
    assert user.name == "An"
    user2, completion = c.chat.completions.create_with_completion(
        response_model=User, messages=MSGS
    )
    assert user2.name == "An" and completion.id == "chatcmpl-2"
    assert [r["model"] for r in rec.requests] == ["qwen3-30b-a3b-fp8"] * 2
    assert all(r["temperature"] == 0.0 for r in rec.requests)
    assert len(c.receipts) == 2


def test_sync_json_mode():
    rec = Recorder([OK], mode="json")
    c = sync_client(rec, mode=Mode.JSON)
    user = c.create(response_model=User, messages=MSGS)
    assert user.age == 31
    assert len(c.receipts) == 1


def test_validation_retry_records_both_receipts_and_forces_temperature():
    rec = Recorder([BAD, OK])
    c = sync_client(rec)
    user = c.create(response_model=User, messages=MSGS, max_retries=2, temperature=0.8)
    assert user.age == 31
    assert len(rec.requests) == 2
    assert [r["temperature"] for r in rec.requests] == [0.0, 0.0]
    assert [r["seq"] for r in c.receipts] == [1, 2]
    assert c.last_receipt["seq"] == 2
    assert all(
        verify_receipt(e.receipt, public_key=PUB_B64, expected_sha256=e.receipt_sha256).valid
        for e in c.receipt_entries
    )


def test_transport_forces_temperature_for_direct_sdk_calls():
    rec = Recorder([OK])
    c = sync_client(rec)
    c.openai_client.chat.completions.create(
        model="qwen3-coder-30b-a3b-fp8", messages=MSGS, temperature=1.5
    )
    assert rec.requests[0]["temperature"] == 0.0
    assert len(c.receipts) == 1


def test_response_without_receipt_records_nothing():
    rec = Recorder([{"args": OK["args"], "receipt": False}])
    c = sync_client(rec)
    c.create(response_model=User, messages=MSGS)
    assert c.receipts == []
    assert c.last_receipt is None and c.last_receipt_entry is None


def test_sync_http_error_propagates():
    rec = Recorder([{"status": 400}])
    c = sync_client(rec)
    with pytest.raises(Exception) as exc:
        c.create(response_model=User, messages=MSGS)
    assert "boom" in str(exc.value) or "400" in str(exc.value)
    assert c.receipts == []


def test_clear_receipts_and_context_manager():
    rec = Recorder([OK])
    with sync_client(rec) as c:
        c.create(response_model=User, messages=MSGS)
        assert len(c.receipt_entries) == 1
        c.clear_receipts()
        assert c.receipt_entries == [] and len(c.ledger) == 0


def test_shared_ledger():
    ledger = ReceiptLedger()
    rec = Recorder([OK])
    c = sync_client(rec, ledger=ledger)
    c.create(response_model=User, messages=MSGS)
    assert len(ledger) == 1


# ---------------------------------------------------------------- async calls


async def test_async_create_and_retry():
    rec = Recorder([BAD, OK])
    c = async_from_idemcore("test-key", http_client=rec.aio())
    user = await c.create(response_model=User, messages=MSGS, max_retries=2, temperature=0.3)
    assert user.age == 31
    assert [r["temperature"] for r in rec.requests] == [0.0, 0.0]
    assert [r["seq"] for r in c.receipts] == [1, 2]
    await c.close()


async def test_async_create_with_completion_and_chat_namespace():
    rec = Recorder([OK])
    async with async_from_idemcore(
        "test-key", http_client=rec.aio(), model="qwen3-coder-30b-a3b-fp8"
    ) as c:
        user, completion = await c.create_with_completion(response_model=User, messages=MSGS)
        assert user.name == "An" and completion.id == "chatcmpl-1"
        user2 = await c.chat.completions.create(response_model=User, messages=MSGS)
        assert user2.name == "An"
        _, completion2 = await c.chat.completions.create_with_completion(
            response_model=User, messages=MSGS
        )
        assert completion2.id == "chatcmpl-3"
    assert [r["model"] for r in rec.requests] == ["qwen3-coder-30b-a3b-fp8"] * 3
    assert all(r["temperature"] == 0.0 for r in rec.requests)
    assert len(c.receipts) == 3
    c.clear_receipts()
    assert c.receipts == []


async def test_async_direct_sdk_call_temperature():
    rec = Recorder([OK])
    c = async_from_idemcore("test-key", http_client=rec.aio())
    await c.openai_client.chat.completions.create(
        model="qwen3-vl-30b-a3b-fp8", messages=MSGS, temperature=1.2
    )
    assert rec.requests[0]["temperature"] == 0.0
    assert len(c.receipts) == 1


# ---------------------------------------------------------------- ledger / receipts


def test_ledger_thread_safety():
    ledger = ReceiptLedger()

    def worker(k: int) -> None:
        for i in range(50):
            ledger.record({"k": k, "i": i})

    threads = [threading.Thread(target=worker, args=(k,)) for k in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(ledger) == 400
    assert len(ledger.receipts) == 400


def test_concurrent_sync_clients_share_ledger():
    ledger = ReceiptLedger()

    def worker() -> None:
        rec = Recorder([OK])
        c = sync_client(rec, ledger=ledger)
        for _ in range(5):
            c.create(response_model=User, messages=MSGS)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(ledger) == 20


def test_header_receipt_capture():
    ledger = ReceiptLedger()
    receipt = make_receipt(9)
    encoded = base64.urlsafe_b64encode(json.dumps(receipt).encode()).decode()

    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"id": "x"}, headers={"x-idemcore-receipt": encoded})

    client = httpx.Client(
        transport=ii.ReceiptCaptureTransport(httpx.MockTransport(handler), ledger)
    )
    client.post("https://api.idemcore.net/v1/chat/completions", json={"temperature": 1})
    assert ledger.last_receipt == receipt


def test_sse_receipt_capture():
    ledger = ReceiptLedger()
    r1, r2 = make_receipt(1), make_receipt(2)
    sse = (
        'data: {"id":"a","choices":[]}\n\n'
        + "data: "
        + json.dumps({"id": "a", "idemcore_receipt": r1})
        + "\n\n"
        + "data: "
        + json.dumps({"id": "a", "idemcore_receipt": r2})
        + "\n\n"
        + "data: [DONE]\n\n"
    )

    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})

    client = httpx.Client(
        transport=ii.ReceiptCaptureTransport(httpx.MockTransport(handler), ledger)
    )
    client.post("https://api.idemcore.net/v1/chat/completions", content=b"not json")
    assert [r["seq"] for r in ledger.receipts] == [1, 2]


def test_non_completion_paths_untouched():
    seen: list[bytes] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req.content)
        return httpx.Response(200, json={"data": []})

    client = httpx.Client(
        transport=ii.ReceiptCaptureTransport(httpx.MockTransport(handler), ReceiptLedger())
    )
    client.post("https://api.idemcore.net/v1/embeddings", json={"temperature": 1})
    assert json.loads(seen[0])["temperature"] == 1
    assert ii.enforce_temperature_body(b"") is None
    assert ii.enforce_temperature_body(b"[1]") is None
    assert ii.enforce_temperature_body(b'{"temperature": 0.0}') is None


def test_verify_receipt_valid():
    r = make_receipt(1, public_key=PUB_B64)
    res = verify_receipt(r, expected_sha256=compute_receipt_sha256(r))
    assert res.valid and res.reason == "ok" and res.signature_verified


def test_verify_receipt_explicit_public_key():
    r = make_receipt(2)
    assert verify_receipt(r, public_key=KEY.public_key()).valid
    assert verify_receipt(r, public_key=PUB_B64).valid


def test_verify_receipt_tampered():
    r = make_receipt(3, public_key=PUB_B64)
    digest = compute_receipt_sha256(r)
    r["seq"] = 99
    res = verify_receipt(r)
    assert not res.valid and res.reason == "invalid_signature"
    res2 = verify_receipt(r, expected_sha256=digest)
    assert not res2.valid and res2.reason == "sha256_mismatch"


def test_verify_receipt_wrong_key():
    r = make_receipt(4)
    other = Ed25519PrivateKey.generate().public_key()
    res = verify_receipt(r, public_key=other)
    assert not res.valid and res.reason == "invalid_signature"


def test_verify_receipt_missing():
    assert verify_receipt(None).reason == "missing_receipt"
    assert verify_receipt({}).reason == "missing_receipt"
    r = make_receipt(5)
    del r["signature"]
    assert verify_receipt(r).reason == "missing_signature"
    r2 = make_receipt(6)
    assert verify_receipt(r2).reason == "missing_public_key"
    r3 = make_receipt(7, public_key=PUB_B64)
    r3["signature"] = "!!!"
    assert verify_receipt(r3).reason == "invalid_signature_encoding"
