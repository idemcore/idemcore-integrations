"""Mocked unit tests for idemcore-guardrails (offline, no network)."""

from __future__ import annotations

import base64
import json
import subprocess
import sys
import threading
from typing import Any

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

import idemcore_guardrails as ig
from idemcore_guardrails import (
    AsyncIdemcoreGuardrailsClient,
    FallbackGuard,
    GuardAuditLog,
    HttpResponse,
    IdemcoreAPIError,
    IdemcoreConfigError,
    IdemcoreGuardrailsClient,
    IdemcoreReceiptError,
    ReceiptLedger,
    VerifiedGuardResult,
    canonical_payload_path,
    compute_receipt_sha256,
    guardrails_messages,
    make_async_guardrails_llm,
    make_guardrails_llm,
    redacted_receipt,
    verify_receipt,
)
from idemcore_guardrails.receipts import canonical_receipt_bytes

KEY = Ed25519PrivateKey.generate()
PUB_B64 = base64.b64encode(KEY.public_key().public_bytes_raw()).decode()
OTHER_KEY = Ed25519PrivateKey.generate()
DUMMY_KEY = "test-idemcore-secret-value"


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
        receipts: list[Any] | None = None,
    ) -> None:
        self.requests: list[dict[str, Any]] = []
        self.receipt = make_receipt() if receipt == "default" else receipt
        self.receipts = receipts
        self.status = status
        self.header_receipt = header_receipt
        self.fail_times = fail_times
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
            return HttpResponse(self.status, {}, b'{"error":{"message":"boom"}}')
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
        receipt = self.receipt
        if self.receipts is not None:
            receipt = self.receipts[min(index - 1, len(self.receipts) - 1)]
        resp_headers: dict[str, str] = {}
        if receipt is not None:
            if self.header_receipt:
                resp_headers["x-idemcore-receipt"] = json.dumps(receipt)
            else:
                payload["idemcore_receipt"] = receipt
        return HttpResponse(200, resp_headers, json.dumps(payload).encode())


def make_client(recorder: Any, **kwargs: Any) -> IdemcoreGuardrailsClient:
    kwargs.setdefault("api_key", DUMMY_KEY)
    kwargs.setdefault("max_retries", 2)
    return IdemcoreGuardrailsClient(transport=recorder, **kwargs)


def make_async_client(recorder: Any, **kwargs: Any) -> AsyncIdemcoreGuardrailsClient:
    kwargs.setdefault("api_key", DUMMY_KEY)
    return AsyncIdemcoreGuardrailsClient(transport=recorder, **kwargs)


# ------------------------------------------------------------------ chat
def test_sync_chat_verifies_receipt() -> None:
    rec = Recorder()
    client = make_client(rec)
    result = client.chat("hello")
    assert result.content == "answer: hello"
    assert result.receipt_verified and result.verified
    assert result.key_id == "idemcore-key-1"
    assert result.receipt_sha256 == compute_receipt_sha256(result.receipt)
    req = rec.requests[0]
    assert req["url"] == "https://api.idemcore.net/v1/chat/completions"
    assert req["headers"]["authorization"] == f"Bearer {DUMMY_KEY}"
    assert req["body"]["temperature"] == 0.0
    assert req["body"]["model"] == "qwen3-30b-a3b-fp8"
    assert len(client.ledger) == 1


async def test_async_chat_and_achat() -> None:
    rec = Recorder()
    client = make_async_client(rec)
    result = await client.chat("a")
    assert result.receipt_verified
    result2 = await client.achat("b")
    assert result2.content == "answer: b"
    assert len(client.ledger) == 2
    await client.aclose()


async def test_async_transport_injection() -> None:
    rec = Recorder()
    seen: list[str] = []

    async def atransport(method: str, url: str, headers: Any, body: Any, timeout: float) -> Any:
        seen.append(url)
        return rec(method, url, headers, body, timeout)

    client = AsyncIdemcoreGuardrailsClient(
        api_key=DUMMY_KEY, async_transport=atransport, transport=None
    )
    result = await client.achat("x")
    assert result.receipt_verified
    assert seen == ["https://api.idemcore.net/v1/chat/completions"]


async def test_async_retries_then_succeeds() -> None:
    rec = Recorder(fail_times=1)
    client = make_async_client(rec)
    result = await client.chat("r")
    assert result.receipt_verified
    assert len(rec.requests) == 2


def test_sync_retries_then_succeeds() -> None:
    rec = Recorder(fail_times=1)
    client = make_client(rec)
    assert client.chat("r").receipt_verified
    assert len(rec.requests) == 2


def test_sync_network_error_raises() -> None:
    rec = Recorder()
    rec.raise_times = 5
    client = make_client(rec, max_retries=1)
    with pytest.raises(IdemcoreAPIError):
        client.chat("x")


def test_api_error_status_scrubs_key() -> None:
    rec = Recorder(status=401)
    client = make_client(rec, max_retries=0)
    with pytest.raises(IdemcoreAPIError) as exc:
        client.chat("x")
    assert exc.value.status_code == 401
    assert DUMMY_KEY not in str(exc.value)


def test_header_receipt() -> None:
    rec = Recorder(header_receipt=True)
    result = make_client(rec).chat("h")
    assert result.receipt_verified


def test_three_models() -> None:
    assert ig.SUPPORTED_MODELS == (
        "qwen3-30b-a3b-fp8",
        "qwen3-coder-30b-a3b-fp8",
        "qwen3-vl-30b-a3b-fp8",
    )
    assert ig.DEFAULT_MODEL == "qwen3-30b-a3b-fp8"


@pytest.mark.parametrize("model", list(ig.SUPPORTED_MODELS))
def test_all_models_supported(model: str) -> None:
    rec = Recorder()
    make_client(rec, model=model).chat("m")
    assert rec.requests[0]["body"]["model"] == model


def test_unsupported_model_rejected() -> None:
    with pytest.raises(IdemcoreConfigError):
        make_client(Recorder(), model="nope")
    with pytest.raises(IdemcoreConfigError):
        make_client(Recorder()).chat("m", model="nope")


def test_temperature_enforced_on_chat() -> None:
    client = make_client(Recorder())
    with pytest.raises(IdemcoreConfigError):
        client.chat("m", temperature=0.7)
    with pytest.raises(IdemcoreConfigError):
        client.chat("m", extra_body={"temperature": 0.5})
    assert client.chat("m", temperature=0).receipt_verified


def test_missing_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("IDEMCORE_API_KEY", raising=False)
    with pytest.raises(IdemcoreConfigError):
        IdemcoreGuardrailsClient()


def test_api_key_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("IDEMCORE_API_KEY", DUMMY_KEY)
    rec = Recorder()
    IdemcoreGuardrailsClient(transport=rec).chat("e")
    assert rec.requests[0]["headers"]["authorization"] == f"Bearer {DUMMY_KEY}"


def test_message_forms() -> None:
    rec = Recorder()
    client = make_client(rec, system_prompt="sys")
    client.chat([{"role": "user", "content": [{"type": "text", "text": "parts"}]}])
    body = rec.requests[0]["body"]
    assert body["messages"][0] == {"role": "system", "content": "sys"}
    assert body["messages"][1]["content"] == "parts"
    client.chat({"role": "user", "content": "one"}, max_tokens=5, stop="x")
    assert rec.requests[1]["body"]["max_tokens"] == 5
    with pytest.raises(IdemcoreConfigError):
        client.build_payload([123])


def test_receipt_log_jsonl(tmp_path: Any) -> None:
    path = tmp_path / "logs" / "receipts.jsonl"
    client = make_client(Recorder(), receipt_log_path=path)
    client.chat("a")
    client.chat("b")
    lines = path.read_text().strip().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["receipt_sha256"]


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


def test_context_managers() -> None:
    with make_client(Recorder()) as client:
        assert client.chat("c").receipt_verified


# --------------------------------------------------------------- adapters
def test_adapter_prompt_based_call() -> None:
    rec = Recorder()
    client = make_client(rec)
    llm = make_guardrails_llm(client)
    out = llm(prompt="Say hi", instructions="Be brief", msg_history=None)
    assert out == "answer: Say hi"
    msgs = rec.requests[0]["body"]["messages"]
    assert msgs[0] == {"role": "system", "content": "Be brief"}
    assert msgs[-1] == {"role": "user", "content": "Say hi"}
    assert llm.last_receipt is not None
    assert len(client.ledger) == 1


def test_adapter_messages_based_call() -> None:
    rec = Recorder()
    llm = make_guardrails_llm(make_client(rec))
    out = llm(
        messages=[
            {"role": "system", "content": "s"},
            {"role": "user", "content": "u"},
        ]
    )
    assert out == "answer: u"
    assert [m["role"] for m in rec.requests[0]["body"]["messages"]] == ["system", "user"]


def test_adapter_msg_history_and_positional_prompt() -> None:
    rec = Recorder()
    llm = make_guardrails_llm(make_client(rec))
    llm(prompt="positional", msg_history=[{"role": "assistant", "content": "prev"}])
    msgs = rec.requests[0]["body"]["messages"]
    assert msgs == [
        {"role": "assistant", "content": "prev"},
        {"role": "user", "content": "positional"},
    ]


def test_adapter_overrides_temperature() -> None:
    rec = Recorder()
    llm = make_guardrails_llm(make_client(rec), extra_body={"temperature": 0.9})
    llm(prompt="t", temperature=0.8)
    assert rec.requests[0]["body"]["temperature"] == 0.0


def test_adapter_requires_prompt_or_messages() -> None:
    llm = make_guardrails_llm(make_client(Recorder()))
    with pytest.raises(IdemcoreConfigError):
        llm()


def test_adapter_builds_client_from_kwargs() -> None:
    llm = make_guardrails_llm(api_key=DUMMY_KEY, transport=Recorder(), model="qwen3-vl-30b-a3b-fp8")
    assert llm.model == "qwen3-vl-30b-a3b-fp8"
    assert llm(prompt="k") == "answer: k"


def test_adapter_rejects_client_and_kwargs() -> None:
    with pytest.raises(IdemcoreConfigError):
        make_guardrails_llm(make_client(Recorder()), api_key="x")
    with pytest.raises(IdemcoreConfigError):
        make_guardrails_llm(make_async_client(Recorder()))  # type: ignore[arg-type]


def test_adapter_model_override_and_reset() -> None:
    rec = Recorder()
    llm = make_guardrails_llm(make_client(rec))
    llm(prompt="a", model="qwen3-coder-30b-a3b-fp8", max_tokens=7)
    assert rec.requests[0]["body"]["model"] == "qwen3-coder-30b-a3b-fp8"
    assert rec.requests[0]["body"]["max_tokens"] == 7
    assert len(llm.receipts) == 1
    llm.reset()
    assert llm.receipts == [] and llm.last_call is None
    assert "GuardrailsLLM" in repr(llm)


def test_guardrails_messages_helper() -> None:
    assert guardrails_messages(prompt="p") == [{"role": "user", "content": "p"}]
    assert guardrails_messages(messages="m") == [{"role": "user", "content": "m"}]


async def test_async_adapter() -> None:
    rec = Recorder()
    client = make_async_client(rec)
    llm = make_async_guardrails_llm(client)
    out = await llm(prompt="async", temperature=0.4)
    assert out == "answer: async"
    assert rec.requests[0]["body"]["temperature"] == 0.0
    assert len(llm.receipts) == 1
    with pytest.raises(IdemcoreConfigError):
        make_async_guardrails_llm(make_client(Recorder()))  # type: ignore[arg-type]


def test_client_llm_adapter_methods() -> None:
    assert make_client(Recorder()).llm_adapter()(prompt="z") == "answer: z"


# -------------------------------------------------------------- run_guard
def test_run_guard_returns_verified_result() -> None:
    rec = Recorder()
    client = make_client(rec)
    guard = FallbackGuard(validator=lambda raw: {"text": raw})
    result = client.run_guard(guard, prompt="hello")
    assert isinstance(result, VerifiedGuardResult)
    assert result.validated_output == {"text": "answer: hello"}
    assert result.output == result.validated_output
    assert result.raw_llm_output == "answer: hello"
    assert result.validation_passed is True
    assert result.verified and result.all_verified
    assert result.key_id == "idemcore-key-1"
    assert result.receipt_sha256 == compute_receipt_sha256(result.receipt)
    assert len(result.receipts) == 1
    md = result.metadata
    assert md["idemcore.receipt.present"] is True
    assert md["idemcore.receipt.verified"] is True
    assert md["idemcore.receipt.sha256"] == result.receipt_sha256
    assert md["idemcore.receipt.key_id"] == "idemcore-key-1"
    assert "idemcore.receipt.reason" not in md
    # attached to guard history
    assert guard.history.last is not None
    assert guard.history.last.metadata["idemcore.receipt.verified"] is True
    assert len(client.audit_log) == 1


def test_validate_alias() -> None:
    client = make_client(Recorder())
    result = client.validate(FallbackGuard(), messages=[{"role": "user", "content": "v"}])
    assert result.verified


def test_run_guard_with_reasks_collects_receipts() -> None:
    rec = Recorder(receipts=[make_receipt(1), make_receipt(2)])
    client = make_client(rec)
    state = {"n": 0}

    def validator(raw: str) -> Any:
        state["n"] += 1
        if state["n"] == 1:
            return "REASK:try again"
        return raw

    guard = FallbackGuard(validator=validator, max_reasks=1)
    result = client.run_guard(guard, prompt="q")
    assert len(rec.requests) == 2
    assert len(result.receipts) == 2
    assert len(result.verifications) == 2
    assert result.receipt == result.receipts[-1]
    assert result.verified
    assert len(client.ledger) == 2
    assert [e["attempt"] for e in result.audit_entries] == [1, 2]


def test_run_guard_missing_receipt_non_strict() -> None:
    client = make_client(Recorder(receipt=None))
    result = client.run_guard(FallbackGuard(), prompt="n")
    assert not result.verified
    assert result.metadata["idemcore.receipt.present"] is False
    assert result.metadata["idemcore.receipt.reason"] == "missing_receipt"


def test_run_guard_missing_receipt_strict_fail_closed() -> None:
    audit = GuardAuditLog()
    guard = FallbackGuard()
    client = make_client(Recorder(receipt=None), strict_receipts=True, audit_log=audit)
    with pytest.raises(IdemcoreReceiptError) as exc:
        client.run_guard(guard, prompt="n")
    assert exc.value.verification is not None
    assert len(audit) == 1
    assert audit.metadata["idemcore.receipt.present"] is False
    assert guard.history.last is not None
    assert guard.history.last.metadata["idemcore.receipt.verified"] is False


def test_tampered_receipt_strict() -> None:
    bad = make_receipt()
    bad["seq"] = 999
    audit = GuardAuditLog()
    client = make_client(Recorder(receipt=bad), strict_receipts=True, audit_log=audit)
    with pytest.raises(IdemcoreReceiptError) as exc:
        client.chat("t")
    assert exc.value.verification is not None
    assert exc.value.verification.reason == "invalid_signature"
    assert audit.metadata["idemcore.receipt.reason"] == "invalid_signature"


def test_wrong_key_fails() -> None:
    bad = make_receipt()
    bad["signature"] = base64.b64encode(OTHER_KEY.sign(canonical_receipt_bytes(bad))).decode()
    result = make_client(Recorder(receipt=bad)).chat("w")
    assert not result.receipt_verified


def test_attach_redacted_payload() -> None:
    client = make_client(Recorder(), attach_receipts=True)
    result = client.run_guard(FallbackGuard(), prompt="p")
    assert result.payload_path == f"receipts/{result.receipt_sha256}.json"
    assert result.attachment_path == result.payload_path
    assert result.payload is not None
    assert "signature" not in result.payload
    assert "public_key" not in result.payload
    assert canonical_payload_path("zz") is None


def test_custom_audit_log_and_dict_targets() -> None:
    extra: list[Any] = []
    guard = FallbackGuard()
    client = make_client(Recorder())
    client.run_guard(guard, prompt="a", audit_log=extra)
    assert len(extra) == 1
    d: dict[str, Any] = {}
    ig.attach_audit_metadata(d, extra[0])
    assert d["idemcore.receipt.verified"] is True
    assert len(d["idemcore.audit"]) == 1
    assert ig.attach_audit_metadata(None, extra[0]) == []


class DuckGuardHistory:
    def __init__(self) -> None:
        self.seen: dict[str, Any] = {}

    def update_metadata(self, metadata: dict[str, Any]) -> None:
        self.seen.update(metadata)


class DuckGuard:
    def __init__(self) -> None:
        self.history = DuckGuardHistory()

    def __call__(self, llm_api: Any, prompt: str | None = None, **kwargs: Any) -> Any:
        raw = llm_api(prompt=prompt)
        return ig.FallbackValidationOutcome(validated_output=raw.upper(), raw_llm_output=raw)


def test_duck_typed_guard_history_update_metadata() -> None:
    guard = DuckGuard()
    result = make_client(Recorder()).run_guard(guard, prompt="d")
    assert result.validated_output == "ANSWER: D"
    assert guard.history.seen["idemcore.receipt.verified"] is True


async def test_async_run_guard_with_async_guard() -> None:
    rec = Recorder()
    client = make_async_client(rec)

    class AsyncGuard:
        def __init__(self) -> None:
            self.history = DuckGuardHistory()

        async def __call__(self, llm_api: Any, prompt: str | None = None, **kw: Any) -> Any:
            raw = await llm_api(prompt=prompt)
            return ig.FallbackValidationOutcome(validated_output=raw, raw_llm_output=raw)

    guard = AsyncGuard()
    result = await client.run_guard(guard, prompt="ag")
    assert result.verified
    assert result.validated_output == "answer: ag"
    assert guard.history.seen["idemcore.receipt.verified"] is True


async def test_async_run_guard_with_sync_fallback_guard() -> None:
    client = make_async_client(Recorder())
    result = await client.run_guard(FallbackGuard(), prompt="sf")
    assert result.verified
    strict = make_async_client(Recorder(receipt=None), strict_receipts=True)
    with pytest.raises(IdemcoreReceiptError):
        await strict.run_guard(FallbackGuard(), prompt="sf")


def test_sync_run_guard_rejects_awaitable_guard() -> None:
    async def aguard(**kwargs: Any) -> Any:
        return None

    with pytest.raises(IdemcoreConfigError):
        make_client(Recorder()).run_guard(aguard, prompt="x")


def test_audit_log_helpers() -> None:
    log = GuardAuditLog()
    log.add_audit({"metadata": {"a": 1}})
    assert len(log) == 1 and log.metadata == {"a": 1}
    entries = log.entries
    entries[0]["metadata"]["a"] = 2
    assert log.metadata == {"a": 1}
    log.clear()
    assert len(log) == 0 and log.metadata == {}


# --------------------------------------------------------------- leakage
def _dump(value: Any) -> str:
    return json.dumps(value, default=str)


def test_no_api_key_or_secret_leakage() -> None:
    receipt = make_receipt(compute_units=5, internal_node="node-x")
    rec = Recorder(receipt=receipt)
    audit = GuardAuditLog()
    guard = FallbackGuard()
    client = make_client(rec, audit_log=audit, attach_receipts=True, strict_receipts=True)
    result = client.run_guard(guard, prompt="leak")
    blobs = [
        _dump(audit.entries),
        _dump(guard.history.last.metadata if guard.history.last else {}),
        _dump(result.metadata),
        _dump(result.audit_entries),
        _dump(result.payload),
        _dump(result.validated_output),
        _dump(result.raw_llm_output),
        repr(client),
    ]
    forbidden = [
        DUMMY_KEY,
        "Bearer",
        receipt["signature"],
        receipt["public_key"],
        "compute_units",
        "internal_node",
        "node-x",
    ]
    for blob in blobs:
        for secret in forbidden:
            assert secret not in blob, (secret, blob)
    # the key is sent in the request header
    assert rec.requests[0]["headers"]["authorization"] == f"Bearer {DUMMY_KEY}"


def test_no_leakage_on_strict_failure_audit() -> None:
    receipt = make_receipt()
    receipt["seq"] = 42
    audit = GuardAuditLog()
    client = make_client(
        Recorder(receipt=receipt), audit_log=audit, attach_receipts=True, strict_receipts=True
    )
    with pytest.raises(IdemcoreReceiptError):
        client.chat("f")
    blob = _dump(audit.entries)
    for secret in (DUMMY_KEY, "Bearer", receipt["signature"], receipt["public_key"]):
        assert secret not in blob


def test_metadata_sanitized() -> None:
    client = make_client(
        Recorder(), metadata={"api_key": "abc", "note": f"k={DUMMY_KEY}", "team": "evals"}
    )
    result = client.chat("m")
    blob = _dump(result.metadata)
    assert "abc" not in blob and DUMMY_KEY not in blob
    assert result.metadata["team"] == "evals"


def test_redacted_receipt_helper() -> None:
    receipt = make_receipt()
    red = redacted_receipt(receipt)
    assert "signature" not in red and "public_key" not in red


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


def test_pure_stdlib_import_in_subprocess() -> None:
    code = (
        "import sys\n"
        "class Block:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name.split('.')[0] in ('cryptography', 'httpx', 'requests', 'guardrails'):\n"
        "            raise ImportError(name)\n"
        "        return None\n"
        "sys.meta_path.insert(0, Block())\n"
        "import idemcore_guardrails as g\n"
        "r = {'a': 1, 'signature': 'A' * 86}\n"
        "d = g.compute_receipt_sha256(r)\n"
        "res = g.verify_receipt(r, expected_sha256=d)\n"
        "assert res.hash_verified and res.reason == 'signature_verification_unavailable', res\n"
        "assert not g.cryptography_available()\n"
        "c = g.IdemcoreGuardrailsClient(api_key='k')\n"
        "g.AsyncIdemcoreGuardrailsClient(api_key='k')\n"
        "llm = g.make_guardrails_llm(c)\n"
        "res = c.run_guard(g.FallbackGuard(), prompt='p')\n"
        "assert res.validated_output == 'answer: p'\n"
        "assert len(g.GuardAuditLog()) == 0\n"
        "print('stdlib-ok')\n"
    )
    # give the subprocess a fake transport through env-free injection
    code = code.replace(
        "c = g.IdemcoreGuardrailsClient(api_key='k')\n",
        "import json\n"
        "def t(method, url, headers, body, timeout):\n"
        "    p = json.loads(body)\n"
        "    assert p['temperature'] == 0.0\n"
        "    out = {'id': 'x', 'model': p['model'], 'choices': [{'message': "
        "{'content': 'answer: ' + p['messages'][-1]['content']}}]}\n"
        "    return (200, {}, json.dumps(out).encode())\n"
        "c = g.IdemcoreGuardrailsClient(api_key='k', transport=t)\n",
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert "stdlib-ok" in proc.stdout


def test_strict_failure_inside_guard_attaches_to_guard_history() -> None:
    bad = make_receipt()
    bad["seq"] = 7
    guard = FallbackGuard()
    audit = GuardAuditLog()
    client = make_client(Recorder(receipt=bad), strict_receipts=True, audit_log=audit)
    with pytest.raises(IdemcoreReceiptError):
        client.run_guard(guard, prompt="s")
    assert guard.history.last is not None
    assert guard.history.last.metadata["idemcore.receipt.verified"] is False
    assert guard.history.last.metadata["idemcore.receipt.reason"] == "invalid_signature"
    assert len(audit) == 1


def test_non_strict_tampered_guard_result() -> None:
    bad = make_receipt()
    bad["seq"] = 7
    result = make_client(Recorder(receipt=bad)).run_guard(FallbackGuard(), prompt="s")
    assert not result.verified
    assert result.metadata["idemcore.receipt.reason"] == "invalid_signature"


def test_guard_audit_log_default_is_per_client() -> None:
    a = make_client(Recorder())
    b = make_client(Recorder())
    a.run_guard(FallbackGuard(), prompt="a")
    assert len(a.audit_log) == 1 and len(b.audit_log) == 0
    a.clear_receipts()
    assert len(a.ledger) == 0
    assert a.last_receipt is None
