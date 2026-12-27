"""Mocked unit tests for idemcore-trulens (offline, no network)."""

from __future__ import annotations

import base64
import json
import subprocess
import sys
import threading
from typing import Any

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

import idemcore_trulens as it
from idemcore_trulens import (
    AsyncIdemcoreTruLensProvider,
    FallbackTruLensRecorder,
    HttpResponse,
    IdemcoreAPIError,
    IdemcoreConfigError,
    IdemcoreReceiptError,
    IdemcoreTruLensProvider,
    ReceiptLedger,
    canonical_payload_path,
    compute_receipt_sha256,
    parse_score,
    record_receipt_in_trulens,
    redacted_receipt,
    verify_receipt,
)
from idemcore_trulens.receipts import canonical_receipt_bytes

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
        reply: str | None = None,
    ) -> None:
        self.requests: list[dict[str, Any]] = []
        self.receipt = make_receipt() if receipt == "default" else receipt
        self.status = status
        self.header_receipt = header_receipt
        self.fail_times = fail_times
        self.reply = reply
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
        text = self.reply if self.reply is not None else f"answer: {content}"
        payload: dict[str, Any] = {
            "id": f"chatcmpl-{index}",
            "model": payload_in["model"],
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
        }
        resp_headers: dict[str, str] = {}
        if self.receipt is not None:
            if self.header_receipt:
                resp_headers["x-idemcore-receipt"] = json.dumps(self.receipt)
            else:
                payload["idemcore_receipt"] = self.receipt
        return HttpResponse(200, resp_headers, json.dumps(payload).encode())


def make_provider(transport: Any, **kwargs: Any) -> IdemcoreTruLensProvider:
    kwargs.setdefault("api_key", DUMMY_KEY)
    return IdemcoreTruLensProvider(transport=transport, **kwargs)


def make_async_provider(recorder: Any, **kwargs: Any) -> AsyncIdemcoreTruLensProvider:
    kwargs.setdefault("api_key", DUMMY_KEY)
    return AsyncIdemcoreTruLensProvider(transport=recorder, **kwargs)


def _dump(value: Any) -> str:
    return json.dumps(value, default=repr)


# ------------------------------------------------------------------ config
def test_requires_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("IDEMCORE_API_KEY", raising=False)
    with pytest.raises(IdemcoreConfigError):
        IdemcoreTruLensProvider()


def test_env_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("IDEMCORE_API_KEY", DUMMY_KEY)
    assert IdemcoreTruLensProvider().model == "qwen3-30b-a3b-fp8"


def test_unsupported_model() -> None:
    with pytest.raises(IdemcoreConfigError):
        IdemcoreTruLensProvider(api_key="k", model="other")


@pytest.mark.parametrize("model", list(it.SUPPORTED_MODELS))
def test_supported_models(model: str) -> None:
    rec = Recorder()
    p = make_provider(rec, model=model)
    p._create_chat_completion(prompt="hi")
    assert rec.requests[0]["body"]["model"] == model


def test_version() -> None:
    assert it.__version__ == "0.1.0"


# ------------------------------------------------------------------ chat
def test_sync_completion_verifies_receipt() -> None:
    rec = Recorder()
    p = make_provider(rec)
    text = p._create_chat_completion(prompt="hello")
    assert text == "answer: hello"
    result = p.last_result
    assert result is not None and result.receipt_verified and result.verified
    assert result.key_id == "idemcore-key-1"
    assert result.receipt_sha256 == compute_receipt_sha256(result.receipt)
    req = rec.requests[0]
    assert req["url"] == "https://api.idemcore.net/v1/chat/completions"
    assert req["headers"]["authorization"] == f"Bearer {DUMMY_KEY}"
    assert req["body"]["temperature"] == 0.0
    assert req["body"]["messages"] == [{"role": "user", "content": "hello"}]
    assert len(p.ledger) == 1


def test_completion_with_messages_and_header_receipt() -> None:
    rec = Recorder(header_receipt=True)
    p = make_provider(rec)
    out = p._create_chat_completion(
        messages=[{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
    )
    assert out == "answer: u"
    assert p.last_result is not None and p.last_result.verified


def test_temperature_enforced() -> None:
    rec = Recorder()
    p = make_provider(rec)
    with pytest.raises(IdemcoreConfigError):
        p.chat_result("x", temperature=0.7)
    p._create_chat_completion(prompt="x", temperature=0.9)
    assert rec.requests[-1]["body"]["temperature"] == 0.0
    with pytest.raises(IdemcoreConfigError):
        p.chat_result("x", extra_body={"temperature": 1})


def test_retry_then_success() -> None:
    rec = Recorder(fail_times=1)
    p = make_provider(rec)
    assert p._create_chat_completion(prompt="r") == "answer: r"
    assert len(rec.requests) == 2


def test_api_error_redacts_key() -> None:
    p = make_provider(Recorder(status=401))
    with pytest.raises(IdemcoreAPIError) as info:
        p._create_chat_completion(prompt="e")
    assert info.value.status_code == 401
    assert DUMMY_KEY not in str(info.value)


def test_transport_error() -> None:
    rec = Recorder()
    rec.raise_times = 5
    p = make_provider(rec, max_retries=1)
    with pytest.raises(IdemcoreAPIError):
        p._create_chat_completion(prompt="e")


def test_requires_prompt_or_messages() -> None:
    with pytest.raises(IdemcoreConfigError):
        make_provider(Recorder())._create_chat_completion()


def test_jsonl_receipt_log(tmp_path: Any) -> None:
    path = tmp_path / "logs" / "receipts.jsonl"
    p = make_provider(Recorder(), receipt_log_path=path)
    p._create_chat_completion(prompt="a")
    p._create_chat_completion(prompt="b")
    lines = path.read_text().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["receipt"]["key_id"] == "idemcore-key-1"


def test_shared_ledger_thread_safe() -> None:
    ledger = ReceiptLedger()
    p = make_provider(Recorder(), ledger=ledger)
    threads = [
        threading.Thread(target=p._create_chat_completion, kwargs={"prompt": "t"}) for _ in range(8)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(ledger) == 8
    p.clear_receipts()
    assert len(ledger) == 0


# -------------------------------------------------------------- feedback
def test_parse_score_variants() -> None:
    assert parse_score("8")[0] == pytest.approx(0.8)
    assert parse_score("0")[0] == 0.0
    assert parse_score("1")[0] == 1.0
    assert parse_score("Score: 7 out of 10")[0] == pytest.approx(0.7)
    score, reason = parse_score('{"reason": "on topic", "score": 9}')
    assert score == pytest.approx(0.9) and reason == "on topic"
    assert parse_score("15")[0] == 1.0
    assert parse_score("no number")[0] == 0.0


def test_relevance_groundedness_coherence() -> None:
    rec = Recorder(reply="8")
    p = make_provider(rec)
    assert p.relevance("q", "a") == pytest.approx(0.8)
    assert p.groundedness(["source one", "source two"], "a") == pytest.approx(0.8)
    assert p.coherence("text") == pytest.approx(0.8)
    assert p.score_custom("Rate politeness 0-10.", "thanks") == pytest.approx(0.8)
    assert p.score_prompt("Rate 0-10.", "x") == pytest.approx(0.8)
    for req in rec.requests:
        assert req["body"]["temperature"] == 0.0
        assert req["body"]["messages"][0]["role"] == "system"
    assert len(p.recorder) == 5
    assert p.recorder.scores == [1.0] * 5
    assert p.last_score is not None and p.last_score.verified


def test_with_reasons_helpers() -> None:
    rec = Recorder(reply='{"reason": "matches the source", "score": 6}')
    p = make_provider(rec)
    score, details = p.relevance_with_cot_reasons("q", "a")
    assert score == pytest.approx(0.6)
    assert details["reason"] == "matches the source"
    assert details["metadata"]["idemcore.receipt.verified"] is True
    assert details["idemcore_receipt_verified"] == 1.0
    assert p.groundedness_measure_with_cot_reasons("s", "a")[0] == pytest.approx(0.6)
    assert p.coherence_with_cot_reasons("t")[0] == pytest.approx(0.6)
    assert p.score_custom_with_reasons("sys", "u")[1]["reason"] == "matches the source"
    assert "JSON object" in rec.requests[0]["body"]["messages"][0]["content"]


# ------------------------------------------------------------ recording
def test_recorder_metadata_keys() -> None:
    p = make_provider(Recorder())
    p._create_chat_completion(prompt="m")
    meta = p.recorder.metadata
    assert meta["idemcore.receipt.present"] is True
    assert meta["idemcore.receipt.verified"] is True
    assert meta["idemcore.receipt.key_id"] == "idemcore-key-1"
    assert len(meta["idemcore.receipt.sha256"]) == 64
    assert "idemcore.receipt.reason" not in meta


def test_missing_receipt_non_strict() -> None:
    p = make_provider(Recorder(receipt=None))
    assert p._create_chat_completion(prompt="m") == "answer: m"
    meta = p.recorder.metadata
    assert meta["idemcore.receipt.present"] is False
    assert meta["idemcore.receipt.reason"] == "missing_receipt"
    assert p.recorder.scores == [0.0]


def test_missing_receipt_strict_fail_closed() -> None:
    p = make_provider(Recorder(receipt=None), strict_receipts=True)
    with pytest.raises(IdemcoreReceiptError) as info:
        p._create_chat_completion(prompt="m")
    assert info.value.verification is not None
    assert p.recorder.metadata["idemcore.receipt.verified"] is False
    assert p.recorder.scores == [0.0]


def test_tampered_receipt_strict() -> None:
    receipt = make_receipt()
    receipt["seq"] = 99
    p = make_provider(Recorder(receipt=receipt), strict_receipts=True)
    with pytest.raises(IdemcoreReceiptError):
        p.relevance("q", "a")
    assert p.recorder.scores == [0.0]
    assert "idemcore.receipt.reason" in p.recorder.metadata


def test_wrong_key_fails() -> None:
    pub = OTHER_KEY.public_key().public_bytes_raw()
    p = make_provider(Recorder(), public_key=pub)
    p._create_chat_completion(prompt="w")
    assert p.last_result is not None and not p.last_result.verified
    assert p.recorder.scores == [0.0]


def test_attach_redacted_payload() -> None:
    p = make_provider(Recorder(), attach_receipts=True)
    p.relevance("q", "a")
    entry = p.recorder.records[-1]
    digest = entry["metadata"]["idemcore.receipt.sha256"]
    path = canonical_payload_path(digest)
    assert path is not None and path.startswith("receipts/") and path.endswith(".json")
    payload = entry["payloads"][path]
    assert "signature" not in payload and "public_key" not in payload
    score = p.last_score
    assert score is not None


def test_record_receipt_in_trulens_dict_list_and_recorder() -> None:
    receipt = make_receipt()
    target: dict[str, Any] = {}
    entry = record_receipt_in_trulens(target, receipt, attach_receipt=True)
    assert target["idemcore.receipt.verified"] is True
    assert target["idemcore_receipt_verified"] == 1.0
    assert "dict" in entry["written"]
    assert next(iter(target["idemcore.receipts"])).startswith("receipts/")
    items: list[Any] = []
    record_receipt_in_trulens(items, None)
    assert items[0]["feedback"]["idemcore_receipt_verified"] == 0.0
    rec = FallbackTruLensRecorder()
    record_receipt_in_trulens(rec, receipt)
    assert len(rec) == 1 and rec.scores == [1.0]


class DuckRecord:
    def __init__(self) -> None:
        self.metadata: dict[str, Any] = {}
        self.feedback: dict[str, float] = {}
        self.payloads: dict[str, Any] = {}


class DuckFeedbackResult:
    def __init__(self) -> None:
        self.meta: dict[str, Any] = {}
        self.calls: list[tuple[Any, ...]] = []

    def add_feedback(self, name: str, score: float, details: Any = None) -> None:
        self.calls.append((name, score, details))


def test_duck_typed_trulens_records() -> None:
    receipt = make_receipt()
    duck = DuckRecord()
    record_receipt_in_trulens(duck, receipt, attach_receipt=True)
    assert duck.metadata["idemcore.receipt.verified"] is True
    assert duck.feedback["idemcore_receipt_verified"] == 1.0
    assert len(duck.payloads) == 1
    fb = DuckFeedbackResult()
    record_receipt_in_trulens(fb, None)
    assert fb.meta["idemcore.receipt.present"] is False
    assert fb.calls[0][0] == "idemcore_receipt_verified" and fb.calls[0][1] == 0.0


def test_record_receipt_in_trulens_strict() -> None:
    rec = FallbackTruLensRecorder()
    with pytest.raises(IdemcoreReceiptError):
        record_receipt_in_trulens(rec, None, strict_receipts=True)
    assert rec.scores == [0.0]
    tampered = make_receipt()
    tampered["seq"] = 5
    with pytest.raises(IdemcoreReceiptError):
        record_receipt_in_trulens(rec, tampered, strict_receipts=True)
    assert rec.metadata["idemcore.receipt.reason"] == "invalid_signature"


def test_provider_record_receipt() -> None:
    p = make_provider(Recorder())
    p._create_chat_completion(prompt="p")
    target: dict[str, Any] = {}
    entry = p.record_receipt(target)
    assert entry["feedback"]["idemcore_receipt_verified"] == 1.0
    assert target["idemcore.receipt.key_id"] == "idemcore-key-1"


def test_custom_recorder_and_disabled_recording() -> None:
    custom = FallbackTruLensRecorder()
    p = make_provider(Recorder(), recorder=custom)
    p._create_chat_completion(prompt="c")
    assert len(custom) == 1
    quiet = FallbackTruLensRecorder()
    q = make_provider(Recorder(), recorder=quiet, record_feedback=False)
    q._create_chat_completion(prompt="q")
    assert len(quiet) == 0


def test_fallback_recorder_helpers() -> None:
    rec = FallbackTruLensRecorder()
    rec.add_feedback("idemcore_receipt_verified", 1.0, {"a": 1})
    assert rec.scores == [1.0] and rec.metadata == {"a": 1}
    rec.clear()
    assert len(rec) == 0


# ---------------------------------------------------------------- async
async def test_async_completion() -> None:
    rec = Recorder()
    p = make_async_provider(rec)
    assert await p._create_chat_completion(prompt="a") == "answer: a"
    assert p.last_result is not None and p.last_result.verified
    assert rec.requests[0]["body"]["temperature"] == 0.0


async def test_async_transport_injected() -> None:
    rec = Recorder()

    async def at(*args: Any) -> HttpResponse:
        return rec(*args)

    p = AsyncIdemcoreTruLensProvider(api_key=DUMMY_KEY, async_transport=at)
    assert await p._create_chat_completion(prompt="a") == "answer: a"


async def test_async_feedback_helpers() -> None:
    rec = Recorder(reply="7")
    async with make_async_provider(rec) as p:
        assert await p.relevance("q", "a") == pytest.approx(0.7)
        assert await p.groundedness("s", "a") == pytest.approx(0.7)
        assert await p.coherence("t") == pytest.approx(0.7)
        assert await p.score_custom("sys", "u") == pytest.approx(0.7)
        score, details = await p.relevance_with_cot_reasons("q", "a")
        assert score == pytest.approx(0.7) and "metadata" in details
        assert (await p.groundedness_measure_with_cot_reasons("s", "a"))[0] == pytest.approx(0.7)
        assert (await p.coherence_with_cot_reasons("t"))[0] == pytest.approx(0.7)
        assert (await p.score_custom_with_reasons("sys", "u"))[0] == pytest.approx(0.7)
        assert (await p.achat_result("z")).verified
    assert len(p.recorder) == 9


async def test_async_strict_missing_receipt() -> None:
    p = make_async_provider(Recorder(receipt=None), strict_receipts=True)
    with pytest.raises(IdemcoreReceiptError):
        await p.relevance("q", "a")
    assert p.recorder.scores == [0.0]


# -------------------------------------------------------------- leakage
def _forbidden(receipt: dict[str, Any]) -> list[str]:
    return [
        DUMMY_KEY,
        "Bearer",
        receipt["signature"],
        receipt["public_key"],
        "compute_units",
        "internal_node",
        "node-x",
    ]


def test_no_api_key_or_secret_leakage() -> None:
    receipt = make_receipt(compute_units=5, internal_node="node-x")
    rec = Recorder(receipt=receipt, reply='{"reason": "fine", "score": 8}')
    p = make_provider(
        rec,
        attach_receipts=True,
        strict_receipts=True,
        metadata={"note": f"key {DUMMY_KEY}", "api_key": "zzz"},
    )
    p.relevance("q", "a")
    _score, details = p.relevance_with_cot_reasons("q", "a")
    duck = DuckRecord()
    p.record_receipt(duck)
    target: dict[str, Any] = {}
    p.record_receipt(target)
    last = p.last_score
    assert last is not None
    blobs = [
        _dump(p.recorder.records),
        _dump(details),
        _dump(duck.metadata),
        _dump(duck.feedback),
        _dump(duck.payloads),
        _dump(target),
        _dump(last.metadata),
        _dump(p.last_result.metadata if p.last_result else {}),
        repr(p),
    ]
    for blob in blobs:
        for secret in _forbidden(receipt):
            assert secret not in blob, (secret, blob)
        assert "zzz" not in blob
    assert rec.requests[0]["headers"]["authorization"] == f"Bearer {DUMMY_KEY}"


def test_no_leakage_on_strict_failure() -> None:
    receipt = make_receipt(compute_units=5, internal_node="node-x")
    receipt["seq"] = 42
    p = make_provider(Recorder(receipt=receipt), attach_receipts=True, strict_receipts=True)
    with pytest.raises(IdemcoreReceiptError) as info:
        p._create_chat_completion(prompt="f")
    blobs = [_dump(p.recorder.records), str(info.value)]
    for blob in blobs:
        for secret in _forbidden(receipt):
            assert secret not in blob


async def test_async_no_leakage() -> None:
    receipt = make_receipt(compute_units=5, internal_node="node-x")
    p = make_async_provider(Recorder(receipt=receipt, reply="9"), attach_receipts=True)
    _, details = await p.coherence_with_cot_reasons("t")
    blob = _dump([p.recorder.records, details])
    for secret in _forbidden(receipt):
        assert secret not in blob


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
    code = "import sys, json\nclass Block:\n    def find_spec(self, name, path=None, target=None):\n        if name.split('.')[0] in ('cryptography', 'httpx', 'requests', 'trulens'):\n            raise ImportError(name)\n        return None\nsys.meta_path.insert(0, Block())\nimport idemcore_trulens as t\nr = {'a': 1, 'signature': 'A' * 86}\nd = t.compute_receipt_sha256(r)\nres = t.verify_receipt(r, expected_sha256=d)\nassert res.hash_verified and res.reason == 'signature_verification_unavailable', res\nassert not t.cryptography_available()\ndef tr(method, url, headers, body, timeout):\n    p = json.loads(body)\n    assert p['temperature'] == 0.0\n    out = {'id': 'x', 'model': p['model'], 'choices': [{'message': {'content': '8'}}]}\n    return (200, {}, json.dumps(out).encode())\np = t.IdemcoreTruLensProvider(api_key='k', transport=tr)\nassert p.relevance('q', 'a') == 0.8\nassert p._create_chat_completion(prompt='p') == '8'\nrec = t.FallbackTruLensRecorder()\nt.record_receipt_in_trulens(rec, None)\nassert rec.scores == [0.0]\nt.AsyncIdemcoreTruLensProvider(api_key='k')\nprint('stdlib-ok')\n"
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert "stdlib-ok" in proc.stdout
