"""Unit tests for idemcore-lm-eval."""

from __future__ import annotations

import base64
import json
import threading
from typing import Any

import httpx
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from lm_eval.api.instance import Instance
from lm_eval.api.model import LM
from lm_eval.api.registry import get_model

import idemcore_lm_eval
from idemcore_lm_eval import (
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    SUPPORTED_MODELS,
    IdemcoreAPIError,
    IdemcoreConfigError,
    IdemcoreLM,
    ReceiptLedger,
    canonical_receipt_bytes,
    context_to_messages,
    normalise_until,
    truncate_at_stop,
    verify_receipt,
)

TEST_KEY = "ic_test_key"


def _make_signed_receipt(model: str = DEFAULT_MODEL) -> tuple[dict[str, Any], bytes]:
    private_key = Ed25519PrivateKey.generate()
    public_raw = private_key.public_key().public_bytes(
        encoding=serialization.Encoding.Raw, format=serialization.PublicFormat.Raw
    )
    receipt: dict[str, Any] = {
        "schema_version": "r1",
        "key_id": "ed25519-test-key",
        "request_id": "req_001",
        "model": model,
        "output_preview": "hello",
        "public_key": base64.urlsafe_b64encode(public_raw).decode("ascii").rstrip("="),
    }
    sig = private_key.sign(canonical_receipt_bytes(receipt))
    receipt["signature"] = base64.urlsafe_b64encode(sig).decode("ascii").rstrip("=")
    return receipt, public_raw


def _completion(
    content: str | None = "Hello",
    *,
    receipt: dict[str, Any] | None = None,
    model: str = DEFAULT_MODEL,
    response_id: str = "chatcmpl-1",
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "id": response_id,
        "object": "chat.completion",
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
    }
    if receipt is not None:
        body["idemcore_receipt"] = receipt
    return body


class Recorder:
    """MockTransport handler that records requests and returns queued responses."""

    def __init__(self, responses: list[Any] | None = None, default: Any = None) -> None:
        self.requests: list[httpx.Request] = []
        self.bodies: list[dict[str, Any]] = []
        self.responses = list(responses or [])
        self.default = default if default is not None else _completion()
        self.lock = threading.Lock()

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        with self.lock:
            self.requests.append(request)
            self.bodies.append(body)
            item = self.responses.pop(0) if self.responses else self.default
        if callable(item) and not isinstance(item, httpx.Response):
            item = item(body)
        if isinstance(item, httpx.Response):
            return item
        if isinstance(item, tuple):
            status, payload = item
            if isinstance(payload, (dict, list)):
                return httpx.Response(status, json=payload)
            return httpx.Response(status, content=str(payload).encode("utf-8"))
        return httpx.Response(200, json=item)


def _lm(recorder: Recorder, **kwargs: Any) -> IdemcoreLM:
    client = httpx.Client(transport=httpx.MockTransport(recorder))
    kwargs.setdefault("api_key", TEST_KEY)
    kwargs.setdefault("max_retries", 0)
    return IdemcoreLM(http_client=client, **kwargs)


def _req(context: Any, gen_kwargs: dict[str, Any] | None = None, idx: int = 0) -> Instance:
    return Instance(
        request_type="generate_until",
        doc={},
        arguments=(context, gen_kwargs if gen_kwargs is not None else {}),
        idx=idx,
    )


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("IDEMCORE_API_KEY", raising=False)
    monkeypatch.delenv("IDEMCORE_BASE_URL", raising=False)


# ------------------------------------------------------------------ registry
def test_package_import_registers_model():
    assert idemcore_lm_eval.__version__ == "0.1.1"
    cls = get_model("idemcore")
    assert cls is IdemcoreLM
    assert issubclass(cls, LM)


def test_create_from_arg_string_and_arg_obj():
    cls = get_model("idemcore")
    lm = cls.create_from_arg_string(
        "model=qwen3-vl-30b-a3b-fp8,max_gen_toks=64,api_key=ic_test_key",
        {"batch_size": 1, "max_batch_size": None, "device": None},
    )
    assert isinstance(lm, IdemcoreLM)
    assert lm.model == "qwen3-vl-30b-a3b-fp8"
    assert lm.max_gen_toks == 64
    lm2 = cls.create_from_arg_obj({"pretrained": "qwen3-coder-30b-a3b-fp8", "api_key": TEST_KEY})
    assert lm2.model == "qwen3-coder-30b-a3b-fp8"


def test_cli_wrapper_registers_then_delegates(monkeypatch: pytest.MonkeyPatch):
    import lm_eval.__main__ as lm_main

    from idemcore_lm_eval.__main__ import main

    seen: dict[str, Any] = {}

    def fake_cli() -> None:
        seen["argv"] = list(__import__("sys").argv)
        seen["model"] = get_model("idemcore")

    monkeypatch.setattr(lm_main, "cli_evaluate", fake_cli)
    main(["run", "--model", "idemcore"])
    assert seen["model"] is IdemcoreLM
    assert seen["argv"][1:] == ["run", "--model", "idemcore"]


# -------------------------------------------------------------------- config
def test_defaults():
    lm = _lm(Recorder())
    assert lm.model == DEFAULT_MODEL
    assert lm.endpoint == DEFAULT_BASE_URL + "/chat/completions"
    assert lm.temperature == 0.0
    assert lm.max_gen_toks == 256


def test_missing_api_key_raises():
    lm = _lm(Recorder(), api_key=None)
    with pytest.raises(IdemcoreConfigError):
        lm.generate_until([_req("hi")], disable_tqdm=True)


def test_api_key_from_env(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("IDEMCORE_API_KEY", "env_key_value")
    rec = Recorder()
    lm = _lm(rec, api_key=None)
    lm.generate_until([_req("hi")], disable_tqdm=True)
    assert rec.requests[0].headers["authorization"] == "Bearer env_key_value"


def test_base_url_overrides(monkeypatch: pytest.MonkeyPatch):
    lm = _lm(Recorder(), base_url="https://example.test/v1/")
    assert lm.endpoint == "https://example.test/v1/chat/completions"
    lm = _lm(Recorder(), base_url="https://example.test/v1/chat/completions")
    assert lm.endpoint == "https://example.test/v1/chat/completions"
    monkeypatch.setenv("IDEMCORE_BASE_URL", "https://env.example.test/v1")
    assert _lm(Recorder()).endpoint == "https://env.example.test/v1/chat/completions"
    with pytest.raises(IdemcoreConfigError):
        assert _lm(Recorder(), base_url="   ").endpoint


def test_invalid_max_gen_toks_rejected():
    with pytest.raises(IdemcoreConfigError):
        _lm(Recorder(), max_gen_toks=0)
    with pytest.raises(IdemcoreConfigError):
        _lm(Recorder(), max_gen_toks="abc")


def test_strict_models_rejects_unknown():
    with pytest.raises(IdemcoreConfigError):
        _lm(Recorder(), model="other-model", strict_models=True)
    assert _lm(Recorder(), model="other-model").model == "other-model"


# -------------------------------------------------------------- generate_until
def test_generate_until_basic_request_shape():
    rec = Recorder(default=_completion("4"))
    lm = _lm(rec)
    out = lm.generate_until([_req("2+2=")], disable_tqdm=True)
    assert out == ["4"]
    req = rec.requests[0]
    assert str(req.url) == "https://api.idemcore.net/v1/chat/completions"
    assert req.headers["authorization"] == f"Bearer {TEST_KEY}"
    body = rec.bodies[0]
    assert body["model"] == DEFAULT_MODEL
    assert body["messages"] == [{"role": "user", "content": "2+2="}]
    assert body["temperature"] == 0.0
    assert body["max_tokens"] == 256
    assert body["stream"] is False
    assert "stop" not in body


def test_generate_until_preserves_order():
    def reply(body: dict[str, Any]) -> dict[str, Any]:
        return _completion("answer:" + body["messages"][-1]["content"])

    rec = Recorder(default=reply)
    lm = _lm(rec)
    contexts = [f"q{i}" for i in range(12)]
    out = lm.generate_until([_req(c, idx=i) for i, c in enumerate(contexts)], disable_tqdm=True)
    assert out == ["answer:" + c for c in contexts]


def test_generate_until_with_progress_bar():
    lm = _lm(Recorder(default=_completion("ok")))
    assert lm.generate_until([_req("a"), _req("b")]) == ["ok", "ok"]
    assert lm.generate_until([], disable_tqdm=True) == []


@pytest.mark.parametrize("model_id", SUPPORTED_MODELS)
def test_all_three_models_send_temperature_zero(model_id: str):
    rec = Recorder()
    lm = _lm(rec, model=model_id)
    lm.generate_until([_req("hi", {"temperature": 0.9})], disable_tqdm=True)
    assert rec.bodies[0]["model"] == model_id
    assert rec.bodies[0]["temperature"] == 0.0


def test_temperature_enforced_from_constructor_and_gen_kwargs():
    rec = Recorder()
    lm = _lm(rec, temperature=1.5)
    lm.generate_until(
        [_req("a", {"temperature": 0.7, "do_sample": True}), _req("b", {"temperature": "2"})],
        disable_tqdm=True,
    )
    assert [b["temperature"] for b in rec.bodies] == [0.0, 0.0]


def test_max_gen_toks_request_level_and_default():
    rec = Recorder()
    lm = _lm(rec, max_gen_toks=48)
    lm.generate_until(
        [_req("a", {"max_gen_toks": 16}), _req("b", {}), _req("c", {"max_gen_toks": "8"})],
        disable_tqdm=True,
    )
    assert [b["max_tokens"] for b in rec.bodies] == [16, 48, 8]


def test_until_string_and_list_stop_sequences():
    rec = Recorder()
    lm = _lm(rec)
    lm.generate_until(
        [
            _req("a", {"until": "\n"}),
            _req("b", {"until": ["\n", "Question:"]}),
            _req("c", {"until": []}),
        ],
        disable_tqdm=True,
    )
    assert rec.bodies[0]["stop"] == ["\n"]
    assert rec.bodies[1]["stop"] == ["\n", "Question:"]
    assert "stop" not in rec.bodies[2]


def test_client_side_truncation_at_stop_sequence():
    rec = Recorder(
        responses=[
            _completion("42\nQuestion: next"),
            _completion("yes. END more"),
            _completion("untouched"),
        ]
    )
    lm = _lm(rec)
    out = lm.generate_until(
        [
            _req("a", {"until": ["\n"]}),
            _req("b", {"until": ["STOP", " END"]}),
            _req("c", {"until": ["zzz"]}),
        ],
        disable_tqdm=True,
    )
    assert out == ["42", "yes.", "untouched"]


def test_client_side_truncation_can_be_disabled():
    rec = Recorder(default=_completion("42\nrest"))
    lm = _lm(rec, truncate_at_stop="false")
    assert lm.generate_until([_req("a", {"until": "\n"})], disable_tqdm=True) == ["42\nrest"]


def test_helpers_normalise_and_truncate():
    assert normalise_until(None) == []
    assert normalise_until("x") == ["x"]
    assert normalise_until(("a", "b")) == ["a", "b"]
    assert truncate_at_stop("abcdef", ["de", "bc"]) == "a"
    assert truncate_at_stop("abc", []) == "abc"


def test_system_prompt_and_chat_history():
    rec = Recorder()
    lm = _lm(rec, system_prompt="You answer briefly.")
    history = [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello"},
        {"role": "user", "content": "Bye"},
    ]
    chat_json = lm.apply_chat_template(history)
    lm.generate_until([_req("plain"), _req(chat_json)], disable_tqdm=True)
    assert rec.bodies[0]["messages"] == [
        {"role": "system", "content": "You answer briefly."},
        {"role": "user", "content": "plain"},
    ]
    assert rec.bodies[1]["messages"][0] == {"role": "system", "content": "You answer briefly."}
    assert rec.bodies[1]["messages"][1:] == history
    assert lm.tokenizer_name == f"idemcore-{DEFAULT_MODEL}"


def test_chat_history_with_existing_system_message_is_kept():
    rec = Recorder()
    lm = _lm(rec, system_prompt="ignored")
    history = [{"role": "system", "content": "orig"}, {"role": "user", "content": "q"}]
    lm.generate_until([_req(json.dumps(history))], disable_tqdm=True)
    assert rec.bodies[0]["messages"] == history


def test_context_to_messages_plain_brackets_is_text():
    assert context_to_messages("[1, 2, 3]") is None
    assert context_to_messages("hello") is None
    assert context_to_messages([{"role": "user", "content": "x"}]) == [
        {"role": "user", "content": "x"}
    ]


def test_multipart_content_response():
    rec = Recorder(
        default={
            "id": "x",
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": [{"type": "text", "text": "par"}, {"type": "text", "text": "t"}],
                    }
                }
            ],
        }
    )
    assert _lm(rec).generate_until([_req("a")], disable_tqdm=True) == ["part"]


def test_null_content_returns_empty_string():
    rec = Recorder(default=_completion(None))
    assert _lm(rec).generate_until([_req("a")], disable_tqdm=True) == [""]


# ------------------------------------------------------------- unimplemented
def test_loglikelihood_raises_not_implemented():
    lm = _lm(Recorder())
    req = Instance(request_type="loglikelihood", doc={}, arguments=("ctx", " cont"), idx=0)
    with pytest.raises(NotImplementedError, match="log-probabilities"):
        lm.loglikelihood([req])


def test_loglikelihood_rolling_raises_not_implemented():
    lm = _lm(Recorder())
    req = Instance(request_type="loglikelihood_rolling", doc={}, arguments=("text",), idx=0)
    with pytest.raises(NotImplementedError, match="loglikelihood_rolling"):
        lm.loglikelihood_rolling([req])


# ------------------------------------------------------------------ receipts
def test_receipt_recorded_in_ledger():
    receipt, _ = _make_signed_receipt()
    rec = Recorder(default=_completion("ok", receipt=receipt))
    lm = _lm(rec)
    lm.generate_until([_req("a"), _req("b")], disable_tqdm=True)
    assert len(lm.receipts) == 2
    assert lm.last_receipt == receipt
    entry = lm.last_receipt_entry
    assert entry is not None
    assert entry.response_id == "chatcmpl-1"
    assert verify_receipt(entry.receipt, expected_sha256=entry.receipt_sha256).valid
    lm.clear_receipts()
    assert lm.receipts == []
    assert lm.last_receipt is None
    assert lm.receipt_entries == []


def test_receipt_from_response_header():
    receipt, _ = _make_signed_receipt()
    headers = {"x-idemcore-receipt": json.dumps(receipt)}
    rec = Recorder(default=httpx.Response(200, json=_completion("ok"), headers=headers))
    lm = _lm(rec)
    lm.generate_until([_req("a")], disable_tqdm=True)
    assert lm.last_receipt == receipt


def test_no_receipt_means_empty_ledger():
    lm = _lm(Recorder())
    lm.generate_until([_req("a")], disable_tqdm=True)
    assert lm.receipts == []


def test_receipt_log_path_writes_jsonl(tmp_path):
    receipt, _ = _make_signed_receipt()
    path = tmp_path / "logs" / "receipts.jsonl"
    rec = Recorder(responses=[_completion("a", receipt=receipt), _completion("b")])
    lm = _lm(rec, receipt_log_path=str(path))
    lm.generate_until([_req("a"), _req("b")], disable_tqdm=True)
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 2
    assert lines[0]["receipt"] == receipt
    assert verify_receipt(lines[0]["receipt"], expected_sha256=lines[0]["receipt_sha256"]).valid
    assert lines[1]["receipt"] is None
    assert lines[1]["receipt_sha256"] is None
    assert sorted(line["request_index"] for line in lines) == [0, 1]


def test_receipt_log_path_thread_safe_writes(tmp_path):
    receipt, _ = _make_signed_receipt()
    path = tmp_path / "receipts.jsonl"
    lm = _lm(Recorder(default=_completion("a", receipt=receipt)), receipt_log_path=path)

    def worker(n: int) -> None:
        for _ in range(10):
            lm.generate_one(f"q{n}")

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 60
    assert sorted(line["request_index"] for line in lines) == list(range(60))
    assert len(lm.receipts) == 60


def test_ledger_thread_safe_concurrency():
    ledger = ReceiptLedger()

    def worker() -> None:
        for i in range(50):
            ledger.record({"i": i})

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(ledger) == 400
    assert len(ledger.receipt_entries) == 400


def test_ledger_returns_copies():
    ledger = ReceiptLedger()
    ledger.record({"a": [1]})
    got = ledger.last_receipt
    assert got is not None
    got["a"].append(2)
    assert ledger.last_receipt == {"a": [1]}


def test_verify_receipt_valid():
    receipt, public_raw = _make_signed_receipt()
    result = verify_receipt(receipt, public_key=public_raw)
    assert result.valid and result.signature_verified


def test_verify_receipt_tampered_payload():
    receipt, _ = _make_signed_receipt()
    receipt["output_preview"] = "changed"
    assert not verify_receipt(receipt).valid


def test_verify_receipt_sha_mismatch():
    receipt, _ = _make_signed_receipt()
    result = verify_receipt(receipt, expected_sha256="00" * 32)
    assert not result.valid


def test_verify_receipt_missing():
    assert not verify_receipt(None).valid
    assert not verify_receipt({}).valid


def test_verify_receipt_missing_signature():
    receipt, _ = _make_signed_receipt()
    del receipt["signature"]
    result = verify_receipt(receipt)
    assert not result.valid
    assert result.reason == "missing_signature"


def test_verify_receipt_wrong_key():
    receipt, _ = _make_signed_receipt()
    other = (
        Ed25519PrivateKey.generate()
        .public_key()
        .public_bytes(encoding=serialization.Encoding.Raw, format=serialization.PublicFormat.Raw)
    )
    assert not verify_receipt(receipt, public_key=other).valid


# -------------------------------------------------------------- error cases
def test_http_error_raises():
    rec = Recorder(default=(401, {"error": {"message": "bad key"}}))
    with pytest.raises(IdemcoreAPIError, match="401.*bad key") as info:
        _lm(rec).generate_until([_req("a")], disable_tqdm=True)
    assert info.value.status_code == 401


def test_retry_on_503_then_success(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("idemcore_lm_eval.model.time.sleep", lambda s: None)
    rec = Recorder(responses=[(503, {"error": "busy"}), _completion("ok")])
    lm = _lm(rec, max_retries=2)
    assert lm.generate_until([_req("a")], disable_tqdm=True) == ["ok"]
    assert len(rec.requests) == 2


def test_retry_exhausted_raises(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("idemcore_lm_eval.model.time.sleep", lambda s: None)
    rec = Recorder(default=(500, {"error": "down"}))
    with pytest.raises(IdemcoreAPIError, match="500"):
        _lm(rec, max_retries=1).generate_until([_req("a")], disable_tqdm=True)
    assert len(rec.requests) == 2


def test_transport_error_raises():
    def boom(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("no route", request=request)

    client = httpx.Client(transport=httpx.MockTransport(boom))
    lm = IdemcoreLM(api_key=TEST_KEY, http_client=client, max_retries=0)
    with pytest.raises(IdemcoreAPIError, match="ConnectError"):
        lm.generate_until([_req("a")], disable_tqdm=True)


def test_invalid_json_raises():
    rec = Recorder(default=(200, "not json"))
    with pytest.raises(IdemcoreAPIError, match="not valid JSON"):
        _lm(rec).generate_until([_req("a")], disable_tqdm=True)


def test_error_object_in_200_raises():
    rec = Recorder(default={"error": {"message": "quota"}})
    with pytest.raises(IdemcoreAPIError, match="quota"):
        _lm(rec).generate_until([_req("a")], disable_tqdm=True)


def test_missing_choices_raises():
    rec = Recorder(default={"id": "x", "choices": []})
    with pytest.raises(IdemcoreAPIError, match="choices"):
        _lm(rec).generate_until([_req("a")], disable_tqdm=True)


def test_close_is_safe_for_external_client():
    lm = _lm(Recorder())
    lm.close()
    owned = IdemcoreLM(api_key=TEST_KEY)
    owned.get_client()
    owned.close()
    assert owned._client is None
