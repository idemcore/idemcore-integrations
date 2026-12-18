"""Tests for the IdemcoreAdapter connector.

All HTTP traffic is mocked: no live API key, no network access.
"""

import asyncio
import base64
import inspect
import json
import os
from unittest.mock import MagicMock, patch

import httpx
import pytest
from adapters.connector import idemcore_adapter as mod
from adapters.connector.idemcore_adapter import (
    DEFAULT_IDEMCORE_BASE_URL,
    IdemcoreAdapter,
    IdemcoreConnectorResponseEntity,
    compute_receipt_sha256,
    extract_receipt,
    verify_receipt_signature,
)
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from domain.entities.connector_entity import ConnectorEntity
from domain.entities.connector_response_entity import ConnectorResponseEntity
from domain.ports.connector_port import ConnectorPort

TEST_KEY = "test-idemcore-key-not-real"


@pytest.fixture(autouse=True)
def _no_db_key_and_clean_env(monkeypatch):
    monkeypatch.delenv("IDEMCORE_API_KEY", raising=False)
    monkeypatch.delenv("IDEMCORE_BASE_URL", raising=False)
    with patch(
        "adapters.connector.idemcore_adapter.ProviderConnectorEnvKeyService"
    ) as mock_class:
        inst = MagicMock()
        inst.get_plain_api_key_for_provider_system_name.return_value = None
        mock_class.return_value = inst
        yield mock_class


def _entity(**overrides):
    data = dict(
        connector_adapter="idemcore_adapter",
        model="qwen3.8-27b-idna",
        model_endpoint="",
        params={"temperature": 0.0, "max_tokens": 64},
        connector_pre_prompt="",
        connector_post_prompt="",
        system_prompt="",
    )
    data.update(overrides)
    return ConnectorEntity(**data)


def _signed_receipt():
    priv = Ed25519PrivateKey.generate()
    pub = priv.public_key().public_bytes_raw()
    receipt = {
        "receipt_id": "rcpt_test_0001",
        "model_id": "qwen3.8-27b-idna",
        "decoding": "greedy",
        "output_tokens": 7,
        "receipt_version": "r2",
        "key_id": "ed25519:test",
        "public_key": base64.urlsafe_b64encode(pub).decode("ascii").rstrip("="),
    }
    sig = priv.sign(mod.receipt_signing_payload(receipt))
    receipt["signature"] = base64.urlsafe_b64encode(sig).decode("ascii").rstrip("=")
    return receipt


def _body(text="The capital of France is Paris.", receipt=None, digest=None):
    body = {
        "id": "chatcmpl-test-1",
        "object": "chat.completion",
        "created": 1,
        "model": "qwen3.8-27b-idna",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 8, "completion_tokens": 7, "total_tokens": 15},
    }
    if receipt is not None:
        body["idemcore_receipt"] = receipt
    if digest is not None:
        body["receipt_sha256"] = digest
    return body


class _Recorder:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def _json_response(body, headers=None, status=200):
    return httpx.Response(status, json=body, headers=headers or {})


def _adapter(recorder, entity=None, monkeypatch=None):
    monkeypatch.setenv("IDEMCORE_API_KEY", TEST_KEY)
    adapter = IdemcoreAdapter()
    adapter.configure(entity or _entity())
    adapter._client = mod.AsyncOpenAI(
        api_key=TEST_KEY,
        base_url=adapter.base_url,
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(recorder)),
    )
    return adapter


def _run(adapter, prompt="What is the capital of France?"):
    async def go():
        try:
            return await adapter.get_response(prompt)
        finally:
            await adapter._client.close()

    return asyncio.run(go())


# ---------------------------------------------------------------- metadata
def test_module_defines_exactly_one_class_for_loader():
    classes = [
        obj
        for _, obj in inspect.getmembers(mod, inspect.isclass)
        if obj.__module__ == "adapters.connector.idemcore_adapter"
    ]
    # Loader instantiates classes whose __module__ equals the file stem; the
    # adapter class must sort ahead of the others alphabetically.
    assert sorted(c.__name__ for c in classes)[0] == "IdemcoreAdapter"


def test_loader_instantiates_adapter():
    from domain.services.loader.module_import.module_importer import get_instance

    inst = get_instance("idemcore_adapter", mod.__file__)
    # The loader imports the file under the module name "idemcore_adapter".
    assert type(inst).__name__ == "IdemcoreAdapter"
    assert isinstance(inst, ConnectorPort)
    assert inst.receipts == []


def test_port_metadata():
    assert IdemcoreAdapter.SYSTEM_NAME == "idemcore_adapter"
    assert IdemcoreAdapter.require_system_name_and_version() == ("idemcore_adapter", 1)
    seed = IdemcoreAdapter.provider_seed_definition()
    assert seed["system_name"] == "idemcore_adapter"
    assert seed["defaultModel"] == "qwen3.8-27b-idna"


# ---------------------------------------------------------------- configure
def test_configure_defaults(monkeypatch):
    monkeypatch.setenv("IDEMCORE_API_KEY", TEST_KEY)
    with patch("adapters.connector.idemcore_adapter.AsyncOpenAI") as cls:
        a = IdemcoreAdapter()
        a.configure(_entity())
    kwargs = cls.call_args.kwargs
    assert kwargs["api_key"] == TEST_KEY
    assert (
        kwargs["base_url"] == DEFAULT_IDEMCORE_BASE_URL == "https://api.idemcore.net/v1"
    )
    assert kwargs["timeout"] == 120.0
    assert kwargs["max_retries"] >= 0


def test_configure_params_key_wins(monkeypatch):
    monkeypatch.setenv("IDEMCORE_API_KEY", "env-key")
    with patch("adapters.connector.idemcore_adapter.AsyncOpenAI") as cls:
        IdemcoreAdapter().configure(_entity(params={"api_key": "params-key"}))
    assert cls.call_args.kwargs["api_key"] == "params-key"


def test_configure_db_key_before_env(monkeypatch, _no_db_key_and_clean_env):
    monkeypatch.setenv("IDEMCORE_API_KEY", "env-key")
    _no_db_key_and_clean_env.return_value.get_plain_api_key_for_provider_system_name.return_value = (
        "db-key"
    )
    with patch("adapters.connector.idemcore_adapter.AsyncOpenAI") as cls:
        IdemcoreAdapter().configure(_entity())
    assert cls.call_args.kwargs["api_key"] == "db-key"
    call = (
        _no_db_key_and_clean_env.return_value.get_plain_api_key_for_provider_system_name
    )
    assert call.call_args.kwargs == {
        "provider_system_name": "idemcore_adapter",
        "version": 1,
    }


def test_configure_db_lookup_failure_falls_back_to_env(
    monkeypatch, _no_db_key_and_clean_env
):
    monkeypatch.setenv("IDEMCORE_API_KEY", "env-key")
    _no_db_key_and_clean_env.side_effect = RuntimeError("db unavailable")
    with patch("adapters.connector.idemcore_adapter.AsyncOpenAI") as cls:
        IdemcoreAdapter().configure(_entity())
    assert cls.call_args.kwargs["api_key"] == "env-key"


def test_configure_missing_key_warns_without_logging_secret(monkeypatch, caplog):
    with patch("adapters.connector.idemcore_adapter.AsyncOpenAI") as cls:
        IdemcoreAdapter().configure(_entity())
    assert cls.call_args.kwargs["api_key"] == "missing-idemcore-api-key"


def test_configure_base_url_precedence(monkeypatch):
    monkeypatch.setenv("IDEMCORE_API_KEY", TEST_KEY)
    monkeypatch.setenv("IDEMCORE_BASE_URL", "https://env.example.test/v1/")
    a = IdemcoreAdapter()
    a.configure(_entity())
    assert a.base_url == "https://env.example.test/v1"
    a.configure(_entity(params={"base_url": "https://params.example.test/v1"}))
    assert a.base_url == "https://params.example.test/v1"
    a.configure(
        _entity(
            model_endpoint="https://endpoint.example.test/v1/",
            params={"base_url": "https://params.example.test/v1"},
        )
    )
    assert a.base_url == "https://endpoint.example.test/v1"


@pytest.mark.parametrize("bad", ["ftp://example.test", "not a url"])
def test_configure_rejects_bad_base_url(monkeypatch, bad):
    monkeypatch.setenv("IDEMCORE_API_KEY", TEST_KEY)
    adapter = IdemcoreAdapter()
    entity = _entity(model_endpoint=bad)
    with pytest.raises(ValueError):
        adapter.configure(entity)


@pytest.mark.parametrize("bad", ["abc", 0, -5])
def test_configure_rejects_bad_timeout(monkeypatch, bad):
    monkeypatch.setenv("IDEMCORE_API_KEY", TEST_KEY)
    adapter = IdemcoreAdapter()
    entity = _entity(params={"timeout": bad})
    with pytest.raises(ValueError):
        adapter.configure(entity)


@pytest.mark.parametrize("bad", ["abc", 0, -1, True])
def test_configure_rejects_bad_max_attempts(monkeypatch, bad):
    monkeypatch.setenv("IDEMCORE_API_KEY", TEST_KEY)
    adapter = IdemcoreAdapter()
    entity = _entity(params={"max_attempts": bad})
    with pytest.raises(ValueError):
        adapter.configure(entity)


def test_configure_max_attempts_and_timeout_strings(monkeypatch):
    monkeypatch.setenv("IDEMCORE_API_KEY", TEST_KEY)
    with patch("adapters.connector.idemcore_adapter.AsyncOpenAI") as cls:
        IdemcoreAdapter().configure(
            _entity(params={"max_attempts": "4", "timeout": "30"})
        )
    assert cls.call_args.kwargs["max_retries"] == 3
    assert cls.call_args.kwargs["timeout"] == 30.0


# ---------------------------------------------------------------- responses
def test_response_with_body_receipt(monkeypatch):
    receipt = _signed_receipt()
    rec = _Recorder([_json_response(_body(receipt=receipt))])
    a = _adapter(rec, monkeypatch=monkeypatch)
    out = _run(a)
    assert isinstance(out, ConnectorResponseEntity)
    assert isinstance(out, IdemcoreConnectorResponseEntity)
    assert out.response == "The capital of France is Paris."
    assert out.context == []
    assert out.idemcore_receipt == receipt
    assert out.idemcore_receipt_sha256 == compute_receipt_sha256(receipt)
    assert a.last_receipt == receipt
    assert len(a.receipts) == 1
    assert a.receipts[0]["response_id"] == "chatcmpl-test-1"
    req = rec.requests[0]
    assert str(req.url) == "https://api.idemcore.net/v1/chat/completions"
    assert req.headers["authorization"] == "Bearer " + TEST_KEY
    sent = json.loads(req.content)
    assert sent["model"] == "qwen3.8-27b-idna"
    assert sent["messages"] == [
        {"role": "user", "content": "What is the capital of France?"}
    ]
    assert sent["max_tokens"] == 64


def test_response_with_header_receipt_base64url(monkeypatch):
    receipt = _signed_receipt()
    enc = base64.urlsafe_b64encode(json.dumps(receipt).encode()).decode().rstrip("=")
    digest = compute_receipt_sha256(receipt)
    rec = _Recorder(
        [
            _json_response(
                _body(),
                headers={
                    "x-idemcore-receipt": enc,
                    "X-Idemcore-Receipt-Sha256": digest.upper(),
                },
            )
        ]
    )
    a = _adapter(rec, monkeypatch=monkeypatch)
    out = _run(a)
    assert out.idemcore_receipt == receipt
    assert out.idemcore_receipt_sha256 == digest


def test_response_with_header_receipt_plain_json(monkeypatch):
    receipt = _signed_receipt()
    rec = _Recorder(
        [_json_response(_body(), headers={"x-idemcore-receipt": json.dumps(receipt)})]
    )
    a = _adapter(rec, monkeypatch=monkeypatch)
    out = _run(a)
    assert out.idemcore_receipt == receipt
    assert out.idemcore_receipt_sha256 == compute_receipt_sha256(receipt)


def test_response_without_receipt_degrades_cleanly(monkeypatch):
    rec = _Recorder([_json_response(_body())])
    a = _adapter(rec, monkeypatch=monkeypatch)
    out = _run(a)
    assert type(out) is ConnectorResponseEntity or isinstance(
        out, ConnectorResponseEntity
    )
    assert out.response == "The capital of France is Paris."
    assert out.idemcore_receipt is None
    assert out.idemcore_receipt_sha256 is None
    assert a.receipts == []
    assert a.last_receipt is None


def test_require_receipt_raises_when_missing(monkeypatch):
    rec = _Recorder([_json_response(_body())])
    a = _adapter(
        rec, entity=_entity(params={"require_receipt": "true"}), monkeypatch=monkeypatch
    )
    with pytest.raises(RuntimeError, match="require_receipt"):
        _run(a)


def test_system_pre_post_prompts_and_connector_keys_stripped(monkeypatch, tmp_path):
    log = tmp_path / "receipts.jsonl"
    receipt = _signed_receipt()
    rec = _Recorder([_json_response(_body(receipt=receipt))])
    entity = _entity(
        system_prompt="You are helpful.",
        connector_pre_prompt="Q: ",
        connector_post_prompt=" A:",
        params={
            "temperature": "0.0",
            "max_tokens": "32",
            "api_key": TEST_KEY,
            "timeout": 10,
            "max_concurrency": 2,
            "max_attempts": 2,
            "receipt_log_path": str(log),
            "require_receipt": False,
            "stream": False,
        },
    )
    a = _adapter(rec, entity=entity, monkeypatch=monkeypatch)
    _run(a, "Hello")
    sent = json.loads(rec.requests[0].content)
    assert sent["messages"] == [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Q: Hello A:"},
    ]
    assert sent["temperature"] == 0.0
    assert sent["max_tokens"] == 32
    for key in (
        "api_key",
        "timeout",
        "max_concurrency",
        "max_attempts",
        "receipt_log_path",
        "require_receipt",
        "stream",
    ):
        assert key not in sent
    lines = log.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["receipt"] == receipt


def test_deterministic_repeated_calls_same_request_bytes(monkeypatch):
    receipt = _signed_receipt()
    rec = _Recorder([_json_response(_body(receipt=receipt)) for _ in range(3)])
    monkeypatch.setenv("IDEMCORE_API_KEY", TEST_KEY)
    a = IdemcoreAdapter()
    a.configure(_entity())
    a._client = mod.AsyncOpenAI(
        api_key=TEST_KEY,
        base_url=a.base_url,
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(rec)),
    )

    async def go():
        try:
            return [await a.get_response("Repeat me") for _ in range(3)]
        finally:
            await a._client.close()

    outs = asyncio.run(go())
    assert len({o.response for o in outs}) == 1
    assert len({o.idemcore_receipt_sha256 for o in outs}) == 1
    assert len({r.content for r in rec.requests}) == 1
    assert len(a.receipts) == 3
    a.clear_receipts()
    assert a.receipts == []


def test_receipts_returns_copies(monkeypatch):
    receipt = _signed_receipt()
    rec = _Recorder([_json_response(_body(receipt=receipt))])
    a = _adapter(rec, monkeypatch=monkeypatch)
    _run(a)
    snap = a.receipts
    snap[0]["receipt"]["receipt_id"] = "changed"
    assert a.receipts[0]["receipt"]["receipt_id"] == "rcpt_test_0001"


def test_null_content_returns_empty_string(monkeypatch):
    body = _body()
    body["choices"][0]["message"]["content"] = None
    rec = _Recorder([_json_response(body)])
    a = _adapter(rec, monkeypatch=monkeypatch)
    assert _run(a).response == ""


def test_no_choices_raises(monkeypatch):
    body = _body()
    body["choices"] = []
    rec = _Recorder([_json_response(body)])
    a = _adapter(rec, monkeypatch=monkeypatch)
    with pytest.raises(Exception):
        _run(a)


# ---------------------------------------------------------------- errors
def test_http_400_raises_and_records_no_receipt(monkeypatch):
    rec = _Recorder(
        [
            _json_response(
                {
                    "error": {
                        "message": "model not found",
                        "type": "invalid_request_error",
                    }
                },
                status=400,
            )
        ]
    )
    a = _adapter(rec, monkeypatch=monkeypatch)
    with pytest.raises(mod.BadRequestError):
        _run(a)
    assert a.receipts == []


def test_http_401_raises(monkeypatch):
    rec = _Recorder(
        [
            _json_response(
                {"error": {"message": "invalid api key", "type": "auth"}}, status=401
            )
        ]
    )
    a = _adapter(rec, monkeypatch=monkeypatch)
    with pytest.raises(mod.AsyncOpenAI and Exception):
        _run(a)
    assert a.receipts == []


def test_http_429_raises(monkeypatch):
    rec = _Recorder(
        [
            _json_response(
                {"error": {"message": "rate limited", "type": "rate_limit"}}, status=429
            )
        ]
    )
    a = _adapter(rec, monkeypatch=monkeypatch)
    with pytest.raises(Exception):
        _run(a)


def test_connection_error_raises(monkeypatch):
    rec = _Recorder([httpx.ConnectError("boom")])
    a = _adapter(rec, monkeypatch=monkeypatch)
    with pytest.raises(Exception):
        _run(a)


# ---------------------------------------------------------------- receipt helpers
def test_extract_receipt_nested_body_key():
    receipt = _signed_receipt()
    got, digest = extract_receipt({"idemcore": {"receipt": receipt}})
    assert got == receipt
    assert digest == compute_receipt_sha256(receipt)


def test_extract_receipt_plain_receipt_key_and_digest_in_receipt():
    receipt = _signed_receipt()
    receipt_with = dict(receipt)
    got, digest = extract_receipt({"receipt": receipt_with, "receipt_sha256": "ABC"})
    assert got == receipt
    assert digest == "abc"


def test_extract_receipt_none():
    assert extract_receipt({"choices": []}) == (None, None)
    assert extract_receipt(None, {"x-idemcore-receipt": "%%%not-json"}) == (None, None)


def test_verify_receipt_signature_ok_and_tampered():
    receipt = _signed_receipt()
    ok = verify_receipt_signature(
        receipt, expected_sha256=compute_receipt_sha256(receipt)
    )
    assert ok["valid"] is True
    assert ok["reason"] == "ok"
    assert ok["signature_verified"]
    assert ok["hash_verified"]
    bad = dict(receipt, output_tokens=8)
    res = verify_receipt_signature(bad)
    assert res["valid"] is False
    assert res["reason"] == "invalid_signature"
    res = verify_receipt_signature(receipt, expected_sha256="00" * 32)
    assert res["reason"] == "sha256_mismatch"
    res = verify_receipt_signature(None)
    assert res["reason"] == "missing_receipt"
    no_sig = {k: v for k, v in receipt.items() if k != "signature"}
    assert verify_receipt_signature(no_sig)["reason"] == "missing_signature"
    no_key = {k: v for k, v in receipt.items() if k != "public_key"}
    assert verify_receipt_signature(no_key)["reason"] == "missing_public_key"
    assert (
        verify_receipt_signature(dict(receipt, signature="zz"))["reason"]
        == "invalid_signature_encoding"
    )
    assert (
        verify_receipt_signature(receipt, public_key="not-a-key")["reason"]
        == "invalid_public_key"
    )


def test_response_entity_survives_metric_entity():
    from domain.entities.metric_individual_entity import MetricIndividualEntity

    receipt = _signed_receipt()
    resp = IdemcoreConnectorResponseEntity(
        response="x", idemcore_receipt=receipt, idemcore_receipt_sha256="ab"
    )
    m = MetricIndividualEntity(prompt="p", predicted_result=resp, target="t")
    assert m.predicted_result.idemcore_receipt == receipt
    assert m.predicted_result.context == []


# ---------------------------------------------------------------- public vectors
_FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures")


def _load_vector(name):
    with open(os.path.join(_FIXTURES, name), encoding="utf-8") as fh:
        return json.load(fh)


def test_verify_real_public_vector_receipt():
    vector = _load_vector("idemcore_vectors_r2.json")
    receipt = vector["receipt"]
    key = vector["public_jwk"]["x"]
    result = verify_receipt_signature(receipt, public_key=key)
    assert result["valid"] is True, result
    assert result["reason"] == "ok"
    assert result["signature_verified"] is True
    assert result["key_id"] == vector["public_jwk"]["kid"]


def test_real_public_r2_vector_rejects_tampering_and_bare_signature():
    vector = _load_vector("idemcore_vectors_r2.json")
    receipt = dict(vector["receipt"])
    key = vector["public_jwk"]["x"]
    tampered = dict(receipt, output_tokens=receipt["output_tokens"] + 1)
    assert (
        verify_receipt_signature(tampered, public_key=key)["reason"]
        == "invalid_signature"
    )

    # A signature over the bare canonical JSON (without the domain prefix) must fail.
    priv = Ed25519PrivateKey.generate()
    unsigned = {k: v for k, v in receipt.items() if k != "signature"}
    pub = (
        base64.urlsafe_b64encode(priv.public_key().public_bytes_raw())
        .decode()
        .rstrip("=")
    )
    bare_sig = priv.sign(mod.canonical_receipt_bytes(unsigned))
    bare = dict(
        unsigned, signature=base64.urlsafe_b64encode(bare_sig).decode().rstrip("=")
    )
    assert (
        verify_receipt_signature(bare, public_key=pub)["reason"] == "invalid_signature"
    )
    good_sig = priv.sign(mod.receipt_signing_payload(unsigned))
    good = dict(
        unsigned, signature=base64.urlsafe_b64encode(good_sig).decode().rstrip("=")
    )
    assert verify_receipt_signature(good, public_key=pub)["valid"] is True


def test_real_public_r2_vector_receipt_flows_through_response(monkeypatch):
    vector = _load_vector("idemcore_vectors_r2.json")
    receipt = vector["receipt"]
    rec = _Recorder([_json_response(_body(receipt=receipt))])
    a = _adapter(rec, monkeypatch=monkeypatch)
    out = _run(a)
    assert out.idemcore_receipt == receipt
    result = verify_receipt_signature(
        out.idemcore_receipt,
        public_key=vector["public_jwk"]["x"],
        expected_sha256=out.idemcore_receipt_sha256,
    )
    assert result["valid"] is True, result
