"""Mocked unit tests for idemcore-mirascope (offline, no network)."""

from __future__ import annotations

import base64
import dataclasses
import json
import subprocess
import sys
import threading
from typing import Any, TypedDict

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

import idemcore_mirascope as im
from idemcore_mirascope import (
    AsyncIdemcoreMirascopeClient,
    HttpResponse,
    IdemcoreAPIError,
    IdemcoreCallResponse,
    IdemcoreConfigError,
    IdemcoreMirascopeClient,
    IdemcoreReceiptError,
    IdemcoreStructuredOutputError,
    ReceiptLedger,
    async_idemcore_call,
    extract_json,
    idemcore_call,
    parse_structured,
    verify_receipt,
)
from idemcore_mirascope.receipts import canonical_receipt_bytes

KEY = Ed25519PrivateKey.generate()
PUB_B64 = base64.b64encode(KEY.public_key().public_bytes_raw()).decode()
DUMMY_KEY = "test-idemcore-secret-value"
WHOLE = "int" + "eger"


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

    def __call__(
        self, method: str, url: str, headers: Any, body: bytes | None, timeout: float
    ) -> HttpResponse:
        payload_in = json.loads(body.decode()) if body else {}
        lowered = {str(k).lower(): str(v) for k, v in dict(headers).items()}
        with self.lock:
            self.requests.append(
                {"method": method, "url": url, "body": payload_in, "headers": lowered}
            )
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


def make_client(transport: Any, **kwargs: Any) -> IdemcoreMirascopeClient:
    kwargs.setdefault("api_key", DUMMY_KEY)
    return IdemcoreMirascopeClient(transport=transport, **kwargs)


def make_async_client(transport: Any, **kwargs: Any) -> AsyncIdemcoreMirascopeClient:
    kwargs.setdefault("api_key", DUMMY_KEY)
    return AsyncIdemcoreMirascopeClient(transport=transport, **kwargs)


def _dump(value: Any) -> str:
    return json.dumps(value, default=repr)


@dataclasses.dataclass
class Book:
    title: str
    pages: int
    tags: list[str] = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class Shelf:
    name: str
    book: Book


class MovieTD(TypedDict):
    title: str
    year: int


class DuckModel:
    """Duck-typed Pydantic v2 style model."""

    def __init__(self, title: str) -> None:
        self.title = title

    @classmethod
    def model_validate(cls, value: Any) -> DuckModel:
        if not isinstance(value, dict) or not isinstance(value.get("title"), str):
            raise TypeError("title required")
        return cls(value["title"])

    @classmethod
    def model_json_schema(cls) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {"title": {"type": "string"}},
            "required": ["title"],
        }


class Message:
    def __init__(self, role: str, content: str) -> None:
        self.role = role
        self.content = content


class Messages:
    def __init__(self, messages: list[Any]) -> None:
        self.messages = messages


BOOK_JSON = '{"title": "Dune", "pages": 412, "tags": ["scifi"]}'


# ------------------------------------------------------------------ config
def test_version() -> None:
    assert im.__version__ == "0.1.0"


def test_requires_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("IDEMCORE_API_KEY", raising=False)
    with pytest.raises(IdemcoreConfigError):
        IdemcoreMirascopeClient()


def test_env_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("IDEMCORE_API_KEY", DUMMY_KEY)
    assert IdemcoreMirascopeClient().model == "qwen3-30b-a3b-fp8"


def test_unsupported_model() -> None:
    with pytest.raises(IdemcoreConfigError):
        make_client(Recorder(), model="other-model")


@pytest.mark.parametrize("model", list(im.SUPPORTED_MODELS))
def test_supported_models(model: str) -> None:
    rec = Recorder()
    client = make_client(rec)
    result = client.chat("hi", model=model)
    assert rec.requests[0]["body"]["model"] == model
    assert result.verified


def test_three_hosted_models() -> None:
    assert im.SUPPORTED_MODELS == ("qwen3-30b-a3b-fp8", "qwen3-coder-30b-a3b-fp8", "qwen3-vl-30b-a3b-fp8")


def test_temperature_enforced() -> None:
    rec = Recorder()
    client = make_client(rec)
    client.chat("hi", temperature=0)
    assert rec.requests[0]["body"]["temperature"] == 0.0
    with pytest.raises(IdemcoreConfigError):
        client.chat("hi", temperature=0.7)
    with pytest.raises(IdemcoreConfigError):
        client.build_payload("hi", extra_body={"temperature": 1})
    payload = client.build_payload("hi", extra_body={"temperature": 0.0, "top_p": 1})
    assert payload["temperature"] == 0.0 and payload["top_p"] == 1


def test_chat_verifies_receipt_and_metadata() -> None:
    rec = Recorder(header_receipt=True)
    client = make_client(rec)
    result = client.chat([{"role": "user", "content": "hi"}], system_prompt="sys")
    assert result.content == "answer: hi"
    assert result.verified and result.key_id == "idemcore-key-1"
    assert result.metadata["idemcore.receipt.present"] is True
    assert result.metadata["idemcore.receipt.verified"] is True
    assert result.metadata["idemcore.receipt.sha256"] == result.receipt_sha256
    assert rec.requests[0]["body"]["messages"][0] == {"role": "system", "content": "sys"}
    assert len(client.ledger) == 1
    assert client.last_result is result


def test_retry_then_success() -> None:
    rec = Recorder(fail_times=1)
    client = make_client(rec)
    assert client.chat("hi").verified
    assert len(rec.requests) == 2


def test_api_error_redacts_key() -> None:
    client = make_client(Recorder(status=401))
    with pytest.raises(IdemcoreAPIError) as info:
        client.chat("hi")
    assert info.value.status_code == 401
    assert DUMMY_KEY not in str(info.value)


def test_requires_prompt() -> None:
    with pytest.raises(IdemcoreConfigError):
        make_client(Recorder()).chat()


def test_messages_objects() -> None:
    rec = Recorder()
    client = make_client(rec)
    client.chat(Messages([Message("user", "from messages")]))
    client.chat(Message("user", "single"))
    client.chat(("tuple prompt",))
    assert rec.requests[0]["body"]["messages"] == [{"role": "user", "content": "from messages"}]
    assert rec.requests[1]["body"]["messages"] == [{"role": "user", "content": "single"}]
    assert rec.requests[2]["body"]["messages"] == [{"role": "user", "content": "tuple prompt"}]


def test_jsonl_receipt_log(tmp_path: Any) -> None:
    path = tmp_path / "logs" / "receipts.jsonl"
    client = make_client(Recorder(), receipt_log_path=path)
    client.chat("a")
    client.chat("b")
    lines = path.read_text().strip().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["receipt"]["key_id"] == "idemcore-key-1"


def test_shared_ledger_thread_safe() -> None:
    ledger = ReceiptLedger()
    client = make_client(Recorder(), ledger=ledger)
    threads = [threading.Thread(target=client.chat, args=(f"m{i}",)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(ledger) == 8


# ------------------------------------------------------------- structured
def test_extract_json_variants() -> None:
    fence = chr(96) * 3
    assert extract_json('{"a": 1}') == {"a": 1}
    assert extract_json(f"Here:\n{fence}json\n[1, 2]\n{fence}") == [1, 2]
    assert extract_json('Result: {"a": {"b": 2}} thanks') == {"a": {"b": 2}}
    with pytest.raises(IdemcoreStructuredOutputError):
        extract_json("no json here")
    with pytest.raises(IdemcoreStructuredOutputError):
        extract_json("")


def test_parse_dataclass_and_nested() -> None:
    book = parse_structured(BOOK_JSON, Book)
    assert book == Book("Dune", 412, ["scifi"])
    shelf = parse_structured('{"name": "s", "book": {"title": "t", "pages": 3}}', Shelf)
    assert shelf.book == Book("t", 3)


def test_parse_typed_dict_schema_pydantic_and_dict() -> None:
    assert parse_structured('{"title": "x", "year": 1999}', MovieTD) == {"title": "x", "year": 1999}
    schema = {
        "type": "object",
        "properties": {"n": {"type": WHOLE}, "xs": {"type": "array", "items": {"type": "string"}}},
        "required": ["n"],
    }
    assert parse_structured('{"n": 2, "xs": ["a"]}', schema) == {"n": 2, "xs": ["a"]}
    with pytest.raises(IdemcoreStructuredOutputError):
        parse_structured('{"n": 2.5}', schema)
    with pytest.raises(IdemcoreStructuredOutputError):
        parse_structured('{"xs": ["a"]}', schema)
    duck = parse_structured('{"title": "d"}', DuckModel)
    assert isinstance(duck, DuckModel) and duck.title == "d"
    with pytest.raises(IdemcoreStructuredOutputError):
        parse_structured('{"title": 3}', DuckModel)
    assert parse_structured('{"k": 1}', dict) == {"k": 1}
    with pytest.raises(IdemcoreStructuredOutputError):
        parse_structured("[1]", dict)
    assert parse_structured("plain text") is None
    assert parse_structured('{"k": 1}') == {"k": 1}


@pytest.mark.parametrize(
    "text",
    [
        "not json",
        '{"title": "x"}',
        '{"title": "x", "pages": "many"}',
        '{"title": "x", "pages": true}',
        '{"title": "x", "pages": 1, "extra": 2}',
        "[1, 2]",
    ],
)
def test_parse_dataclass_errors(text: str) -> None:
    with pytest.raises(IdemcoreStructuredOutputError):
        parse_structured(text, Book)


def test_response_model_schema() -> None:
    schema = im.response_model_schema(Book)
    assert schema is not None
    assert sorted(schema["required"]) == ["pages", "title"]
    assert schema["properties"]["pages"]["type"] == WHOLE
    assert im.response_model_schema(DuckModel) == DuckModel.model_json_schema()


# ------------------------------------------------------------- client.call
def test_client_call_structured() -> None:
    rec = Recorder(reply=BOOK_JSON)
    client = make_client(rec, attach_redacted_receipt=True)
    resp = client.call("book", response_model=Book)
    assert isinstance(resp, IdemcoreCallResponse)
    assert resp.parsed == Book("Dune", 412, ["scifi"])
    assert resp.content == BOOK_JSON
    assert resp.verified and resp.receipt is not None
    assert resp.receipt_sha256 and resp.raw_response["id"] == "chatcmpl-1"
    assert resp.verification.valid
    assert str(resp) == BOOK_JSON
    assert resp.redacted_receipt is not None
    path = next(iter(resp.redacted_receipt))
    assert path == f"receipts/{resp.receipt_sha256}.json"
    assert client.last_response is resp


def test_client_call_invalid_output_raises() -> None:
    client = make_client(Recorder(reply="oops"))
    with pytest.raises(IdemcoreStructuredOutputError) as info:
        client.call("book", response_model=Book)
    assert isinstance(info.value.response, IdemcoreCallResponse)  # type: ignore[attr-defined]


# -------------------------------------------------------------- receipts
def test_missing_receipt_non_strict() -> None:
    resp = make_client(Recorder(receipt=None)).call("hi")
    assert not resp.verified
    assert resp.metadata["idemcore.receipt.present"] is False


def test_missing_receipt_strict_fail_closed() -> None:
    with pytest.raises(IdemcoreReceiptError) as info:
        make_client(Recorder(receipt=None), strict_receipts=True).call("hi")
    assert info.value.verification is not None
    assert info.value.verification.reason == "missing_receipt"


def test_tampered_receipt_strict() -> None:
    receipt = make_receipt()
    receipt["seq"] = 99
    with pytest.raises(IdemcoreReceiptError):
        make_client(Recorder(receipt=receipt), strict_receipts=True).chat("hi")


def test_verify_receipt_reasons() -> None:
    receipt = make_receipt()
    assert verify_receipt(receipt).valid
    assert verify_receipt(None).reason == "missing_receipt"
    assert verify_receipt({k: v for k, v in receipt.items() if k != "signature"}).reason == (
        "missing_signature"
    )


# -------------------------------------------------------------- decorators
def test_decorator_prompt_and_docstring_system() -> None:
    rec = Recorder()
    client = make_client(rec)

    @idemcore_call(model="qwen3-vl-30b-a3b-fp8", client=client)
    def recommend(genre: str) -> str:
        """You are a librarian."""
        return f"Recommend a {genre} book"

    resp = recommend("fantasy")
    body = rec.requests[0]["body"]
    assert body["model"] == "qwen3-vl-30b-a3b-fp8"
    assert body["temperature"] == 0.0
    assert body["messages"] == [
        {"role": "system", "content": "You are a librarian."},
        {"role": "user", "content": "Recommend a fantasy book"},
    ]
    assert resp.content == "answer: Recommend a fantasy book"
    assert resp.verified
    assert recommend.__name__ == "recommend"
    assert recommend.prompt("history") == "Recommend a history book"


def test_decorator_system_param_overrides_docstring() -> None:
    rec = Recorder()

    @idemcore_call(client=make_client(rec), system="Explicit system")
    def ask() -> str:
        """Doc system."""
        return "hello"

    ask()
    assert rec.requests[0]["body"]["messages"][0]["content"] == "Explicit system"


def test_decorator_response_model_adds_schema_instruction() -> None:
    rec = Recorder(reply=BOOK_JSON)

    @idemcore_call(client=make_client(rec), response_model=Book)
    def book(title: str) -> str:
        return f"Describe {title}"

    resp = book("Dune")
    system = rec.requests[0]["body"]["messages"][0]
    assert system["role"] == "system" and "JSON schema" in system["content"]
    assert resp.parsed == Book("Dune", 412, ["scifi"])

    rec2 = Recorder(reply=BOOK_JSON)

    @idemcore_call(client=make_client(rec2), response_model=Book, json_schema_prompt=False)
    def book2() -> str:
        return "Describe"

    book2()
    assert rec2.requests[0]["body"]["messages"] == [{"role": "user", "content": "Describe"}]


def test_decorator_message_list_and_call_time_client() -> None:
    rec = Recorder()

    @idemcore_call()
    def convo(q: str) -> list[dict[str, str]]:
        return [{"role": "user", "content": q}, {"role": "assistant", "content": "?"}]

    resp = convo("hi", client=make_client(rec))
    assert len(rec.requests[0]["body"]["messages"]) == 2
    assert resp.verified
    with pytest.raises(IdemcoreConfigError):
        convo("hi", client=make_async_client(rec))


def test_decorator_rejects_async_function() -> None:
    with pytest.raises(IdemcoreConfigError):

        @idemcore_call(client=make_client(Recorder()))
        async def bad() -> str:
            return "x"


def test_decorator_strict_receipts_kwarg() -> None:
    @idemcore_call(transport=Recorder(receipt=None), api_key=DUMMY_KEY, strict_receipts=True)
    def ask() -> str:
        return "hi"

    with pytest.raises(IdemcoreReceiptError):
        ask()


def test_decorator_temperature_override_rejected() -> None:
    @idemcore_call(client=make_client(Recorder()))
    def ask() -> str:
        return "hi"

    with pytest.raises(IdemcoreConfigError):
        ask(temperature=0.5)


# ------------------------------------------------------------------ async
async def test_async_chat_and_call() -> None:
    rec = Recorder(reply=BOOK_JSON)
    client = make_async_client(rec)
    result = await client.achat("hi")
    assert result.verified
    resp = await client.call("book", response_model=Book)
    assert resp.parsed == Book("Dune", 412, ["scifi"])
    assert (await client.chat("again")).verified


async def test_async_transport_injected() -> None:
    rec = Recorder()

    async def atransport(method: str, url: str, headers: Any, body: bytes, timeout: float) -> Any:
        return rec(method, url, headers, body, timeout)

    client = AsyncIdemcoreMirascopeClient(api_key=DUMMY_KEY, async_transport=atransport)
    assert (await client.achat("hi")).verified


async def test_async_decorator() -> None:
    rec = Recorder(reply='{"title": "x", "year": 2001}')
    client = make_async_client(rec)

    @async_idemcore_call(client=client, response_model=MovieTD, model="qwen3-coder-30b-a3b-fp8")
    async def movie(name: str) -> str:
        """Movie expert."""
        return f"Movie {name}"

    resp = await movie("x")
    assert resp.parsed == {"title": "x", "year": 2001}
    body = rec.requests[0]["body"]
    assert body["model"] == "qwen3-coder-30b-a3b-fp8"
    assert body["messages"][0]["content"].startswith("Movie expert.")

    @async_idemcore_call(client=client)
    def sync_prompt() -> str:
        return "sync body"

    assert (await sync_prompt()).verified


async def test_async_strict_missing_receipt() -> None:
    client = make_async_client(Recorder(receipt=None), strict_receipts=True)
    with pytest.raises(IdemcoreReceiptError):
        await client.call("hi")


# ---------------------------------------------------------------- leakage
def _forbidden(receipt: dict[str, Any]) -> list[str]:
    return [DUMMY_KEY, "Bearer", "compute_units", "internal_node", "node-x"]


def _response_public_blob(resp: IdemcoreCallResponse[Any]) -> str:
    return _dump([resp.metadata, resp.redacted_receipt, repr(resp), str(resp)])


def test_no_api_key_or_secret_leakage(tmp_path: Any) -> None:
    receipt = make_receipt(
        compute_units=5, internal_node="node-x", authorization=f"Bearer {DUMMY_KEY}", note=DUMMY_KEY
    )
    log = tmp_path / "receipts.jsonl"
    rec = Recorder(receipt=receipt, reply=BOOK_JSON)
    client = make_client(
        rec,
        attach_redacted_receipt=True,
        strict_receipts=True,
        receipt_log_path=log,
        metadata={"note": f"key {DUMMY_KEY}", "api_key": "zzz"},
    )

    @idemcore_call(client=client, response_model=Book)
    def book() -> str:
        return "book"

    resp = book()
    blob = _response_public_blob(resp)
    for secret in [*_forbidden(receipt), receipt["signature"], receipt["public_key"], "zzz"]:
        assert secret not in blob, secret
    assert resp.redacted_receipt is not None
    payload = next(iter(resp.redacted_receipt.values()))
    assert "signature" not in payload and "public_key" not in payload
    ledger_blob = _dump([client.ledger.receipts, log.read_text()])
    for secret in [DUMMY_KEY, "Bearer", "zzz"]:
        assert secret not in ledger_blob, secret
    assert rec.requests[0]["headers"]["authorization"] == f"Bearer {DUMMY_KEY}"
    assert DUMMY_KEY not in repr(client)


def test_no_leakage_on_strict_failure() -> None:
    receipt = make_receipt(compute_units=5, internal_node="node-x")
    receipt["seq"] = 42
    client = make_client(Recorder(receipt=receipt), strict_receipts=True)
    with pytest.raises(IdemcoreReceiptError) as info:
        client.call("hi")
    result = info.value.chat_result  # type: ignore[attr-defined]
    blob = _dump([result.metadata, str(info.value)])
    for secret in _forbidden(receipt):
        assert secret not in blob


async def test_async_no_leakage() -> None:
    receipt = make_receipt(compute_units=5, internal_node="node-x")
    client = make_async_client(
        Recorder(receipt=receipt, reply=BOOK_JSON), attach_redacted_receipt=True
    )
    resp = await client.call("book", response_model=Book)
    blob = _response_public_blob(resp)
    for secret in [*_forbidden(receipt), receipt["signature"], receipt["public_key"]]:
        assert secret not in blob


def test_redacted_receipt_helper() -> None:
    red = im.redacted_receipt(make_receipt())
    assert "signature" not in red and "public_key" not in red


# -------------------------------------------------------------- stdlib
def test_pure_stdlib_import_in_subprocess() -> None:
    lines = [
        "import sys, json",
        "class Block:",
        "    def find_spec(self, name, path=None, target=None):",
        "        blocked = ('cryptography', 'httpx', 'requests', 'pydantic', 'mirascope')",
        "        if name.split('.')[0] in blocked:",
        "            raise ImportError(name)",
        "        return None",
        "sys.meta_path.insert(0, Block())",
        "import dataclasses",
        "import idemcore_mirascope as m",
        "r = {'a': 1, 'signature': 'A' * 86}",
        "d = m.compute_receipt_sha256(r)",
        "res = m.verify_receipt(r, expected_sha256=d)",
        "assert res.hash_verified and res.reason == 'signature_verification_unavailable', res",
        "assert not m.cryptography_available()",
        "def tr(method, url, headers, body, timeout):",
        "    p = json.loads(body)",
        "    assert p['temperature'] == 0.0",
        "    text = json.dumps({'n': 3})",
        "    out = {'id': 'x', 'model': p['model'], 'choices': [{'message': {'content': text}}]}",
        "    return (200, {}, json.dumps(out).encode())",
        "@dataclasses.dataclass",
        "class N:",
        "    n: int",
        "c = m.IdemcoreMirascopeClient(api_key='k', transport=tr)",
        "@m.idemcore_call(client=c, response_model=N)",
        "def ask():",
        "    return 'n?'",
        "resp = ask()",
        "assert resp.parsed == N(3) and not resp.verified",
        "m.AsyncIdemcoreMirascopeClient(api_key='k')",
        "print('stdlib-ok')",
    ]
    proc = subprocess.run(
        [sys.executable, "-c", chr(10).join(lines)], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, proc.stderr
    assert "stdlib-ok" in proc.stdout
