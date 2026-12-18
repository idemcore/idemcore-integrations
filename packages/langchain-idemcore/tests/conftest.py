from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pytest
from idemcore import ChatResult, StreamChunk, Usage

RECEIPT = {
    "receipt_version": "r2",
    "receipt_id": "rcpt_0123456789abcdef01234567",
    "issued_at": "2026-11-13T00:00:00Z",
    "tenant_id": "t_test",
    "model_id": "demo-model",
    "weights_hash": "a" * 64,
    "engine_version": "demo",
    "engine_build": "demo",
    "privacy": "hash_only",
    "prompt_hash": "b" * 64,
    "params_hash": "c" * 64,
    "variant": 0,
    "decoding": "greedy",
    "prompt_tokens": 8,
    "output_tokens": 3,
    "output_token_hash": "d" * 64,
    "chain_digest": "e" * 64,
    "chain_check": "0123456789abcdef",
    "log_ref": "log_demo",
    "key_id": "ed25519:2fab59995ac55e4f",
    "signature": "sig",
}


def make_result(text: str = "red green blue", **overrides: Any) -> ChatResult:
    data = {
        "text": text,
        "receipt_id": RECEIPT["receipt_id"],
        "receipt": dict(RECEIPT),
        "id": "chatcmpl_test",
        "model": "demo-model",
        "finish_reason": "stop",
        "usage": Usage(prompt_tokens=8, completion_tokens=3, total_tokens=11),
        "privacy": "hash_only",
        "salt": "c2FsdA",
        "output_token_ids": None,
        "messages": [{"role": "user", "content": "Name the three primary colours."}],
        "rate_limit": {},
        "raw": {},
    }
    data.update(overrides)
    return ChatResult(**data)


class FakeStream:
    def __init__(self, text: str, result: ChatResult):
        self._parts = list(text)
        self.result = result

    def __iter__(self):
        for i, ch in enumerate(self._parts):
            yield StreamChunk(delta=ch, finish_reason="stop" if i == len(self._parts) - 1 else None, raw={})

    def until_done(self) -> ChatResult:
        for _ in self:
            pass
        return self.result


class FakeAsyncStream:
    def __init__(self, text: str, result: ChatResult):
        self._parts = list(text)
        self.result = result

    def __aiter__(self):
        return self._gen()

    async def _gen(self):
        for i, ch in enumerate(self._parts):
            yield StreamChunk(delta=ch, finish_reason="stop" if i == len(self._parts) - 1 else None, raw={})

    async def until_done(self) -> ChatResult:
        async for _ in self:
            pass
        return self.result


@dataclass
class FakeClient:
    result: ChatResult
    last_messages: Any = None
    last_kwargs: dict[str, Any] = field(default_factory=dict)
    stream_text: str | None = None

    def chat(self, messages, **kwargs):
        self.last_messages = messages
        self.last_kwargs = kwargs
        return self.result

    def chat_stream(self, messages, **kwargs):
        self.last_messages = messages
        self.last_kwargs = kwargs
        return FakeStream(self.stream_text or self.result.text, self.result)


@dataclass
class FakeAsyncClient:
    result: ChatResult
    last_messages: Any = None
    last_kwargs: dict[str, Any] = field(default_factory=dict)
    stream_text: str | None = None

    async def chat(self, messages, **kwargs):
        self.last_messages = messages
        self.last_kwargs = kwargs
        return self.result

    async def chat_stream(self, messages, **kwargs):
        self.last_messages = messages
        self.last_kwargs = kwargs
        return FakeAsyncStream(self.stream_text or self.result.text, self.result)


@pytest.fixture
def result() -> ChatResult:
    return make_result()


# ---------------------------------------------------------------- tool calling
import json as _json
from pathlib import Path as _Path

FIXTURES = _Path(__file__).parent / "fixtures"


def load_fixture(name: str) -> dict[str, Any]:
    return _json.loads((FIXTURES / name).read_text())


class FakeTransport:
    """Stands in for ``idemcore.Idemcore._request`` with recorded API responses."""

    def __init__(self, responses: list[Any] | None = None, sse: str | None = None):
        self.responses = list(responses or [])
        self.sse = sse
        self.bodies: list[dict[str, Any]] = []

    def _request(self, method, path, *, body=None, stream=False, **_):
        assert method == "POST" and path == "/v1/chat/completions"
        self.bodies.append(body)
        headers = {"idemcore-receipt-id": "rcpt_test"}
        if stream:
            assert self.sse is not None
            return [line.encode() + b"\n" for line in self.sse.splitlines()], headers
        return self.responses.pop(0), headers
