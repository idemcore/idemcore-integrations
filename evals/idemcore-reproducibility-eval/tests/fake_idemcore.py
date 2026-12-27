# SPDX-License-Identifier: Apache-2.0
"""A local fake of the public Idemcore API used by the unit tests (no network, no real key).

It implements what the public docs describe: `POST /v1/chat/completions` (OpenAI-shaped
response plus an `idemcore` object with a signed receipt and disclosure, and the
`Idemcore-Receipt-Id` header) and `GET /v1/receipts/{id}/log`. Receipts are signed with an
ephemeral Ed25519 key generated per test session; tests pass that public key to the verifier.
"""
from __future__ import annotations

import hashlib
import json
import threading
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

# Vendored from the public inspect-idemcore test suite (Apache-2.0), with hooks for missing/invalid receipts.
from idemcore import verify as V

PRIVATE_KEY = Ed25519PrivateKey.generate()
RAW_PUB = PRIVATE_KEY.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
KEY_ID = "ed25519:" + hashlib.sha256(RAW_PUB).hexdigest()[:16]
PUBLIC_JWK = {"kty": "OKP", "crv": "Ed25519", "x": V.b64u(RAW_PUB), "kid": KEY_ID}


def default_answer(messages: list[dict[str, Any]]) -> str:
    """Deterministic stand-in 'model': the answer depends on the last user message."""
    last = [m for m in messages if m["role"] == "user"][-1]["content"]
    return "ANSWER:" + hashlib.sha256(last.encode()).hexdigest()[:8]


class FakeIdemcore:
    def __init__(self, answer: Callable[[list[dict[str, Any]]], str] = default_answer):
        self.answer = answer
        self.drop_receipt = False
        self.tamper_receipt = False
        self.diverge_every = None  # change one byte of every Nth answer per prompt
        self.seen_by_prompt = {}
        self.requests: list[dict[str, Any]] = []   # {"path","headers","body"}
        self.errors: list[tuple] = []              # queue of (status, error_type, headers) to serve before succeeding
        self.counter = 0
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a: Any) -> None:  # silence
                pass

            def _send(self, status: int, body: Any, headers: dict[str, str] | None = None) -> None:
                data = body if isinstance(body, bytes) else json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                for k, v in (headers or {}).items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(data)

            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(n) or b"{}")
                outer.requests.append({"path": self.path, "headers": dict(self.headers), "body": body})
                if self.path != "/v1/chat/completions":
                    return self._send(404, {"error": {"type": "not_found_error", "message": "no such endpoint"}})
                if self.headers.get("Authorization") != "Bearer ick_test_key":
                    return self._send(401, {"error": {"type": "authentication_error", "message": "invalid or missing API key"}})
                if outer.errors:
                    status, etype, hdrs = outer.errors.pop(0)
                    return self._send(status, {"error": {"type": etype, "message": etype}}, hdrs)
                if body.get("temperature") not in (None, 0):
                    return self._send(400, {"error": {"type": "invalid_request_error", "message": "temperature must be 0"}})
                resp, rid = outer.make_response(body)
                if outer.drop_receipt:
                    resp.pop('idemcore', None)
                elif outer.tamper_receipt:
                    r = resp['idemcore']['receipt']
                    r['output_text_hash'] = ('0' if r['output_text_hash'][0] != '0' else '1') + r['output_text_hash'][1:]
                self._send(200, resp, {"Idemcore-Receipt-Id": rid})

            def do_GET(self) -> None:
                outer.requests.append({"path": self.path, "headers": dict(self.headers), "body": None})
                if self.path.startswith("/v1/receipts/") and self.path.endswith("/log"):
                    return self._send(200, {"receipt_id": self.path.split("/")[3], "log_format": "idemcore-log/v2",
                                            "log_text": "not a valid log\n"})
                self._send(404, {"error": {"type": "not_found_error", "message": "no such endpoint"}})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    # -- lifecycle
    def __enter__(self) -> FakeIdemcore:
        self.thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.server.shutdown()
        self.server.server_close()

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.server.server_address[1]}"

    # -- response construction
    def make_response(self, body: dict[str, Any]):
        self.counter += 1
        messages = body["messages"]
        text = self.answer(messages)
        if self.diverge_every:
            key = json.dumps(messages, sort_keys=True)
            n = self.seen_by_prompt.get(key, 0) + 1
            self.seen_by_prompt[key] = n
            if n % self.diverge_every == 0:
                text = text + '!'
        salt = hashlib.sha256(f"salt-{self.counter}".encode()).digest()[:16]
        ids = [(b % 1000) + 1 for b in hashlib.sha256(text.encode()).digest()[:4]]
        rid = "rcpt_" + hashlib.sha256(f"rid-{self.counter}-{text}".encode()).hexdigest()[:24]
        receipt: dict[str, Any] = {
            "receipt_version": "r2", "receipt_id": rid, "issued_at": "2026-12-01T00:00:00Z", "tenant_id": "t_test",
            "model_id": body.get("model", "test-model"), "weights_hash": "a" * 64, "engine_version": "test",
            "engine_build": "test", "privacy": (body.get("idemcore") or {}).get("privacy", "hash_only"),
            "prompt_hash": V.prompt_hash(messages, salt), "params_hash": "c" * 64, "variant": 0, "decoding": "greedy",
            "prompt_tokens": 8, "output_tokens": len(ids), "output_token_hash": V.token_hash(ids, salt),
            "output_text_hash": V.text_hash(text, salt), "chain_digest": "e" * 64, "chain_check": "0123456789abcdef",
            "log_ref": "log_test", "key_id": KEY_ID, "finish_reason": "stop",
        }
        sig = PRIVATE_KEY.sign(V.signing_payload(receipt))
        receipt["signature"] = V.b64u(sig)
        resp = {
            "id": "chatcmpl-" + rid[5:], "object": "chat.completion", "model": body.get("model", "test-model"),
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 8, "completion_tokens": len(ids), "total_tokens": 8 + len(ids)},
            "idemcore": {"receipt": receipt, "disclosure": {"salt": V.b64u(salt), "output_token_ids": ids}},
        }
        return resp, rid
