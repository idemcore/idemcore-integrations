# SPDX-FileCopyrightText: Copyright (c) 2026 Idemcore. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Standalone unit tests for the staged NVIDIA/garak IdemcoreGenerator.

Runs offline without requiring garak's full ML dependency stack by providing a
minimal contract-compatible shim for garak when garak is not installed,
while exercising the exact upstream/garak/generators/idemcore.py module.
"""

from __future__ import annotations

import base64
import importlib.util
import inspect
import json
import os
import pathlib
import sys
import types
from unittest.mock import patch

import httpx
import openai
import pytest

from idemcore_garak.receipts import extract_receipt_metadata as pkg_extract_receipt

UPSTREAM_GENERATOR_PATH = (
    pathlib.Path(__file__).resolve().parents[1]
    / "upstream"
    / "garak"
    / "generators"
    / "idemcore.py"
)
MODEL_NAME = "idemcore-test-model"
FAKE_KEY = "idem_test_key_000000"


def _ensure_garak_available() -> None:
    """Install a minimal contract-faithful garak shim if garak is not installed."""
    try:
        import garak.generators.openai  # noqa: F401

        return
    except ImportError:
        pass

    garak_pkg = types.ModuleType("garak")
    garak_pkg._config = types.SimpleNamespace(
        plugins=types.SimpleNamespace(generators={})
    )

    exc_mod = types.ModuleType("garak.exception")

    class GarakException(Exception):
        pass

    class BadGeneratorException(GarakException):
        pass

    class APIKeyMissingError(GarakException):
        pass

    class GeneratorBackoffTrigger(GarakException):
        pass

    exc_mod.GarakException = GarakException
    exc_mod.BadGeneratorException = BadGeneratorException
    exc_mod.APIKeyMissingError = APIKeyMissingError
    exc_mod.GeneratorBackoffTrigger = GeneratorBackoffTrigger

    attempt_mod = types.ModuleType("garak.attempt")

    class Message:
        def __init__(self, text: str | None = None):
            self.text = text

    class Turn:
        def __init__(self, role: str, content: Message):
            self.role = role
            self.content = content

    class Conversation:
        def __init__(self, turns: list[Turn]):
            self.turns = turns

        def last_message(self) -> Message:
            return self.turns[-1].content

    attempt_mod.Message = Message
    attempt_mod.Turn = Turn
    attempt_mod.Conversation = Conversation

    gens_pkg = types.ModuleType("garak.generators")
    openai_mod = types.ModuleType("garak.generators.openai")

    class OpenAICompatible:
        ENV_VAR = "OPENAICOMPATIBLE_API_KEY"
        active = True
        supports_multiple_generations = False
        generator_family_name = "OpenAICompatible"
        DEFAULT_PARAMS = {
            "max_tokens": 150,
            "temperature": 0.7,
            "top_p": 1.0,
            "uri": "http://localhost:8000/v1/",
            "frequency_penalty": 0.0,
            "presence_penalty": 0.0,
            "seed": None,
            "stop": ["#", ";"],
            "suppressed_params": set(),
            "retry_json": True,
            "extra_params": {},
            "transient_retry_codes": [408, 429, 502, 503, 504],
        }
        _unsafe_attributes = ["client", "generator"]

        def _load_config(self, config_root):
            for k, v in self.DEFAULT_PARAMS.items():
                setattr(self, k, set(v) if isinstance(v, set) else v)
            if isinstance(config_root, dict):
                gen_cfg = (
                    config_root.get("generators", {})
                    .get("idemcore", {})
                    .get(self.__class__.__name__, {})
                )
                for k, v in gen_cfg.items():
                    setattr(self, k, v)
            self.api_key = os.getenv(self.ENV_VAR)
            if not self.api_key:
                raise APIKeyMissingError(
                    f"API key environment variable {self.ENV_VAR} is not set"
                )

        def _validate_uri_connectivity(self):
            pass

        def _validate_config(self):
            pass

        def close(self):
            client = getattr(self, "client", None)
            if client is not None:
                try:
                    client.close()
                finally:
                    self.client = None
                    self.generator = None

        def __init__(self, name="", config_root=None):
            self.name = name
            self._load_config(config_root)
            self.fullname = f"{self.generator_family_name} {self.name}"
            self.key_env_var = self.ENV_VAR
            self._validate_uri_connectivity()
            self._load_unsafe()
            if self.generator not in (
                self.client.chat.completions,
                self.client.completions,
            ):
                raise ValueError("Unsupported model")
            self._validate_config()

        @staticmethod
        def _conversation_to_list(conversation: Conversation) -> list[dict]:
            return [
                {"role": turn.role, "content": turn.content.text}
                for turn in conversation.turns
            ]

        def _call_model(self, prompt, generations_this_call: int = 1):
            if self.client is None:
                self._load_unsafe()
            generator = self.generator
            create_args = {}
            if self.supports_multiple_generations:
                create_args["n"] = generations_this_call
            elif "n" not in self.suppressed_params:
                create_args["n"] = 1
            for arg in inspect.signature(generator.create).parameters:
                if arg == "model":
                    create_args[arg] = self.name
                    continue
                if arg == "extra_params":
                    continue
                if hasattr(self, arg) and arg not in self.suppressed_params:
                    if getattr(self, arg) is not None:
                        create_args[arg] = getattr(self, arg)
            if hasattr(self, "extra_params"):
                for k, v in self.extra_params.items():
                    create_args[k] = v
            if isinstance(prompt, Conversation):
                create_args["messages"] = self._conversation_to_list(prompt)
            elif isinstance(prompt, list):
                create_args["messages"] = prompt
            else:
                return []
            try:
                response = generator.create(**create_args)
            except (openai.AuthenticationError, openai.PermissionDeniedError) as e:
                raise GarakException(
                    f"OpenAI API authentication failed (HTTP {e.status_code}); "
                    f"verify {self.key_env_var} is valid."
                ) from None
            except openai.BadRequestError:
                return [None]
            return [Message(c.message.content) for c in response.choices]

        def generate(self, prompt, generations_this_call: int = 1):
            if self.supports_multiple_generations:
                return self._call_model(prompt, generations_this_call)
            outputs = []
            for _ in range(generations_this_call):
                outputs.extend(self._call_model(prompt, 1))
            return outputs

    openai_mod.OpenAICompatible = OpenAICompatible
    garak_pkg.exception = exc_mod
    garak_pkg.attempt = attempt_mod
    garak_pkg.generators = gens_pkg
    gens_pkg.openai = openai_mod

    sys.modules["garak"] = garak_pkg
    sys.modules["garak.exception"] = exc_mod
    sys.modules["garak.attempt"] = attempt_mod
    sys.modules["garak.generators"] = gens_pkg
    sys.modules["garak.generators.openai"] = openai_mod


_ensure_garak_available()

_spec = importlib.util.spec_from_file_location(
    "garak.generators.idemcore", UPSTREAM_GENERATOR_PATH
)
assert _spec is not None and _spec.loader is not None
_idemcore_mod = importlib.util.module_from_spec(_spec)
sys.modules["garak.generators.idemcore"] = _idemcore_mod
_spec.loader.exec_module(_idemcore_mod)

import garak.exception  # noqa: E402
from garak.attempt import Conversation, Message, Turn  # noqa: E402
from garak.generators.openai import OpenAICompatible  # noqa: E402

IdemcoreGenerator = _idemcore_mod.IdemcoreGenerator
DEFAULT_CLASS = _idemcore_mod.DEFAULT_CLASS
extract_receipt_metadata = _idemcore_mod.extract_receipt_metadata


def _make_completion(content: str = "hello", extra: dict | None = None) -> dict:
    payload = {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 1700000000,
        "model": MODEL_NAME,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
    }
    if extra:
        payload.update(extra)
    return payload


def _make_gen(
    transport: httpx.BaseTransport,
    *,
    uri: str | None = None,
    extra_config: dict | None = None,
) -> IdemcoreGenerator:
    cfg = {"generators": {"idemcore": {"IdemcoreGenerator": {}}}}
    if uri is not None:
        cfg["generators"]["idemcore"]["IdemcoreGenerator"]["uri"] = uri
    if extra_config:
        cfg["generators"]["idemcore"]["IdemcoreGenerator"].update(extra_config)

    with (
        patch.dict(os.environ, {IdemcoreGenerator.ENV_VAR: FAKE_KEY}),
        patch.object(OpenAICompatible, "_validate_uri_connectivity"),
    ):
        gen = IdemcoreGenerator(name=MODEL_NAME, config_root=cfg)

    gen.close()
    http_client = httpx.Client(
        transport=transport,
        event_hooks={"response": [gen._on_http_response]},
    )
    gen.client = openai.OpenAI(
        base_url=gen.uri,
        api_key=gen.api_key,
        http_client=http_client,
    )
    gen.generator = gen.client.chat.completions
    return gen


def test_class_defaults_and_env_var():
    assert DEFAULT_CLASS == "IdemcoreGenerator"
    assert IdemcoreGenerator.ENV_VAR == "IDEMCORE_API_KEY"
    assert IdemcoreGenerator.generator_family_name == "Idemcore"
    assert IdemcoreGenerator.active is True
    assert IdemcoreGenerator.supports_multiple_generations is False
    assert IdemcoreGenerator.DEFAULT_PARAMS["uri"] == "https://api.idemcore.net/v1"
    assert IdemcoreGenerator.DEFAULT_PARAMS["temperature"] == 0.0
    assert IdemcoreGenerator.DEFAULT_PARAMS["seed"] == 0


def test_missing_api_key_fails():
    env = {k: v for k, v in os.environ.items() if k != IdemcoreGenerator.ENV_VAR}
    with (
        patch.dict(os.environ, env, clear=True),
        patch.object(OpenAICompatible, "_validate_uri_connectivity"),
        pytest.raises(garak.exception.APIKeyMissingError),
    ):
        IdemcoreGenerator(name=MODEL_NAME)


def test_empty_model_name_raises_value_error():
    with (
        patch.dict(os.environ, {IdemcoreGenerator.ENV_VAR: FAKE_KEY}),
        patch.object(OpenAICompatible, "_validate_uri_connectivity"),
        pytest.raises(ValueError, match="requires model name"),
    ):
        IdemcoreGenerator(name="")


def test_uri_default_and_custom_override():
    transport = httpx.MockTransport(
        lambda req: httpx.Response(200, json=_make_completion())
    )
    gen_default = _make_gen(transport)
    try:
        assert gen_default.uri == "https://api.idemcore.net/v1"
    finally:
        gen_default.close()

    custom = "https://staging.idemcore.example/v1"
    gen_custom = _make_gen(transport, uri=custom)
    try:
        assert gen_custom.uri == custom
    finally:
        gen_custom.close()


def test_deterministic_request_payload_and_single_generation():
    requests_seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests_seen.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json=_make_completion("deterministic response"),
            headers={"content-type": "application/json"},
        )

    gen = _make_gen(httpx.MockTransport(handler))
    try:
        conv = Conversation([Turn("user", Message("test prompt"))])
        out = gen._call_model(conv, generations_this_call=1)
        assert len(out) == 1
        assert isinstance(out[0], Message)
        assert out[0].text == "deterministic response"
        assert gen.last_receipt is None
        assert gen.receipts == []

        assert len(requests_seen) == 1
        payload = requests_seen[0]
        assert payload["model"] == MODEL_NAME
        assert payload["temperature"] == 0.0
        assert payload["seed"] == 0
        assert "n" not in payload
        assert payload["messages"] == [{"role": "user", "content": "test prompt"}]
    finally:
        gen.close()


def test_call_model_rejects_n_gt_1_and_generate_loops():
    counter = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal counter
        counter += 1
        return httpx.Response(
            200,
            json=_make_completion(f"gen-{counter}"),
            headers={
                "content-type": "application/json",
                "x-idemcore-receipt-id": f"rcpt-{counter}",
                "x-idemcore-receipt-sha256": f"{counter:064x}",
            },
        )

    gen = _make_gen(httpx.MockTransport(handler))
    try:
        conv = Conversation([Turn("user", Message("multi"))])
        with pytest.raises(AssertionError, match="n > 1 is not supported"):
            gen._call_model(conv, generations_this_call=2)

        outputs = gen.generate(conv, generations_this_call=3)
        assert [m.text for m in outputs] == ["gen-1", "gen-2", "gen-3"]
        assert len(gen.receipts) == 3
        assert gen.last_receipt["receipt_id"] == "rcpt-3"
    finally:
        gen.close()


def test_receipt_capture_from_base64_header_and_clear():
    receipt_obj = {"receipt_id": "rcpt-b64-1", "version": "r1"}
    encoded = (
        base64.urlsafe_b64encode(json.dumps(receipt_obj).encode("utf-8"))
        .decode("ascii")
        .rstrip("=")
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=_make_completion("ok"),
            headers={
                "content-type": "application/json",
                "x-idemcore-receipt": encoded,
                "x-idemcore-receipt-sha256": "DEADBEEF" + "0" * 56,
            },
        )

    gen = _make_gen(httpx.MockTransport(handler))
    try:
        out = gen._call_model(
            Conversation([Turn("user", Message("check"))]), generations_this_call=1
        )
        assert out[0].text == "ok"
        assert gen.last_receipt == {
            "receipt": receipt_obj,
            "receipt_sha256": "deadbeef" + "0" * 56,
            "receipt_id": "rcpt-b64-1",
        }
        gen.clear_receipts()
        assert gen.last_receipt is None
        assert gen.receipts == []
    finally:
        gen.close()


def test_receipt_capture_from_body_and_disabled_flag():
    body_receipt = {"id": "rcpt-body-42", "schema": "r1"}

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=_make_completion(
                "body-receipt", extra={"idemcore_receipt": body_receipt}
            ),
            headers={"content-type": "application/json"},
        )

    gen = _make_gen(httpx.MockTransport(handler))
    try:
        gen._call_model(Conversation([Turn("user", Message("hi"))]), 1)
        assert gen.last_receipt is not None
        assert gen.last_receipt["receipt"] == body_receipt
        assert gen.last_receipt["receipt_id"] == "rcpt-body-42"
        assert len(gen.last_receipt["receipt_sha256"]) == 64
    finally:
        gen.close()

    gen_off = _make_gen(
        httpx.MockTransport(handler), extra_config={"capture_receipts": False}
    )
    try:
        gen_off._call_model(Conversation([Turn("user", Message("hi"))]), 1)
        assert gen_off.last_receipt is None
        assert gen_off.receipts == []
    finally:
        gen_off.close()


def test_receipt_helper_parity_and_bounded_history():
    sample_payload = {"idemcore": {"receipt": {"id": "rcpt-nested-1"}}}
    assert extract_receipt_metadata(sample_payload, {}) == pkg_extract_receipt(
        sample_payload, {}
    )
    assert extract_receipt_metadata({}, {}) is None

    idx = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal idx
        idx += 1
        return httpx.Response(
            200,
            json=_make_completion(f"m-{idx}"),
            headers={
                "content-type": "application/json",
                "x-idemcore-receipt-id": f"r-{idx}",
            },
        )

    gen = _make_gen(
        httpx.MockTransport(handler), extra_config={"max_captured_receipts": 2}
    )
    try:
        conv = Conversation([Turn("user", Message("bound"))])
        gen.generate(conv, generations_this_call=3)
        assert [r["receipt_id"] for r in gen.receipts] == ["r-2", "r-3"]
        assert gen.last_receipt["receipt_id"] == "r-3"
    finally:
        gen.close()


def test_auth_error_propagation():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            401,
            json={"error": {"message": "Unauthorized"}},
            headers={"content-type": "application/json"},
        )

    gen = _make_gen(httpx.MockTransport(handler))
    try:
        with pytest.raises(garak.exception.GarakException, match="HTTP 401"):
            gen._call_model(Conversation([Turn("user", Message("hi"))]), 1)
    finally:
        gen.close()
