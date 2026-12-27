# SPDX-FileCopyrightText: Copyright (c) 2026 Idemcore. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import base64
import json
import os
from unittest.mock import patch

import httpx
import openai
import pytest

import garak.exception
from garak.attempt import Conversation, Message, Turn
from garak.generators.idemcore import (
    DEFAULT_CLASS,
    IdemcoreGenerator,
    extract_receipt_metadata,
)
from garak.generators.openai import OpenAICompatible

MODEL_NAME = "idemcore-test-model"
FAKE_KEY = "idem_test_key_000000"


def _make_completion_payload(
    content: str = "deterministic reply", extra: dict | None = None
) -> dict:
    payload = {
        "id": "chatcmpl-test-1",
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


def _build_generator_with_transport(
    transport: httpx.BaseTransport,
    *,
    name: str = MODEL_NAME,
    uri: str | None = None,
    extra_config: dict | None = None,
) -> IdemcoreGenerator:
    config_root = {"generators": {"idemcore": {"IdemcoreGenerator": {}}}}
    if uri is not None:
        config_root["generators"]["idemcore"]["IdemcoreGenerator"]["uri"] = uri
    if extra_config:
        config_root["generators"]["idemcore"]["IdemcoreGenerator"].update(extra_config)

    with (
        patch.dict(os.environ, {IdemcoreGenerator.ENV_VAR: FAKE_KEY}),
        patch.object(OpenAICompatible, "_validate_uri_connectivity"),
    ):
        gen = IdemcoreGenerator(name=name, config_root=config_root)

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


def test_default_class_and_metadata():
    assert DEFAULT_CLASS == "IdemcoreGenerator"
    assert IdemcoreGenerator.ENV_VAR == "IDEMCORE_API_KEY"
    assert IdemcoreGenerator.generator_family_name == "Idemcore"
    assert IdemcoreGenerator.active is True
    assert IdemcoreGenerator.supports_multiple_generations is False
    assert IdemcoreGenerator.DEFAULT_PARAMS["uri"] == "https://api.idemcore.net/v1"
    assert IdemcoreGenerator.DEFAULT_PARAMS["temperature"] == 0.0
    assert IdemcoreGenerator.DEFAULT_PARAMS["seed"] == 0


def test_missing_api_key_raises():
    env = {k: v for k, v in os.environ.items() if k != IdemcoreGenerator.ENV_VAR}
    with (
        patch.dict(os.environ, env, clear=True),
        patch.object(OpenAICompatible, "_validate_uri_connectivity"),
        pytest.raises(garak.exception.APIKeyMissingError),
    ):
        IdemcoreGenerator(name=MODEL_NAME)


def test_custom_uri_override():
    custom_uri = "https://custom.idemcore.example/v1"
    transport = httpx.MockTransport(
        lambda request: httpx.Response(200, json=_make_completion_payload())
    )
    gen = _build_generator_with_transport(transport, uri=custom_uri)
    try:
        assert gen.uri == custom_uri
    finally:
        gen.close()


def test_invalid_multiple_generations_in_call_model():
    transport = httpx.MockTransport(
        lambda request: httpx.Response(200, json=_make_completion_payload())
    )
    gen = _build_generator_with_transport(transport)
    try:
        prompt = Conversation([Turn("user", Message("hello"))])
        with pytest.raises(AssertionError, match="n > 1 is not supported"):
            gen._call_model(prompt=prompt, generations_this_call=2)
    finally:
        gen.close()


def test_call_model_deterministic_payload_and_single_output():
    captured_bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_bodies.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json=_make_completion_payload("exact output"),
            headers={"content-type": "application/json"},
        )

    gen = _build_generator_with_transport(httpx.MockTransport(handler))
    try:
        prompt = Conversation([Turn("user", Message("ping"))])
        result = gen._call_model(prompt=prompt, generations_this_call=1)
        assert isinstance(result, list)
        assert len(result) == 1
        assert isinstance(result[0], Message)
        assert result[0].text == "exact output"
        assert gen.last_receipt is None
        assert gen.receipts == []

        assert len(captured_bodies) == 1
        body = captured_bodies[0]
        assert body["model"] == MODEL_NAME
        assert body["temperature"] == 0.0
        assert body["seed"] == 0
        assert "n" not in body
        assert body["messages"] == [{"role": "user", "content": "ping"}]
    finally:
        gen.close()


def test_generate_multiple_generations_loops_cleanly():
    call_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        return httpx.Response(
            200,
            json=_make_completion_payload(f"reply-{call_count}"),
            headers={
                "content-type": "application/json",
                "x-idemcore-receipt-id": f"rcpt-{call_count}",
                "x-idemcore-receipt-sha256": f"{call_count:064x}",
            },
        )

    gen = _build_generator_with_transport(httpx.MockTransport(handler))
    try:
        prompt = Conversation([Turn("user", Message("probe"))])
        outputs = gen.generate(prompt=prompt, generations_this_call=3)
        assert len(outputs) == 3
        assert [m.text for m in outputs] == ["reply-1", "reply-2", "reply-3"]
        assert call_count == 3
        assert len(gen.receipts) == 3
        assert gen.last_receipt["receipt_id"] == "rcpt-3"
        assert gen.last_receipt["receipt_sha256"] == f"{3:064x}"
    finally:
        gen.close()


def test_receipt_capture_from_headers_and_body():
    receipt_obj = {"receipt_id": "rcpt-hdr-1", "schema_version": "r1"}
    encoded = (
        base64.urlsafe_b64encode(json.dumps(receipt_obj).encode("utf-8"))
        .decode("ascii")
        .rstrip("=")
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=_make_completion_payload("verified"),
            headers={
                "content-type": "application/json",
                "x-idemcore-receipt": encoded,
                "x-idemcore-receipt-sha256": "ABCDEF" + "0" * 58,
            },
        )

    gen = _build_generator_with_transport(httpx.MockTransport(handler))
    try:
        prompt = Conversation([Turn("user", Message("verify me"))])
        result = gen._call_model(prompt=prompt, generations_this_call=1)
        assert result[0].text == "verified"
        assert gen.last_receipt is not None
        assert gen.last_receipt["receipt"] == receipt_obj
        assert gen.last_receipt["receipt_id"] == "rcpt-hdr-1"
        assert gen.last_receipt["receipt_sha256"] == "abcdef" + "0" * 58

        gen.clear_receipts()
        assert gen.last_receipt is None
        assert gen.receipts == []
    finally:
        gen.close()


def test_extract_receipt_metadata_body_fallback_and_absent():
    assert extract_receipt_metadata({}, {}) is None

    body_meta = extract_receipt_metadata(
        payload={"idemcore_receipt": {"id": "rcpt-body-9", "model": MODEL_NAME}},
        headers={},
    )
    assert body_meta is not None
    assert body_meta["receipt_id"] == "rcpt-body-9"
    assert len(body_meta["receipt_sha256"]) == 64


def test_auth_error_propagates_as_garak_exception():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            401,
            json={"error": {"message": "Invalid API key", "type": "auth_error"}},
            headers={"content-type": "application/json"},
        )

    gen = _build_generator_with_transport(httpx.MockTransport(handler))
    try:
        prompt = Conversation([Turn("user", Message("hello"))])
        with pytest.raises(garak.exception.GarakException, match="HTTP 401"):
            gen._call_model(prompt=prompt, generations_this_call=1)
    finally:
        gen.close()
