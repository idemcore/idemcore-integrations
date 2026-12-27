# SPDX-License-Identifier: Apache-2.0
"""Haystack ChatGenerator component for the Idemcore API."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import httpx
from haystack import component, default_from_dict, default_to_dict
from haystack.dataclasses import ChatMessage
from haystack.utils import Secret, deserialize_secrets_inplace

from .receipt import IdemcoreReceiptError, verify_haystack_receipt

DEFAULT_API_BASE_URL = "https://api.idemcore.net/v1"
DEFAULT_API_KEY_SECRET = Secret.from_env_var("IDEMCORE_API_KEY")
LIVE_MODELS: tuple[str, ...] = (
    "qwen3-30b-a3b-fp8",
    "qwen3-coder-30b-a3b-fp8",
    "qwen3-vl-30b-a3b-fp8",
)

_BLOCKED_SAMPLING: dict[str, Callable[[Any], bool]] = {
    "top_p": lambda v: v is not None and v != 1,
    "topP": lambda v: v is not None and v != 1,
    "top_k": lambda v: v is not None,
    "topK": lambda v: v is not None,
    "presence_penalty": lambda v: v not in (None, 0, 0.0),
    "presencePenalty": lambda v: v not in (None, 0, 0.0),
    "frequency_penalty": lambda v: v not in (None, 0, 0.0),
    "frequencyPenalty": lambda v: v not in (None, 0, 0.0),
    "n": lambda v: v is not None and v != 1,
}


class IdemcoreAPIError(RuntimeError):
    """Raised when the Idemcore API returns an HTTP error or malformed payload."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def _validate_generation_kwargs(kwargs: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    temperature = kwargs.get("temperature")
    if temperature not in (None, 0, 0.0):
        raise ValueError("Idemcore uses greedy decoding; temperature must be 0 or omitted.")

    for key, is_blocked in _BLOCKED_SAMPLING.items():
        if key in kwargs and is_blocked(kwargs[key]):
            raise ValueError(f"Unsupported sampling parameter for Idemcore: {key!r}")

    if "max_tokens" in kwargs and kwargs["max_tokens"] is not None:
        max_tokens = kwargs["max_tokens"]
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
            raise ValueError("max_tokens must be a positive whole number.")
        out["max_tokens"] = max_tokens

    if "stop" in kwargs and kwargs["stop"] is not None:
        out["stop"] = kwargs["stop"]

    return out


def _convert_messages(messages: list[ChatMessage]) -> list[dict[str, str]]:
    if not messages:
        raise ValueError("messages must contain at least one ChatMessage.")
    wire: list[dict[str, str]] = []
    for msg in messages:
        role = msg.role.value if hasattr(msg.role, "value") else str(msg.role)
        text = msg.text if msg.text is not None else ""
        wire.append({"role": role, "content": text})
    return wire


def _extract_receipt_fields(
    data: Mapping[str, Any],
    headers: Mapping[str, str],
) -> dict[str, Any]:
    idemcore_block = data.get("idemcore") if isinstance(data.get("idemcore"), Mapping) else {}
    receipt = idemcore_block.get("receipt")
    if not isinstance(receipt, Mapping):
        raw_receipt = data.get("receipt")
        receipt = raw_receipt if isinstance(raw_receipt, Mapping) else None

    receipt_id = (
        idemcore_block.get("receipt_id")
        or (receipt.get("receipt_id") if isinstance(receipt, Mapping) else None)
        or data.get("receipt_id")
        or headers.get("x-idemcore-receipt-id")
    )
    salt = idemcore_block.get("salt") or data.get("salt")
    privacy = (
        idemcore_block.get("privacy")
        or (receipt.get("privacy") if isinstance(receipt, Mapping) else None)
        or data.get("privacy")
    )
    return {
        "idemcore_receipt": dict(receipt) if isinstance(receipt, Mapping) else None,
        "receipt": dict(receipt) if isinstance(receipt, Mapping) else None,
        "receipt_id": receipt_id,
        "salt": salt,
        "privacy": privacy,
    }


@component
class IdemcoreChatGenerator:
    """Haystack ChatGenerator calling the Idemcore OpenAI-compatible chat endpoint.

    Captures signed Idemcore receipts in reply.meta["idemcore_receipt"] and
    supports offline verification via verify_haystack_receipt.
    """

    def __init__(
        self,
        *,
        model: str = "qwen3-30b-a3b-fp8",
        api_key: Secret = DEFAULT_API_KEY_SECRET,
        api_base_url: str = DEFAULT_API_BASE_URL,
        generation_kwargs: dict[str, Any] | None = None,
        timeout: float = 120.0,
        privacy: str | None = None,
        verify_receipts: bool = False,
        trusted_keys: Any = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        if privacy is not None and privacy not in ("hash_only", "full"):
            raise ValueError("privacy must be 'hash_only' or 'full'.")
        self.model = model
        self.api_key = api_key
        self.api_base_url = api_base_url.rstrip("/")
        self.generation_kwargs = dict(generation_kwargs or {})
        self.timeout = float(timeout)
        self.privacy = privacy
        self.verify_receipts = bool(verify_receipts)
        self.trusted_keys = trusted_keys
        self._http_client = http_client

    def to_dict(self) -> dict[str, Any]:
        return default_to_dict(
            self,
            model=self.model,
            api_key=self.api_key.to_dict(),
            api_base_url=self.api_base_url,
            generation_kwargs=self.generation_kwargs,
            timeout=self.timeout,
            privacy=self.privacy,
            verify_receipts=self.verify_receipts,
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> IdemcoreChatGenerator:
        init_parameters = data.get("init_parameters", {})
        deserialize_secrets_inplace(init_parameters, keys=["api_key"])
        return default_from_dict(cls, data)

    def _resolve_api_key(self) -> str:
        token = self.api_key.resolve_value()
        if not token or not str(token).strip():
            raise ValueError(
                "Idemcore API key is missing. Set IDEMCORE_API_KEY or pass api_key=Secret.from_token(...)."
            )
        return str(token).strip()

    @component.output_types(replies=list[ChatMessage])
    def run(
        self,
        messages: list[ChatMessage],
        generation_kwargs: dict[str, Any] | None = None,
    ) -> dict[str, list[ChatMessage]]:
        """Send chat messages to Idemcore and return assistant replies with receipt metadata."""
        token = self._resolve_api_key()
        wire_messages = _convert_messages(messages)

        merged_kwargs: dict[str, Any] = {**self.generation_kwargs, **(generation_kwargs or {})}
        validated = _validate_generation_kwargs(merged_kwargs)

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": wire_messages,
            **validated,
        }
        if self.privacy is not None:
            payload["idemcore"] = {"privacy": self.privacy}

        endpoint = f"{self.api_base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

        if self._http_client is not None:
            response = self._http_client.post(endpoint, json=payload, headers=headers)
        else:
            with httpx.Client(timeout=self.timeout) as client:
                response = client.post(endpoint, json=payload, headers=headers)

        if response.status_code >= 400:
            raise IdemcoreAPIError(
                f"Idemcore API request failed with HTTP {response.status_code}: {response.text}",
                status_code=response.status_code,
            )

        data = response.json()
        choices = data.get("choices") or []
        if not choices:
            raise IdemcoreAPIError("Idemcore API response did not contain any choices.")

        choice = choices[0]
        message_obj = choice.get("message") or {}
        content = message_obj.get("content") or ""
        finish_reason = choice.get("finish_reason")
        usage = data.get("usage") or {}
        receipt_fields = _extract_receipt_fields(data, response.headers)

        meta: dict[str, Any] = {
            "id": data.get("id"),
            "model": data.get("model") or self.model,
            "finish_reason": finish_reason,
            "usage": usage,
            **receipt_fields,
        }

        reply = ChatMessage.from_assistant(content, meta=meta)

        if self.verify_receipts:
            verification = verify_haystack_receipt(
                reply,
                keys=self.trusted_keys,
                messages=wire_messages,
                output_text=content,
                raise_on_failure=True,
            )
            if not verification.ok:
                raise IdemcoreReceiptError("Receipt verification failed.")
            reply.meta["idemcore_verified"] = True

        return {"replies": [reply]}
