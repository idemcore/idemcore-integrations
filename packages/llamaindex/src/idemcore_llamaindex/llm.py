# SPDX-License-Identifier: Apache-2.0
"""LlamaIndex CustomLLM wrapper for the Idemcore OpenAI-compatible API."""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import httpx
from llama_index.core.base.llms.types import (
    ChatMessage,
    ChatResponse,
    ChatResponseGen,
    CompletionResponse,
    CompletionResponseGen,
    LLMMetadata,
    MessageRole,
)
from llama_index.core.bridge.pydantic import Field, PrivateAttr
from llama_index.core.llms import CustomLLM
from llama_index.core.llms.callbacks import llm_chat_callback, llm_completion_callback

from .errors import IdemcoreAPIError
from .receipt import extract_receipt_fields
from .sse import iter_sse_json

DEFAULT_API_BASE_URL = "https://api.idemcore.net/v1"
DEFAULT_MODEL = "qwen3-30b-a3b-fp8"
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


def _convert_messages(messages: Sequence[ChatMessage]) -> list[dict[str, str]]:
    if not messages:
        raise ValueError("messages must contain at least one ChatMessage.")
    wire: list[dict[str, str]] = []
    for msg in messages:
        role = msg.role.value if hasattr(msg.role, "value") else str(msg.role)
        content = msg.content if msg.content is not None else ""
        wire.append({"role": role, "content": content})
    return wire


def _build_additional_kwargs(
    receipt_fields: Mapping[str, Any],
    data: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {}
    if receipt_fields.get("idemcore_receipt") is not None:
        kwargs["idemcore_receipt"] = receipt_fields["idemcore_receipt"]
    if receipt_fields.get("idemcore_receipt_sha256") is not None:
        kwargs["idemcore_receipt_sha256"] = receipt_fields["idemcore_receipt_sha256"]
    if receipt_fields.get("idemcore_receipt_id") is not None:
        kwargs["idemcore_receipt_id"] = receipt_fields["idemcore_receipt_id"]
    if receipt_fields.get("idemcore_salt") is not None:
        kwargs["idemcore_salt"] = receipt_fields["idemcore_salt"]
    if receipt_fields.get("idemcore_privacy") is not None:
        kwargs["idemcore_privacy"] = receipt_fields["idemcore_privacy"]
    if isinstance(data, Mapping):
        if isinstance(data.get("usage"), Mapping):
            kwargs["usage"] = dict(data["usage"])
        if isinstance(data.get("model"), str):
            kwargs["model"] = data["model"]
        if isinstance(data.get("id"), str):
            kwargs["id"] = data["id"]
    return kwargs


class IdemcoreLLM(CustomLLM):
    """LlamaIndex CustomLLM calling Idemcore's OpenAI-compatible /v1/chat/completions.

    Captures the signed Idemcore receipt on every response in
    additional_kwargs["idemcore_receipt"] as well as llm.last_receipt.
    """

    model: str = Field(
        default=DEFAULT_MODEL,
        description="Idemcore model identifier.",
    )
    api_key: str | None = Field(
        default=None,
        exclude=True,
        repr=False,
        description="Idemcore API key. Defaults to the IDEMCORE_API_KEY environment variable.",
    )
    base_url: str = Field(
        default=DEFAULT_API_BASE_URL,
        description="Base URL for the Idemcore OpenAI-compatible API.",
    )
    context_window: int = Field(
        default=32768,
        description="Maximum context window size exposed in LLMMetadata.",
    )
    num_output: int = Field(
        default=2048,
        description="Default maximum output token count exposed in LLMMetadata.",
    )
    max_tokens: int | None = Field(
        default=None,
        description="Optional default max_tokens sent on each request.",
    )
    timeout: float = Field(
        default=60.0,
        description="HTTP request timeout in seconds.",
    )
    extra_headers: dict[str, str] = Field(
        default_factory=dict,
        description="Optional additional HTTP headers merged into requests.",
    )

    _last_receipt: dict[str, Any] | None = PrivateAttr(default=None)
    _http_client: httpx.Client | None = PrivateAttr(default=None)

    def __init__(
        self,
        *,
        http_client: httpx.Client | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._http_client = http_client

    @classmethod
    def class_name(cls) -> str:
        return "idemcore_llm"

    @property
    def metadata(self) -> LLMMetadata:
        return LLMMetadata(
            context_window=self.context_window,
            num_output=self.num_output,
            is_chat_model=True,
            is_function_calling_model=False,
            model_name=self.model,
            system_role=MessageRole.SYSTEM,
        )

    @property
    def last_receipt(self) -> dict[str, Any] | None:
        """Return a copy of the most recently captured Idemcore receipt, if any."""
        return dict(self._last_receipt) if self._last_receipt is not None else None

    def _resolve_api_key(self) -> str:
        key = self.api_key or os.environ.get("IDEMCORE_API_KEY")
        if not key or not key.strip():
            raise ValueError(
                "Idemcore API key is required. Pass api_key=... or set IDEMCORE_API_KEY."
            )
        return key.strip()

    def _endpoint(self) -> str:
        return f"{self.base_url.rstrip('/')}/chat/completions"

    def _headers(self) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self._resolve_api_key()}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        headers.update(self.extra_headers)
        return headers

    def _build_body(
        self,
        messages: list[dict[str, str]],
        *,
        stream: bool,
        kwargs: Mapping[str, Any],
    ) -> dict[str, Any]:
        gen = _validate_generation_kwargs(kwargs)
        if "max_tokens" not in gen and self.max_tokens is not None:
            gen["max_tokens"] = self.max_tokens
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": 0,
            "stream": stream,
        }
        body.update(gen)
        return body

    def _post_json(self, body: dict[str, Any]) -> tuple[dict[str, Any], Mapping[str, str]]:
        url = self._endpoint()
        headers = self._headers()
        owns_client = self._http_client is None
        client = self._http_client or httpx.Client(timeout=self.timeout)
        try:
            response = client.post(url, headers=headers, json=body)
        except httpx.HTTPError as exc:
            raise IdemcoreAPIError(f"Idemcore request failed: {exc}") from exc
        finally:
            if owns_client:
                client.close()

        if response.status_code >= 400:
            raise IdemcoreAPIError(
                f"Idemcore API returned HTTP {response.status_code}: {response.text}",
                status_code=response.status_code,
                body=response.text,
            )

        try:
            data = response.json()
        except ValueError as exc:
            raise IdemcoreAPIError(
                f"Idemcore API returned invalid JSON: {exc}",
                status_code=response.status_code,
                body=response.text,
            ) from exc

        if not isinstance(data, dict):
            raise IdemcoreAPIError(
                "Idemcore API returned a non-object JSON payload.",
                status_code=response.status_code,
                body=response.text,
            )
        return data, response.headers

    def _parse_choice_text(self, data: Mapping[str, Any]) -> tuple[str, str]:
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise IdemcoreAPIError("Idemcore API response is missing choices.")
        choice = choices[0]
        if not isinstance(choice, Mapping):
            raise IdemcoreAPIError("Idemcore API response choice is malformed.")
        message = choice.get("message")
        if not isinstance(message, Mapping):
            raise IdemcoreAPIError("Idemcore API response choice is missing message.")
        content = message.get("content")
        text = content if isinstance(content, str) else ""
        role = message.get("role")
        role_str = role if isinstance(role, str) and role else MessageRole.ASSISTANT.value
        return text, role_str

    def _record_receipt(self, receipt_fields: Mapping[str, Any]) -> None:
        rec = receipt_fields.get("idemcore_receipt")
        if isinstance(rec, Mapping):
            self._last_receipt = dict(rec)

    def _call_messages(
        self,
        messages: list[dict[str, str]],
        kwargs: Mapping[str, Any],
    ) -> tuple[str, str, dict[str, Any], dict[str, Any]]:
        body = self._build_body(messages, stream=False, kwargs=kwargs)
        data, headers = self._post_json(body)
        text, role_str = self._parse_choice_text(data)
        receipt_fields = extract_receipt_fields(data, headers)
        self._record_receipt(receipt_fields)
        additional_kwargs = _build_additional_kwargs(receipt_fields, data)
        return text, role_str, additional_kwargs, data

    def _stream_messages(
        self,
        messages: list[dict[str, str]],
        kwargs: Mapping[str, Any],
    ) -> Any:
        body = self._build_body(messages, stream=True, kwargs=kwargs)
        url = self._endpoint()
        headers = self._headers()
        headers["Accept"] = "text/event-stream"

        owns_client = self._http_client is None
        client = self._http_client or httpx.Client(timeout=self.timeout)

        def _gen() -> Any:
            accumulated = ""
            latest_receipt_fields: dict[str, Any] = {}
            try:
                with client.stream("POST", url, headers=headers, json=body) as response:
                    if response.status_code >= 400:
                        raw_body = response.read().decode("utf-8", errors="replace")
                        raise IdemcoreAPIError(
                            f"Idemcore streaming API returned HTTP {response.status_code}: "
                            f"{raw_body}",
                            status_code=response.status_code,
                            body=raw_body,
                        )

                    for event in iter_sse_json(response.iter_lines()):
                        delta_text = ""
                        choices = event.get("choices")
                        if isinstance(choices, list) and choices:
                            choice = choices[0]
                            if isinstance(choice, Mapping):
                                delta = choice.get("delta")
                                if isinstance(delta, Mapping) and isinstance(
                                    delta.get("content"), str
                                ):
                                    delta_text = delta["content"]

                        accumulated += delta_text
                        event_receipt = extract_receipt_fields(event, response.headers)
                        if event_receipt.get("idemcore_receipt") is not None:
                            latest_receipt_fields = event_receipt
                            self._record_receipt(event_receipt)
                        elif (
                            event_receipt.get("idemcore_receipt_id") is not None
                            and not latest_receipt_fields
                        ):
                            latest_receipt_fields = event_receipt

                        additional_kwargs = _build_additional_kwargs(
                            latest_receipt_fields,
                            event,
                        )
                        yield accumulated, delta_text, additional_kwargs, event
            except httpx.HTTPError as exc:
                raise IdemcoreAPIError(f"Idemcore streaming request failed: {exc}") from exc
            finally:
                if owns_client:
                    client.close()

        return _gen()

    @llm_completion_callback()
    def complete(
        self,
        prompt: str,
        formatted: bool = False,
        **kwargs: Any,
    ) -> CompletionResponse:
        del formatted
        text, _, additional_kwargs, raw = self._call_messages(
            [{"role": "user", "content": prompt}],
            kwargs,
        )
        return CompletionResponse(
            text=text,
            raw=raw,
            additional_kwargs=additional_kwargs,
        )

    @llm_completion_callback()
    def stream_complete(
        self,
        prompt: str,
        formatted: bool = False,
        **kwargs: Any,
    ) -> CompletionResponseGen:
        del formatted

        def gen() -> CompletionResponseGen:
            for accumulated, delta_text, additional_kwargs, raw in self._stream_messages(
                [{"role": "user", "content": prompt}],
                kwargs,
            ):
                yield CompletionResponse(
                    text=accumulated,
                    delta=delta_text,
                    raw=raw,
                    additional_kwargs=additional_kwargs,
                )

        return gen()

    @llm_chat_callback()
    def chat(
        self,
        messages: Sequence[ChatMessage],
        **kwargs: Any,
    ) -> ChatResponse:
        wire = _convert_messages(messages)
        text, role_str, additional_kwargs, raw = self._call_messages(wire, kwargs)
        msg_role = (
            MessageRole(role_str)
            if role_str in {r.value for r in MessageRole}
            else MessageRole.ASSISTANT
        )
        return ChatResponse(
            message=ChatMessage(
                role=msg_role,
                content=text,
                additional_kwargs=dict(additional_kwargs),
            ),
            raw=raw,
            additional_kwargs=additional_kwargs,
        )

    @llm_chat_callback()
    def stream_chat(
        self,
        messages: Sequence[ChatMessage],
        **kwargs: Any,
    ) -> ChatResponseGen:
        wire = _convert_messages(messages)

        def gen() -> ChatResponseGen:
            for accumulated, delta_text, additional_kwargs, raw in self._stream_messages(
                wire,
                kwargs,
            ):
                yield ChatResponse(
                    message=ChatMessage(
                        role=MessageRole.ASSISTANT,
                        content=accumulated,
                        additional_kwargs=dict(additional_kwargs),
                    ),
                    delta=delta_text,
                    raw=raw,
                    additional_kwargs=additional_kwargs,
                )

        return gen()
