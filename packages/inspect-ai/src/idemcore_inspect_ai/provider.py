"""Inspect AI ModelAPI provider backed by the Idemcore OpenAI-compatible API."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from typing import Any

import httpx
from inspect_ai.model import (
    ChatCompletionChoice,
    ChatMessage,
    ChatMessageAssistant,
    ContentImage,
    ContentReasoning,
    ContentText,
    GenerateConfig,
    ModelAPI,
    ModelOutput,
    ModelUsage,
    StopReason,
)
from inspect_ai.model._registry import modelapi
from inspect_ai.tool import ToolCall as InspectToolCall
from inspect_ai.tool import ToolChoice, ToolFunction, ToolInfo

from .receipts import ReceiptEntry, ReceiptLedger, extract_receipt

DEFAULT_BASE_URL = "https://api.idemcore.net/v1"
DEFAULT_MODEL = "qwen3-30b-a3b-fp8"
SUPPORTED_MODELS: tuple[str, ...] = (
    "qwen3-30b-a3b-fp8",
    "qwen3-coder-30b-a3b-fp8",
    "qwen3-vl-30b-a3b-fp8",
)
IDEMCORE_ENV_KEY = "IDEMCORE_API_KEY"
IDEMCORE_ENV_BASE_URL = "IDEMCORE_BASE_URL"
DETERMINISTIC_TEMPERATURE = 0.0
DEFAULT_TIMEOUT = 120.0
PACKAGE_VERSION = "0.1.2"
RECEIPT_METADATA_KEY = "idemcore_receipt"

_RESERVED_BODY_KEYS = frozenset(
    {"model", "messages", "stream", "tools", "tool_choice", "temperature"}
)

_STOP_REASONS: dict[str, StopReason] = {
    "stop": "stop",
    "length": "max_tokens",
    "max_tokens": "max_tokens",
    "model_length": "model_length",
    "tool_calls": "tool_calls",
    "function_call": "tool_calls",
    "content_filter": "content_filter",
}


class IdemcoreError(RuntimeError):
    """Base error raised by idemcore-inspect-ai."""


class IdemcoreConfigError(IdemcoreError):
    """Raised when configuration such as the API key or base URL is invalid."""


class IdemcoreAPIError(IdemcoreError):
    """Raised when the Idemcore HTTP endpoint returns a non-2xx status or an invalid body."""

    def __init__(self, status_code: int, message: str, body: str = "") -> None:
        super().__init__(f"Idemcore API error ({status_code}): {message}")
        self.status_code = status_code
        self.body = body


# ---------------------------------------------------------------------- request conversion
def _content_parts(content: str | Sequence[Any]) -> str | list[dict[str, Any]]:
    """Convert Inspect message content into OpenAI chat content."""
    if isinstance(content, str):
        return content
    parts: list[dict[str, Any]] = []
    for item in content:
        if isinstance(item, ContentText):
            parts.append({"type": "text", "text": item.text})
        elif isinstance(item, ContentImage):
            image: dict[str, Any] = {"url": item.image}
            if item.detail and item.detail != "auto":
                image["detail"] = item.detail
            parts.append({"type": "image_url", "image_url": image})
        elif isinstance(item, ContentReasoning):
            if not item.redacted:
                parts.append({"type": "text", "text": item.reasoning})
        else:
            text = getattr(item, "text", None)
            if isinstance(text, str):
                parts.append({"type": "text", "text": text})
    if all(part["type"] == "text" for part in parts):
        return "\n".join(part["text"] for part in parts)
    return parts


def _text_of(content: str | list[dict[str, Any]]) -> str:
    if isinstance(content, str):
        return content
    return "\n".join(part["text"] for part in content if part.get("type") == "text")


def messages_to_openai(messages: Sequence[ChatMessage]) -> list[dict[str, Any]]:
    """Convert Inspect ChatMessage objects into OpenAI-style chat messages."""
    out: list[dict[str, Any]] = []
    for message in messages:
        role = message.role
        if role == "assistant":
            entry: dict[str, Any] = {"role": "assistant"}
            text = _text_of(_content_parts(message.content))
            tool_calls = getattr(message, "tool_calls", None) or []
            entry["content"] = text if text or not tool_calls else None
            if tool_calls:
                entry["tool_calls"] = [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {
                            "name": call.function,
                            "arguments": json.dumps(call.arguments, ensure_ascii=False),
                        },
                    }
                    for call in tool_calls
                ]
            out.append(entry)
        elif role == "tool":
            text = _text_of(_content_parts(message.content))
            error = getattr(message, "error", None)
            if error is not None and not text:
                text = str(getattr(error, "message", error))
            out.append(
                {
                    "role": "tool",
                    "tool_call_id": getattr(message, "tool_call_id", None) or "",
                    "content": text,
                }
            )
        else:
            out.append({"role": role, "content": _content_parts(message.content)})
    return out


def tools_to_openai(tools: Sequence[ToolInfo]) -> list[dict[str, Any]]:
    """Convert Inspect ToolInfo definitions into OpenAI function tools."""
    result: list[dict[str, Any]] = []
    for tool in tools:
        function = tool.model_dump(mode="json", exclude_none=True, exclude={"options"})
        result.append({"type": "function", "function": function})
    return result


def tool_choice_to_openai(tool_choice: ToolChoice | None) -> Any:
    """Map an Inspect ToolChoice to the OpenAI tool_choice value."""
    if tool_choice is None:
        return None
    if isinstance(tool_choice, ToolFunction):
        return {"type": "function", "function": {"name": tool_choice.name}}
    if tool_choice == "any":
        return "required"
    if tool_choice in ("auto", "none"):
        return tool_choice
    return "auto"


def map_stop_reason(finish_reason: Any, has_tool_calls: bool) -> StopReason:
    """Map an OpenAI finish_reason to an Inspect StopReason."""
    if isinstance(finish_reason, str) and finish_reason in _STOP_REASONS:
        mapped = _STOP_REASONS[finish_reason]
        if mapped == "stop" and has_tool_calls:
            return "tool_calls"
        return mapped
    if has_tool_calls:
        return "tool_calls"
    return "unknown"


def usage_from_openai(usage: Any) -> ModelUsage | None:
    """Map an OpenAI-style usage object to ModelUsage."""
    if not isinstance(usage, Mapping):
        return None

    def _int(value: Any) -> int:
        try:
            return int(value)
        except (TypeError, ValueError):
            return 0

    input_tokens = _int(usage.get("prompt_tokens", usage.get("input_tokens", 0)))
    output_tokens = _int(usage.get("completion_tokens", usage.get("output_tokens", 0)))
    total = usage.get("total_tokens")
    total_tokens = _int(total) if total is not None else input_tokens + output_tokens
    result = ModelUsage(
        input_tokens=input_tokens, output_tokens=output_tokens, total_tokens=total_tokens
    )
    details = usage.get("prompt_tokens_details")
    if isinstance(details, Mapping) and details.get("cached_tokens") is not None:
        result.input_tokens_cache_read = _int(details.get("cached_tokens"))
    completion_details = usage.get("completion_tokens_details")
    if (
        isinstance(completion_details, Mapping)
        and completion_details.get("reasoning_tokens") is not None
    ):
        result.reasoning_tokens = _int(completion_details.get("reasoning_tokens"))
    return result


def _parse_tool_calls(raw_calls: Any) -> list[InspectToolCall]:
    calls: list[InspectToolCall] = []
    if not isinstance(raw_calls, list):
        return calls
    for index, raw in enumerate(raw_calls):
        if not isinstance(raw, Mapping):
            continue
        function = raw.get("function") if isinstance(raw.get("function"), Mapping) else {}
        name = str(function.get("name", ""))
        arguments_raw = function.get("arguments", "{}")
        parse_error: str | None = None
        arguments: dict[str, Any]
        if isinstance(arguments_raw, Mapping):
            arguments = dict(arguments_raw)
        else:
            try:
                parsed = json.loads(arguments_raw) if arguments_raw else {}
                if isinstance(parsed, dict):
                    arguments = parsed
                else:
                    arguments = {}
                    parse_error = "tool arguments were not a JSON object"
            except (TypeError, ValueError) as exc:
                arguments = {}
                parse_error = f"could not parse tool arguments: {exc}"
        calls.append(
            InspectToolCall(
                id=str(raw.get("id") or f"call_{index}"),
                function=name,
                arguments=arguments,
                parse_error=parse_error,
            )
        )
    return calls


def _assistant_content(
    message: Mapping[str, Any],
) -> str | list[ContentText | ContentReasoning]:
    content = message.get("content")
    if isinstance(content, list):
        text = "\n".join(
            str(part.get("text", ""))
            for part in content
            if isinstance(part, Mapping) and part.get("type") == "text"
        )
    elif isinstance(content, str):
        text = content
    else:
        text = ""
    reasoning = message.get("reasoning_content") or message.get("reasoning")
    if isinstance(reasoning, str) and reasoning:
        blocks: list[ContentText | ContentReasoning] = [ContentReasoning(reasoning=reasoning)]
        if text:
            blocks.append(ContentText(text=text))
        return blocks
    return text


# ---------------------------------------------------------------------- provider
@modelapi(name="idemcore")
class IdemcoreAPI(ModelAPI):
    """Inspect AI model provider for Idemcore with signed verifiable receipts.

    Use it as: inspect eval <task> --model idemcore/qwen3-30b-a3b-fp8, or
    get_model("idemcore/qwen3-30b-a3b-fp8"). Every request is sent with
    temperature=0.0 for greedy decoding.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        base_url: str | None = None,
        api_key: str | None = None,
        config: GenerateConfig | None = None,
        http_client: httpx.AsyncClient | None = None,
        timeout: float | None = None,
        **model_args: Any,
    ) -> None:
        model_name = model_name or DEFAULT_MODEL
        config = config if config is not None else GenerateConfig()
        super().__init__(
            model_name=model_name,
            base_url=base_url,
            api_key=api_key,
            api_key_vars=[IDEMCORE_ENV_KEY],
            config=config,
        )
        key = self.api_key or os.environ.get(IDEMCORE_ENV_KEY)
        if not key:
            raise IdemcoreConfigError(
                "An Idemcore API key is required. Pass api_key=... or set IDEMCORE_API_KEY."
            )
        resolved_base = base_url or os.environ.get(IDEMCORE_ENV_BASE_URL) or DEFAULT_BASE_URL
        if not isinstance(resolved_base, str) or not resolved_base.strip():
            raise IdemcoreConfigError("base_url must be a non-empty URL.")
        self._api_key = key
        self._base_url = resolved_base.strip().rstrip("/")
        self.base_url = self._base_url
        if timeout is None:
            timeout = float(config.timeout) if config.timeout else DEFAULT_TIMEOUT
        self._timeout = float(timeout)
        extra_body = model_args.pop("extra_body", None)
        model_args.pop("temperature", None)
        self._model_args = {
            k: v for k, v in model_args.items() if k not in _RESERVED_BODY_KEYS and v is not None
        }
        self._extra_body = (
            {k: v for k, v in extra_body.items() if k not in _RESERVED_BODY_KEYS}
            if isinstance(extra_body, Mapping)
            else {}
        )
        self._client = http_client
        self._owns_client = http_client is None
        self._ledger = ReceiptLedger()

    def __repr__(self) -> str:
        return f"IdemcoreAPI(model_name={self.model_name!r}, base_url={self._base_url!r})"

    # ------------------------------------------------------------------ receipts
    @property
    def ledger(self) -> ReceiptLedger:
        """Return the thread-safe receipt ledger used by this provider."""
        return self._ledger

    @property
    def last_receipt(self) -> dict[str, Any] | None:
        return self._ledger.last_receipt

    @property
    def last_receipt_entry(self) -> ReceiptEntry | None:
        return self._ledger.last_receipt_entry

    @property
    def receipts(self) -> list[dict[str, Any]]:
        return self._ledger.receipts

    @property
    def receipt_entries(self) -> list[ReceiptEntry]:
        return self._ledger.receipt_entries

    def clear_receipts(self) -> None:
        """Remove all receipts recorded by this provider."""
        self._ledger.clear_receipts()

    # ------------------------------------------------------------------ http
    @property
    def endpoint(self) -> str:
        if self._base_url.endswith("/chat/completions"):
            return self._base_url
        return f"{self._base_url}/chat/completions"

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self._timeout)
        return self._client

    async def aclose(self) -> None:
        """Close the underlying async HTTP client if this provider created it."""
        if self._client is not None and self._owns_client:
            await self._client.aclose()
            self._client = None

    def close(self) -> None:
        """Synchronous close is a no-op; use aclose() or the model context manager."""
        return

    def _headers(self, config: GenerateConfig) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": f"idemcore-inspect-ai/{PACKAGE_VERSION}",
        }
        if config.extra_headers:
            headers.update({str(k): str(v) for k, v in config.extra_headers.items()})
        return headers

    def build_request(
        self,
        input: list[ChatMessage],
        tools: list[ToolInfo],
        tool_choice: ToolChoice,
        config: GenerateConfig,
    ) -> dict[str, Any]:
        """Build the JSON body for /chat/completions with temperature=0.0."""
        payload: dict[str, Any] = {
            "model": self.service_model_name() or DEFAULT_MODEL,
            "messages": messages_to_openai(input),
            "stream": False,
        }
        if config.max_tokens is not None:
            payload["max_tokens"] = config.max_tokens
        if config.top_p is not None:
            payload["top_p"] = config.top_p
        if config.stop_seqs:
            payload["stop"] = list(config.stop_seqs)
        if config.seed is not None:
            payload["seed"] = config.seed
        if config.frequency_penalty is not None:
            payload["frequency_penalty"] = config.frequency_penalty
        if config.presence_penalty is not None:
            payload["presence_penalty"] = config.presence_penalty
        openai_tools = tools_to_openai(tools)
        if openai_tools:
            payload["tools"] = openai_tools
            choice = tool_choice_to_openai(tool_choice)
            if choice is not None:
                payload["tool_choice"] = choice
            if config.parallel_tool_calls is not None:
                payload["parallel_tool_calls"] = config.parallel_tool_calls
        if config.extra_body:
            for key, value in config.extra_body.items():
                if key not in _RESERVED_BODY_KEYS:
                    payload[key] = value
        for source in (self._extra_body, self._model_args):
            for key, value in source.items():
                if key not in _RESERVED_BODY_KEYS:
                    payload[key] = value
        # Greedy decoding is enforced regardless of GenerateConfig or model args.
        payload["temperature"] = DETERMINISTIC_TEMPERATURE
        return payload

    def _record(
        self,
        data: Mapping[str, Any],
        headers: Mapping[str, str] | None,
    ) -> tuple[dict[str, Any] | None, str | None]:
        receipt, digest = extract_receipt(data, headers)
        if receipt is None:
            return None, None
        entry = self._ledger.record(
            receipt,
            receipt_sha256=digest,
            response_id=str(data["id"]) if data.get("id") is not None else None,
            model=str(data.get("model") or self.model_name),
        )
        return receipt, entry.receipt_sha256

    async def generate(
        self,
        input: list[ChatMessage],
        tools: list[ToolInfo],
        tool_choice: ToolChoice,
        config: GenerateConfig,
    ) -> ModelOutput:
        payload = self.build_request(input, tools, tool_choice, config)
        timeout = float(config.timeout) if config.timeout else self._timeout
        try:
            response = await self._get_client().post(
                self.endpoint, json=payload, headers=self._headers(config), timeout=timeout
            )
        except httpx.HTTPError as exc:
            raise IdemcoreAPIError(0, f"HTTP request failed: {exc}") from exc

        if response.status_code >= 400:
            message = response.reason_phrase or "request failed"
            try:
                err_body = response.json()
                if isinstance(err_body, dict) and err_body.get("error") is not None:
                    err = err_body["error"]
                    message = err.get("message", message) if isinstance(err, dict) else str(err)
            except ValueError:
                pass
            raise IdemcoreAPIError(response.status_code, str(message), body=response.text)
        try:
            data = response.json()
        except ValueError as exc:
            raise IdemcoreAPIError(response.status_code, "response was not valid JSON") from exc
        if not isinstance(data, dict):
            raise IdemcoreAPIError(response.status_code, "response JSON was not an object")
        if isinstance(data.get("error"), (dict, str)):
            err = data["error"]
            message = err.get("message", "request failed") if isinstance(err, dict) else err
            raise IdemcoreAPIError(response.status_code, str(message), body=response.text)
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], Mapping):
            raise IdemcoreAPIError(response.status_code, "response did not contain choices")

        choice = choices[0]
        message_obj = choice.get("message") if isinstance(choice.get("message"), Mapping) else {}
        tool_calls = _parse_tool_calls(message_obj.get("tool_calls"))
        assistant = ChatMessageAssistant(
            content=_assistant_content(message_obj),
            tool_calls=tool_calls or None,
            model=str(data.get("model") or self.model_name),
            source="generate",
        )
        stop_reason = map_stop_reason(choice.get("finish_reason"), bool(tool_calls))
        output = ModelOutput(
            model=str(data.get("model") or self.model_name),
            choices=[ChatCompletionChoice(message=assistant, stop_reason=stop_reason)],
            usage=usage_from_openai(data.get("usage")),
        )
        if data.get("id") is not None:
            output.response_id = str(data["id"])

        receipt, digest = self._record(data, response.headers)
        if receipt is not None:
            metadata = dict(output.metadata or {})
            # Keep the signed receipt unchanged so it can be verified as-is, and
            # carry the digest next to it.
            attached: dict[str, Any] = {"receipt": dict(receipt), "receipt_sha256": digest}
            metadata[RECEIPT_METADATA_KEY] = attached
            output.metadata = metadata
        return output


__all__ = [
    "DEFAULT_BASE_URL",
    "DEFAULT_MODEL",
    "DETERMINISTIC_TEMPERATURE",
    "IDEMCORE_ENV_BASE_URL",
    "IDEMCORE_ENV_KEY",
    "RECEIPT_METADATA_KEY",
    "SUPPORTED_MODELS",
    "IdemcoreAPI",
    "IdemcoreAPIError",
    "IdemcoreConfigError",
    "IdemcoreError",
    "map_stop_reason",
    "messages_to_openai",
    "tool_choice_to_openai",
    "tools_to_openai",
    "usage_from_openai",
]
