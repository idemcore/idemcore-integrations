"""Google ADK ``BaseLlm`` implementation backed by the Idemcore OpenAI-compatible API."""

from __future__ import annotations

import copy
import json
import os
from collections.abc import AsyncGenerator, AsyncIterable, Mapping
from typing import Any

import httpx
from google.adk.models import BaseLlm, LlmRequest, LlmResponse
from google.genai import types
from pydantic import PrivateAttr

from .receipts import ReceiptEntry, ReceiptLedger, extract_receipt

DEFAULT_BASE_URL = "https://api.idemcore.net/v1"
DEFAULT_MODEL = "qwen3-30b-a3b-fp8"
SUPPORTED_MODELS: tuple[str, ...] = (
    "qwen3-30b-a3b-fp8",
    "qwen3-coder-30b-a3b-fp8",
    "qwen3-vl-30b-a3b-fp8",
)
IDEMCORE_ENV_KEY = "IDEMCORE_API_KEY"
DETERMINISTIC_TEMPERATURE = 0.0
DEFAULT_TIMEOUT = 120.0
PACKAGE_VERSION = "0.1.1"

_FINISH_REASONS: dict[str, types.FinishReason] = {
    "stop": types.FinishReason.STOP,
    "tool_calls": types.FinishReason.STOP,
    "function_call": types.FinishReason.STOP,
    "length": types.FinishReason.MAX_TOKENS,
    "content_filter": types.FinishReason.SAFETY,
}


class IdemcoreError(RuntimeError):
    """Base error raised by idemcore-adk."""


class IdemcoreConfigError(IdemcoreError):
    """Raised when configuration such as the API key or base URL is invalid."""


class IdemcoreAPIError(IdemcoreError):
    """Raised when the Idemcore HTTP endpoint returns a non-2xx status or invalid body."""

    def __init__(self, status_code: int, message: str, body: str = "") -> None:
        super().__init__(f"Idemcore API error ({status_code}): {message}")
        self.status_code = status_code
        self.body = body


# ---------------------------------------------------------------------- SSE
async def aiter_sse_events(lines: AsyncIterable[str]) -> AsyncGenerator[dict[str, Any]]:
    """Yield parsed JSON objects from OpenAI-style server-sent event lines."""
    data_lines: list[str] = []

    def _parse(payload: str) -> dict[str, Any] | None:
        try:
            event = json.loads(payload)
        except json.JSONDecodeError:
            return None
        return event if isinstance(event, dict) else None

    async for raw_line in lines:
        line = raw_line.rstrip("\r\n")
        if line == "":
            if data_lines:
                payload = "\n".join(data_lines)
                data_lines = []
                if payload.strip() == "[DONE]":
                    return
                event = _parse(payload)
                if event is not None:
                    yield event
            continue
        if line.startswith(":"):
            continue
        if line.startswith("data:"):
            data_lines.append(line[5:].lstrip())
    if data_lines:
        payload = "\n".join(data_lines)
        if payload.strip() != "[DONE]":
            event = _parse(payload)
            if event is not None:
                yield event


# ---------------------------------------------------------------------- request conversion
def _content_to_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "".join(parts)
    return str(content)


def _system_instruction_text(instruction: Any) -> str:
    if instruction is None:
        return ""
    if isinstance(instruction, str):
        return instruction
    if isinstance(instruction, types.Content):
        return "".join(p.text for p in instruction.parts or [] if p.text and not p.thought)
    if isinstance(instruction, types.Part):
        return instruction.text or ""
    if isinstance(instruction, list):
        return "".join(_system_instruction_text(item) for item in instruction)
    return str(instruction)


def _json_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        return str(value)


def contents_to_messages(llm_request: LlmRequest) -> list[dict[str, Any]]:
    """Convert ADK ``LlmRequest`` contents into OpenAI-style chat messages."""
    messages: list[dict[str, Any]] = []
    config = llm_request.config
    system_text = _system_instruction_text(getattr(config, "system_instruction", None))
    if system_text:
        messages.append({"role": "system", "content": system_text})

    for content in llm_request.contents or []:
        parts = list(content.parts or [])
        if not parts:
            continue
        role = "assistant" if content.role in ("model", "assistant") else "user"

        tool_messages: list[dict[str, Any]] = []
        text_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        for part in parts:
            if part.function_response is not None:
                fr = part.function_response
                tool_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": fr.id or fr.name or "",
                        "content": _json_text(fr.response if fr.response is not None else {}),
                    }
                )
                continue
            if part.function_call is not None:
                fc = part.function_call
                tool_calls.append(
                    {
                        "id": fc.id or f"call_{len(tool_calls)}",
                        "type": "function",
                        "function": {
                            "name": fc.name or "",
                            "arguments": json.dumps(fc.args or {}, ensure_ascii=False),
                        },
                    }
                )
                continue
            if part.text and not part.thought:
                text_parts.append(part.text)

        messages.extend(tool_messages)
        text = "".join(text_parts)
        if role == "assistant":
            if text or tool_calls:
                message: dict[str, Any] = {"role": "assistant", "content": text or None}
                if tool_calls:
                    message["tool_calls"] = tool_calls
                messages.append(message)
        elif text:
            messages.append({"role": "user", "content": text})
    return messages


def _lowercase_types(node: Any) -> Any:
    if isinstance(node, dict):
        out: dict[str, Any] = {}
        for key, value in node.items():
            if key == "type":
                if isinstance(value, str):
                    out[key] = value.lower()
                elif isinstance(value, list):
                    out[key] = [v.lower() if isinstance(v, str) else v for v in value]
                else:
                    out[key] = value
            else:
                out[key] = _lowercase_types(value)
        return out
    if isinstance(node, list):
        return [_lowercase_types(item) for item in node]
    return node


def _declaration_parameters(decl: types.FunctionDeclaration) -> dict[str, Any]:
    if decl.parameters_json_schema:
        params = _lowercase_types(copy.deepcopy(decl.parameters_json_schema))
    elif decl.parameters is not None:
        params = _lowercase_types(
            decl.parameters.model_dump(exclude_none=True, mode="json", by_alias=False)
        )
        params.pop("property_ordering", None)
    else:
        params = {}
    if not isinstance(params, dict):
        params = {}
    params.setdefault("type", "object")
    params.setdefault("properties", {})
    return params


def tools_to_openai(tools: Any) -> list[dict[str, Any]]:
    """Convert ADK ``types.Tool`` entries with function declarations into OpenAI tools."""
    result: list[dict[str, Any]] = []
    for tool in tools or []:
        declarations = getattr(tool, "function_declarations", None) or []
        for decl in declarations:
            if not decl.name:
                continue
            result.append(
                {
                    "type": "function",
                    "function": {
                        "name": decl.name,
                        "description": decl.description or "",
                        "parameters": _declaration_parameters(decl),
                    },
                }
            )
    return result


# ---------------------------------------------------------------------- response conversion
def _parse_arguments(raw: Any) -> dict[str, Any]:
    if isinstance(raw, Mapping):
        return dict(raw)
    if not isinstance(raw, str) or not raw.strip():
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return {"_raw": raw}
    return parsed if isinstance(parsed, dict) else {"_value": parsed}


def _usage_metadata(raw: Any) -> types.GenerateContentResponseUsageMetadata | None:
    if not isinstance(raw, Mapping):
        return None
    prompt = int(raw.get("prompt_tokens") or raw.get("input_tokens") or 0)
    completion = int(raw.get("completion_tokens") or raw.get("output_tokens") or 0)
    total = int(raw.get("total_tokens") or (prompt + completion))
    return types.GenerateContentResponseUsageMetadata(
        prompt_token_count=prompt,
        candidates_token_count=completion,
        total_token_count=total,
    )


def _finish_reason(raw: Any) -> types.FinishReason | None:
    if not isinstance(raw, str):
        return None
    return _FINISH_REASONS.get(raw, types.FinishReason.OTHER)


def _function_call_parts(tool_calls: list[dict[str, Any]]) -> list[types.Part]:
    parts: list[types.Part] = []
    for index, call in enumerate(tool_calls):
        function = call.get("function") if isinstance(call.get("function"), Mapping) else {}
        parts.append(
            types.Part(
                function_call=types.FunctionCall(
                    id=str(call.get("id") or f"call_{index}"),
                    name=str(function.get("name") or ""),
                    args=_parse_arguments(function.get("arguments")),
                )
            )
        )
    return parts


def _receipt_metadata(entry: ReceiptEntry | None) -> dict[str, Any] | None:
    if entry is None:
        return None
    return {
        "idemcore": {
            "receipt": copy.deepcopy(entry.receipt),
            "receipt_sha256": entry.receipt_sha256,
        }
    }


class IdemcoreLlm(BaseLlm):
    """ADK ``BaseLlm`` that calls Idemcore and records signed receipts.

    Works with ``LlmAgent`` and ``InMemoryRunner``. Every request is sent with
    ``temperature=0.0`` for greedy decoding.
    """

    model: str = DEFAULT_MODEL

    _api_key: str = PrivateAttr(default="")
    _base_url: str = PrivateAttr(default=DEFAULT_BASE_URL)
    _timeout: float = PrivateAttr(default=DEFAULT_TIMEOUT)
    _client: httpx.AsyncClient | None = PrivateAttr(default=None)
    _extra_headers: dict[str, str] = PrivateAttr(default_factory=dict)
    _ledger: ReceiptLedger = PrivateAttr(default_factory=ReceiptLedger)

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        *,
        api_key: str | None = None,
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = DEFAULT_TIMEOUT,
        http_client: httpx.AsyncClient | None = None,
        extra_headers: Mapping[str, str] | None = None,
        **data: Any,
    ) -> None:
        key = api_key or os.environ.get(IDEMCORE_ENV_KEY)
        if not key:
            raise IdemcoreConfigError(
                "An Idemcore API key is required. Pass api_key=... or set IDEMCORE_API_KEY."
            )
        if not base_url:
            raise IdemcoreConfigError("base_url must be a non-empty URL.")
        data.pop("temperature", None)
        super().__init__(model=model, **data)
        self._api_key = key
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout
        self._client = http_client
        self._extra_headers = dict(extra_headers or {})
        self._ledger = ReceiptLedger()

    @classmethod
    def supported_models(cls) -> list[str]:
        """Return regex patterns for the Idemcore hosted models."""
        return [name.replace(".", r"\.") for name in SUPPORTED_MODELS]

    def __repr__(self) -> str:
        return f"IdemcoreLlm(model={self.model!r}, base_url={self._base_url!r})"

    __str__ = __repr__

    # ------------------------------------------------------------------ receipts
    @property
    def ledger(self) -> ReceiptLedger:
        """Return the thread-safe receipt ledger used by this model."""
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
        """Remove all receipts recorded by this model."""
        self._ledger.clear_receipts()

    # ------------------------------------------------------------------ http
    @property
    def base_url(self) -> str:
        return self._base_url

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self._timeout)
        return self._client

    async def aclose(self) -> None:
        """Close the underlying async HTTP client."""
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    def _headers(self, *, stream: bool) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream" if stream else "application/json",
            "User-Agent": f"idemcore-adk/{PACKAGE_VERSION}",
        }
        headers.update(self._extra_headers)
        return headers

    def _build_payload(self, llm_request: LlmRequest, *, stream: bool) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": llm_request.model or self.model,
            "messages": contents_to_messages(llm_request),
        }
        config = llm_request.config
        if config is not None:
            tools = tools_to_openai(config.tools)
            if tools:
                payload["tools"] = tools
            if config.max_output_tokens is not None:
                payload["max_tokens"] = config.max_output_tokens
            if config.stop_sequences:
                payload["stop"] = list(config.stop_sequences)
            if config.top_p is not None:
                payload["top_p"] = config.top_p
            if config.seed is not None:
                payload["seed"] = config.seed
        payload["temperature"] = DETERMINISTIC_TEMPERATURE
        payload["stream"] = stream
        return payload

    def _record(
        self,
        payload: Mapping[str, Any] | None,
        headers: Mapping[str, str] | None,
        response_id: str | None,
        model: str | None,
    ) -> ReceiptEntry | None:
        receipt, digest = extract_receipt(payload, headers)
        if receipt is None:
            return None
        return self._ledger.record(
            receipt,
            receipt_sha256=digest,
            response_id=response_id,
            model=model or self.model,
        )

    # ------------------------------------------------------------------ generate
    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        """Generate one model turn, non-streaming or over server-sent events."""
        if stream:
            async for response in self._generate_streaming(llm_request):
                yield response
        else:
            yield await self._generate_once(llm_request)

    async def _generate_once(self, llm_request: LlmRequest) -> LlmResponse:
        payload = self._build_payload(llm_request, stream=False)
        url = f"{self._base_url}/chat/completions"
        response = await self._get_client().post(
            url, json=payload, headers=self._headers(stream=False), timeout=self._timeout
        )
        if response.status_code >= 400:
            raise IdemcoreAPIError(
                response.status_code,
                response.reason_phrase or "request failed",
                body=response.text,
            )
        try:
            data = response.json()
        except ValueError as exc:
            raise IdemcoreAPIError(response.status_code, "response was not valid JSON") from exc
        if not isinstance(data, dict):
            raise IdemcoreAPIError(response.status_code, "response JSON was not an object")
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise IdemcoreAPIError(response.status_code, "response did not contain choices")

        choice = choices[0]
        message = choice.get("message") if isinstance(choice.get("message"), dict) else {}
        response_id = str(data["id"]) if data.get("id") is not None else None
        model = data.get("model") if isinstance(data.get("model"), str) else None
        entry = self._record(data, response.headers, response_id, model)

        parts: list[types.Part] = []
        text = _content_to_text(message.get("content"))
        if text:
            parts.append(types.Part(text=text))
        raw_calls = message.get("tool_calls")
        if isinstance(raw_calls, list):
            parts.extend(_function_call_parts([c for c in raw_calls if isinstance(c, dict)]))

        return LlmResponse(
            content=types.Content(role="model", parts=parts),
            partial=False,
            turn_complete=True,
            finish_reason=_finish_reason(choice.get("finish_reason")),
            usage_metadata=_usage_metadata(data.get("usage")),
            model_version=model,
            custom_metadata=_receipt_metadata(entry),
        )

    async def _generate_streaming(
        self, llm_request: LlmRequest
    ) -> AsyncGenerator[LlmResponse, None]:
        payload = self._build_payload(llm_request, stream=True)
        url = f"{self._base_url}/chat/completions"
        text_chunks: list[str] = []
        calls: dict[int, dict[str, Any]] = {}
        entry: ReceiptEntry | None = None
        usage: types.GenerateContentResponseUsageMetadata | None = None
        finish: Any = None
        model: str | None = None

        async with self._get_client().stream(
            "POST",
            url,
            json=payload,
            headers=self._headers(stream=True),
            timeout=self._timeout,
        ) as response:
            if response.status_code >= 400:
                body = (await response.aread()).decode("utf-8", errors="replace")
                raise IdemcoreAPIError(
                    response.status_code,
                    response.reason_phrase or "streaming request failed",
                    body=body,
                )
            if entry is None:
                entry = self._record(None, response.headers, None, None)
            async for event in aiter_sse_events(response.aiter_lines()):
                if isinstance(event.get("error"), (dict, str)):
                    err = event["error"]
                    message = err.get("message", "stream error") if isinstance(err, dict) else err
                    raise IdemcoreAPIError(response.status_code, str(message))
                if entry is None:
                    entry = self._record(
                        event,
                        None,
                        str(event.get("id")) if event.get("id") is not None else None,
                        event.get("model") if isinstance(event.get("model"), str) else None,
                    )
                if isinstance(event.get("model"), str):
                    model = event["model"]
                event_usage = _usage_metadata(event.get("usage"))
                if event_usage is not None:
                    usage = event_usage
                choices = event.get("choices")
                if not isinstance(choices, list) or not choices:
                    continue
                choice = choices[0] if isinstance(choices[0], dict) else {}
                if choice.get("finish_reason"):
                    finish = choice.get("finish_reason")
                delta = choice.get("delta")
                if not isinstance(delta, dict):
                    continue
                content = delta.get("content")
                text = _content_to_text(content) if content is not None else ""
                if text:
                    text_chunks.append(text)
                    yield LlmResponse(
                        content=types.Content(role="model", parts=[types.Part(text=text)]),
                        partial=True,
                    )
                raw_calls = delta.get("tool_calls")
                if isinstance(raw_calls, list):
                    for position, call in enumerate(raw_calls):
                        if not isinstance(call, Mapping):
                            continue
                        index = call.get("index")
                        index = index if isinstance(index, int) else position
                        slot = calls.setdefault(
                            index, {"id": None, "function": {"name": "", "arguments": ""}}
                        )
                        if call.get("id"):
                            slot["id"] = call["id"]
                        function = call.get("function")
                        if isinstance(function, Mapping):
                            if function.get("name") and not slot["function"]["name"]:
                                slot["function"]["name"] = function["name"]
                            arguments = function.get("arguments")
                            if isinstance(arguments, str):
                                slot["function"]["arguments"] += arguments
                            elif isinstance(arguments, Mapping):
                                slot["function"]["arguments"] = dict(arguments)

        parts: list[types.Part] = []
        full_text = "".join(text_chunks)
        if full_text:
            parts.append(types.Part(text=full_text))
        ordered = [calls[i] for i in sorted(calls)]
        if ordered:
            parts.extend(_function_call_parts(ordered))
            if finish is None:
                finish = "tool_calls"
        yield LlmResponse(
            content=types.Content(role="model", parts=parts),
            partial=False,
            turn_complete=True,
            finish_reason=_finish_reason(finish if finish is not None else "stop"),
            usage_metadata=usage,
            model_version=model,
            custom_metadata=_receipt_metadata(entry),
        )
