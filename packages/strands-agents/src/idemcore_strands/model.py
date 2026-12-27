"""Strands Agents ``Model`` implementation backed by the Idemcore OpenAI-compatible API."""

from __future__ import annotations

import copy
import json
import os
from collections.abc import AsyncGenerator, AsyncIterable, AsyncIterator, Mapping
from typing import Any, TypeVar

import httpx
from pydantic import BaseModel, ValidationError
from strands.models import Model
from strands.types.content import Messages, SystemContentBlock
from strands.types.streaming import StreamEvent
from strands.types.tools import ToolChoice, ToolSpec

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
PACKAGE_VERSION = "0.1.0"

T = TypeVar("T", bound=BaseModel)

_STOP_REASONS: dict[str, str] = {
    "stop": "end_turn",
    "tool_calls": "tool_use",
    "function_call": "tool_use",
    "length": "max_tokens",
    "content_filter": "content_filtered",
}


class IdemcoreError(RuntimeError):
    """Base error raised by idemcore-strands."""


class IdemcoreConfigError(IdemcoreError):
    """Raised when configuration such as the API key or base URL is invalid."""


class IdemcoreAPIError(IdemcoreError):
    """Raised when the Idemcore HTTP endpoint returns a non-2xx status or an invalid body."""

    def __init__(self, status_code: int, message: str, body: str = "") -> None:
        super().__init__(f"Idemcore API error ({status_code}): {message}")
        self.status_code = status_code
        self.body = body


class IdemcoreStructuredOutputError(IdemcoreError, ValueError):
    """Raised when a structured output response cannot be parsed into the output model."""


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
def _json_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        return str(value)


def _tool_result_text(tool_result: Mapping[str, Any]) -> str:
    parts: list[str] = []
    for item in tool_result.get("content") or []:
        if not isinstance(item, Mapping):
            continue
        if isinstance(item.get("text"), str):
            parts.append(item["text"])
        elif "json" in item:
            parts.append(_json_text(item["json"]))
    return "\n".join(parts)


def messages_to_openai(
    messages: Messages,
    system_prompt: str | None = None,
    system_prompt_content: list[SystemContentBlock] | None = None,
) -> list[dict[str, Any]]:
    """Convert Strands ``Messages`` into OpenAI-style chat messages.

    Tool results become ``role="tool"`` messages placed before the text of the same
    Strands message, and ``toolUse`` blocks become assistant ``tool_calls``.
    """
    out: list[dict[str, Any]] = []
    if system_prompt_content is None and system_prompt:
        system_prompt_content = [{"text": system_prompt}]
    for block in system_prompt_content or []:
        if isinstance(block, Mapping) and isinstance(block.get("text"), str):
            out.append({"role": "system", "content": block["text"]})

    for message in messages:
        role = message.get("role", "user")
        contents = message.get("content") or []
        tool_results: list[dict[str, Any]] = []
        tool_calls: list[dict[str, Any]] = []
        texts: list[str] = []
        for content in contents:
            if not isinstance(content, Mapping):
                continue
            if "toolResult" in content:
                tr = content["toolResult"]
                tool_results.append(
                    {
                        "role": "tool",
                        "tool_call_id": str(tr.get("toolUseId", "")),
                        "content": _tool_result_text(tr),
                    }
                )
            elif "toolUse" in content:
                tu = content["toolUse"]
                tool_calls.append(
                    {
                        "id": str(tu.get("toolUseId", "")),
                        "type": "function",
                        "function": {
                            "name": str(tu.get("name", "")),
                            "arguments": _json_text(tu.get("input", {})),
                        },
                    }
                )
            elif isinstance(content.get("text"), str):
                texts.append(content["text"])

        out.extend(tool_results)
        text = "".join(texts)
        if role == "assistant":
            if text or tool_calls:
                item: dict[str, Any] = {"role": "assistant", "content": text or None}
                if tool_calls:
                    item["tool_calls"] = tool_calls
                out.append(item)
        elif text or not tool_results:
            out.append({"role": "user", "content": text})
    return out


def tools_to_openai(tool_specs: list[ToolSpec] | None) -> list[dict[str, Any]]:
    """Convert Strands ``ToolSpec`` entries into OpenAI tool definitions."""
    result: list[dict[str, Any]] = []
    for spec in tool_specs or []:
        schema = spec.get("inputSchema") or {"type": "object", "properties": {}}
        if isinstance(schema, Mapping) and "json" in schema:
            schema = schema["json"]
        result.append(
            {
                "type": "function",
                "function": {
                    "name": spec.get("name", ""),
                    "description": spec.get("description", ""),
                    "parameters": copy.deepcopy(schema),
                },
            }
        )
    return result


def tool_choice_to_openai(tool_choice: ToolChoice | None) -> Any:
    """Map a Strands ``ToolChoice`` to the OpenAI ``tool_choice`` value."""
    if not tool_choice:
        return None
    if "any" in tool_choice:
        return "required"
    if "tool" in tool_choice and isinstance(tool_choice["tool"], Mapping):
        name = tool_choice["tool"].get("name")
        if name:
            return {"type": "function", "function": {"name": name}}
    return "auto"


def _content_to_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            item["text"]
            for item in content
            if isinstance(item, Mapping) and isinstance(item.get("text"), str)
        )
    return str(content)


def _usage_event(usage: Any) -> StreamEvent | None:
    if not isinstance(usage, Mapping):
        return None
    prompt = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
    completion = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
    total = int(usage.get("total_tokens") or (prompt + completion))
    return {
        "metadata": {
            "usage": {"inputTokens": prompt, "outputTokens": completion, "totalTokens": total},
            "metrics": {"latencyMs": 0},
        }
    }


def _stop_reason(finish: Any, has_tool_calls: bool) -> str:
    if has_tool_calls:
        return "tool_use"
    if isinstance(finish, str):
        return _STOP_REASONS.get(finish, "end_turn")
    return "end_turn"


def _parse_arguments(raw: Any) -> Any:
    if isinstance(raw, Mapping):
        return dict(raw)
    if not isinstance(raw, str) or not raw.strip():
        return {}
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


def _without_temperature(params: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in params.items() if k != "temperature"}


class IdemcoreModel(Model):
    """Strands ``Model`` that calls Idemcore and records signed receipts.

    Works with ``strands.Agent``, ``@tool`` functions and ``Agent.structured_output``.
    Every request is sent with ``temperature=0.0`` for greedy decoding.
    """

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL,
        *,
        api_key: str | None = None,
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = DEFAULT_TIMEOUT,
        max_tokens: int | None = None,
        stream: bool = True,
        http_client: httpx.AsyncClient | None = None,
        extra_headers: Mapping[str, str] | None = None,
        params: Mapping[str, Any] | None = None,
        **model_config: Any,
    ) -> None:
        key = api_key or os.environ.get(IDEMCORE_ENV_KEY)
        if not key:
            raise IdemcoreConfigError(
                "An Idemcore API key is required. Pass api_key=... or set IDEMCORE_API_KEY."
            )
        if not base_url:
            raise IdemcoreConfigError("base_url must be a non-empty URL.")
        model_config.pop("temperature", None)
        self.config: dict[str, Any] = {"model_id": model_id}
        if max_tokens is not None:
            self.config["max_tokens"] = max_tokens
        self.config["stream"] = bool(stream)
        if params:
            self.config["params"] = _without_temperature(params)
        self.config.update(model_config)
        self.config.pop("temperature", None)
        if isinstance(self.config.get("params"), Mapping):
            self.config["params"] = _without_temperature(self.config["params"])
        self._api_key = key
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout
        self._client = http_client
        self._owns_client = http_client is None
        self._extra_headers = dict(extra_headers or {})
        self._ledger = ReceiptLedger()

    def __repr__(self) -> str:
        model_id = self.config.get("model_id")
        return f"IdemcoreModel(model_id={model_id!r}, base_url={self._base_url!r})"

    # ------------------------------------------------------------------ config
    def update_config(self, **model_config: Any) -> None:
        """Update the model configuration. ``temperature`` is ignored (kept at 0.0)."""
        model_config.pop("temperature", None)
        if isinstance(model_config.get("params"), Mapping):
            model_config["params"] = _without_temperature(model_config["params"])
        self.config.update(model_config)

    def get_config(self) -> dict[str, Any]:
        """Return a copy of the model configuration, including the enforced temperature."""
        config = copy.deepcopy(self.config)
        config["temperature"] = DETERMINISTIC_TEMPERATURE
        return config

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
        """Close the underlying async HTTP client if this model created it."""
        if self._client is not None and self._owns_client:
            await self._client.aclose()
            self._client = None

    def _headers(self, *, stream: bool) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream" if stream else "application/json",
            "User-Agent": f"idemcore-strands/{PACKAGE_VERSION}",
        }
        headers.update(self._extra_headers)
        return headers

    def _build_payload(
        self,
        messages: Messages,
        tool_specs: list[ToolSpec] | None,
        system_prompt: str | None,
        system_prompt_content: list[SystemContentBlock] | None,
        tool_choice: ToolChoice | None,
        *,
        stream: bool,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.config.get("model_id", DEFAULT_MODEL),
            "messages": messages_to_openai(messages, system_prompt, system_prompt_content),
        }
        tools = tools_to_openai(tool_specs)
        if tools:
            payload["tools"] = tools
            choice = tool_choice_to_openai(tool_choice)
            if choice is not None:
                payload["tool_choice"] = choice
        extra = self.config.get("params")
        if isinstance(extra, Mapping):
            for key, value in extra.items():
                reserved = ("model", "messages", "stream", "tools", "tool_choice", "temperature")
                if key not in reserved and value is not None:
                    payload[key] = value
        if self.config.get("max_tokens") is not None:
            payload["max_tokens"] = self.config["max_tokens"]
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
            model=model or str(self.config.get("model_id", DEFAULT_MODEL)),
        )

    # ------------------------------------------------------------------ stream
    async def stream(
        self,
        messages: Messages,
        tool_specs: list[ToolSpec] | None = None,
        system_prompt: str | None = None,
        *,
        tool_choice: ToolChoice | None = None,
        system_prompt_content: list[SystemContentBlock] | None = None,
        invocation_state: dict[str, Any] | None = None,
        model_state: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamEvent]:
        """Converse with Idemcore and yield Strands ``StreamEvent`` dictionaries."""
        use_stream = bool(self.config.get("stream", True))
        payload = self._build_payload(
            messages,
            tool_specs,
            system_prompt,
            system_prompt_content,
            tool_choice,
            stream=use_stream,
        )
        if use_stream:
            async for event in self._stream_sse(payload):
                yield event
        else:
            for event in await self._complete_once(payload):
                yield event

    async def _complete_json(self, payload: dict[str, Any]) -> tuple[dict[str, Any], Any]:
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
        if isinstance(data.get("error"), (dict, str)):
            err = data["error"]
            message = err.get("message", "request failed") if isinstance(err, dict) else err
            raise IdemcoreAPIError(response.status_code, str(message), body=response.text)
        return data, response.headers

    async def _complete_once(self, payload: dict[str, Any]) -> list[StreamEvent]:
        data, headers = await self._complete_json(payload)
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise IdemcoreAPIError(200, "response did not contain choices")
        choice = choices[0]
        message = choice.get("message") if isinstance(choice.get("message"), dict) else {}
        self._record(
            data,
            headers,
            str(data["id"]) if data.get("id") is not None else None,
            data.get("model") if isinstance(data.get("model"), str) else None,
        )

        events: list[StreamEvent] = [{"messageStart": {"role": "assistant"}}]
        text = _content_to_text(message.get("content"))
        if text:
            events.append({"contentBlockStart": {"start": {}}})
            events.append({"contentBlockDelta": {"delta": {"text": text}}})
            events.append({"contentBlockStop": {}})
        raw_calls = message.get("tool_calls")
        calls = (
            [c for c in raw_calls if isinstance(c, Mapping)] if isinstance(raw_calls, list) else []
        )
        for index, call in enumerate(calls):
            function = call.get("function") if isinstance(call.get("function"), Mapping) else {}
            arguments = function.get("arguments")
            events.append(
                {
                    "contentBlockStart": {
                        "start": {
                            "toolUse": {
                                "name": str(function.get("name") or ""),
                                "toolUseId": str(call.get("id") or f"call_{index}"),
                            }
                        }
                    }
                }
            )
            events.append(
                {
                    "contentBlockDelta": {
                        "delta": {
                            "toolUse": {
                                "input": arguments
                                if isinstance(arguments, str)
                                else _json_text(arguments if arguments is not None else {})
                            }
                        }
                    }
                }
            )
            events.append({"contentBlockStop": {}})
        events.append(
            {"messageStop": {"stopReason": _stop_reason(choice.get("finish_reason"), bool(calls))}}
        )
        usage_event = _usage_event(data.get("usage"))
        if usage_event is not None:
            events.append(usage_event)
        return events

    async def _stream_sse(self, payload: dict[str, Any]) -> AsyncIterator[StreamEvent]:
        url = f"{self._base_url}/chat/completions"
        recorded = False
        usage: Any = None
        finish: Any = None
        text_open = False
        open_tool: int | None = None
        saw_tools = False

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
            if self._record(None, response.headers, None, None) is not None:
                recorded = True
            yield {"messageStart": {"role": "assistant"}}

            async for event in aiter_sse_events(response.aiter_lines()):
                if isinstance(event.get("error"), (dict, str)):
                    err = event["error"]
                    message = err.get("message", "stream error") if isinstance(err, dict) else err
                    raise IdemcoreAPIError(response.status_code, str(message))
                if not recorded:
                    recorded = (
                        self._record(
                            event,
                            None,
                            str(event.get("id")) if event.get("id") is not None else None,
                            event.get("model") if isinstance(event.get("model"), str) else None,
                        )
                        is not None
                    )
                if isinstance(event.get("usage"), Mapping):
                    usage = event["usage"]
                choices = event.get("choices")
                if not isinstance(choices, list) or not choices:
                    continue
                choice = choices[0] if isinstance(choices[0], dict) else {}
                if choice.get("finish_reason"):
                    finish = choice.get("finish_reason")
                delta = choice.get("delta")
                if not isinstance(delta, Mapping):
                    # Some endpoints send a full message instead of a delta in the terminal chunk.
                    delta = (
                        choice.get("message") if isinstance(choice.get("message"), Mapping) else {}
                    )

                content = delta.get("content")
                text = _content_to_text(content) if content is not None else ""
                if text:
                    if open_tool is not None:
                        yield {"contentBlockStop": {}}
                        open_tool = None
                    if not text_open:
                        yield {"contentBlockStart": {"start": {}}}
                        text_open = True
                    yield {"contentBlockDelta": {"delta": {"text": text}}}

                raw_calls = delta.get("tool_calls")
                if isinstance(raw_calls, list):
                    for position, call in enumerate(raw_calls):
                        if not isinstance(call, Mapping):
                            continue
                        index = call.get("index")
                        index = index if isinstance(index, int) else position
                        function = (
                            call.get("function")
                            if isinstance(call.get("function"), Mapping)
                            else {}
                        )
                        if open_tool != index:
                            if text_open:
                                yield {"contentBlockStop": {}}
                                text_open = False
                            if open_tool is not None:
                                yield {"contentBlockStop": {}}
                            yield {
                                "contentBlockStart": {
                                    "start": {
                                        "toolUse": {
                                            "name": str(function.get("name") or ""),
                                            "toolUseId": str(call.get("id") or f"call_{index}"),
                                        }
                                    }
                                }
                            }
                            open_tool = index
                            saw_tools = True
                        arguments = function.get("arguments")
                        if arguments:
                            yield {
                                "contentBlockDelta": {
                                    "delta": {
                                        "toolUse": {
                                            "input": arguments
                                            if isinstance(arguments, str)
                                            else _json_text(arguments)
                                        }
                                    }
                                }
                            }

        if text_open or open_tool is not None:
            yield {"contentBlockStop": {}}
        yield {"messageStop": {"stopReason": _stop_reason(finish, saw_tools)}}
        usage_event = _usage_event(usage)
        if usage_event is not None:
            yield usage_event

    # ------------------------------------------------------------------ structured output
    async def structured_output(
        self,
        output_model: type[T],
        prompt: Messages,
        system_prompt: str | None = None,
        **kwargs: Any,
    ) -> AsyncGenerator[dict[str, T | Any], None]:
        """Return an ``output_model`` instance parsed from a forced tool call or JSON text.

        The request declares one tool whose parameters are the JSON schema of
        ``output_model`` and asks the model to call it. If the model answers with JSON
        text instead, that text is parsed. The parsed instance is yielded as
        ``{"output": instance}``.
        """
        tool_name = output_model.__name__
        schema = output_model.model_json_schema()
        payload = self._build_payload(
            prompt,
            [
                {
                    "name": tool_name,
                    "description": (
                        output_model.__doc__ or f"Return a {tool_name} object."
                    ).strip(),
                    "inputSchema": schema,
                }
            ],
            system_prompt,
            None,
            {"tool": {"name": tool_name}},
            stream=False,
        )
        data, headers = await self._complete_json(payload)
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise IdemcoreAPIError(200, "response did not contain choices")
        message = choices[0].get("message") if isinstance(choices[0].get("message"), dict) else {}
        self._record(
            data,
            headers,
            str(data["id"]) if data.get("id") is not None else None,
            data.get("model") if isinstance(data.get("model"), str) else None,
        )

        candidate: Any = None
        raw_calls = message.get("tool_calls")
        if isinstance(raw_calls, list):
            for call in raw_calls:
                if isinstance(call, Mapping) and isinstance(call.get("function"), Mapping):
                    candidate = _parse_arguments(call["function"].get("arguments"))
                    break
        if candidate is None:
            text = _content_to_text(message.get("content")).strip()
            if text.startswith("```"):
                text = text.strip("`")
                if text.lower().startswith("json"):
                    text = text[4:]
                text = text.strip()
            if text:
                try:
                    candidate = json.loads(text)
                except json.JSONDecodeError as exc:
                    raise IdemcoreStructuredOutputError(
                        "structured output response was not valid JSON"
                    ) from exc
        if not isinstance(candidate, Mapping):
            raise IdemcoreStructuredOutputError("no structured output found in the response")
        try:
            parsed = output_model.model_validate(dict(candidate))
        except ValidationError as exc:
            raise IdemcoreStructuredOutputError(
                f"structured output did not match {tool_name}"
            ) from exc
        yield {"output": parsed}


__all__ = [
    "DEFAULT_BASE_URL",
    "DEFAULT_MODEL",
    "DETERMINISTIC_TEMPERATURE",
    "IDEMCORE_ENV_KEY",
    "SUPPORTED_MODELS",
    "IdemcoreAPIError",
    "IdemcoreConfigError",
    "IdemcoreError",
    "IdemcoreModel",
    "IdemcoreStructuredOutputError",
    "aiter_sse_events",
    "messages_to_openai",
    "tool_choice_to_openai",
    "tools_to_openai",
]
