# SPDX-License-Identifier: Apache-2.0
"""CrewAI BaseLLM implementation for the Idemcore OpenAI-compatible API."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from typing import Any

import httpx
from crewai import BaseLLM
from crewai.events.types.llm_events import LLMCallType
from pydantic import BaseModel, Field, field_validator, model_validator

from .errors import IdemcoreAPIError
from .receipt import ReceiptEntry, ReceiptLedger, extract_receipt_fields
from .sse import aiter_sse_json, iter_sse_json

DEFAULT_API_BASE_URL = "https://api.idemcore.net/v1"
DEFAULT_MODEL = "qwen3-30b-a3b-fp8"
LIVE_MODELS: tuple[str, ...] = (
    "qwen3-30b-a3b-fp8",
    "qwen3-coder-30b-a3b-fp8",
    "qwen3-vl-30b-a3b-fp8",
)

_DEFAULT_RAW_CONTEXT_WINDOW = 32768
MODEL_CONTEXT_WINDOWS: dict[str, int] = {
    "qwen3-30b-a3b-fp8": 131072,
    "qwen3-coder-30b-a3b-fp8": 131072,
    "qwen3-vl-30b-a3b-fp8": 131072,
}
_CONTEXT_USAGE_RATIO = 0.85


def _normalize_messages(messages: str | list[Any]) -> list[dict[str, Any]]:
    if isinstance(messages, str):
        return [{"role": "user", "content": messages}]
    normalized: list[dict[str, Any]] = []
    for msg in messages:
        if isinstance(msg, Mapping):
            normalized.append(dict(msg))
        else:
            normalized.append({"role": "user", "content": str(msg)})
    return normalized


def _parse_error_body(response: httpx.Response) -> tuple[str, Any]:
    try:
        body: Any = response.json()
    except Exception:
        body = response.text
    if isinstance(body, Mapping):
        err = body.get("error")
        if isinstance(err, Mapping) and isinstance(err.get("message"), str):
            return err["message"], body
        if isinstance(body.get("message"), str):
            return body["message"], body
    return f"Idemcore API returned HTTP {response.status_code}.", body


def _parse_tool_arguments(raw_args: Any) -> dict[str, Any]:
    if isinstance(raw_args, Mapping):
        return dict(raw_args)
    if isinstance(raw_args, str):
        text = raw_args.strip()
        if not text:
            return {}
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            raise IdemcoreAPIError(f"Malformed JSON in tool call arguments: {exc}") from exc
        if not isinstance(parsed, dict):
            raise IdemcoreAPIError("Expected a JSON object for tool call arguments.")
        return parsed
    return {}


def _merge_receipt_fields(target: dict[str, Any], incoming: Mapping[str, Any]) -> None:
    for key, value in incoming.items():
        if value is not None:
            target[key] = value


def _accumulate_stream_tool_calls(
    acc: dict[int, dict[str, Any]],
    delta_tool_calls: list[Any],
) -> None:
    for item in delta_tool_calls:
        if not isinstance(item, Mapping):
            continue
        idx = int(item.get("index", 0))
        slot = acc.setdefault(
            idx,
            {
                "id": "",
                "type": "function",
                "function": {"name": "", "arguments": ""},
            },
        )
        if isinstance(item.get("id"), str) and item["id"]:
            slot["id"] = item["id"]
        if isinstance(item.get("type"), str) and item["type"]:
            slot["type"] = item["type"]
        fn = item.get("function")
        if isinstance(fn, Mapping):
            if isinstance(fn.get("name"), str) and fn["name"]:
                slot["function"]["name"] += fn["name"]
            if isinstance(fn.get("arguments"), str) and fn["arguments"]:
                slot["function"]["arguments"] += fn["arguments"]


class IdemcoreLLM(BaseLLM):
    """CrewAI BaseLLM wrapper for the Idemcore OpenAI-compatible API.

    Enforces temperature=0.0 and records signed Idemcore receipts for every
    turn in a thread-safe ReceiptLedger.
    """

    model: str = DEFAULT_MODEL
    api_key: str | None = None
    base_url: str = DEFAULT_API_BASE_URL
    temperature: float | None = 0.0
    provider: str = "idemcore"
    timeout: float = 60.0
    extra_headers: dict[str, str] = Field(default_factory=dict)
    receipt_ledger: ReceiptLedger = Field(default_factory=ReceiptLedger, exclude=True)
    http_client: httpx.Client | None = Field(default=None, exclude=True)
    async_http_client: httpx.AsyncClient | None = Field(default=None, exclude=True)

    @model_validator(mode="before")
    @classmethod
    def _validate_init_fields(cls, data: Any) -> Any:
        if isinstance(data, Mapping):
            merged = dict(data)
            if "model" not in merged or merged["model"] is None:
                merged["model"] = DEFAULT_MODEL
            merged.setdefault("provider", "idemcore")
            merged.setdefault("base_url", DEFAULT_API_BASE_URL)
            return super()._validate_init_fields(merged)
        return super()._validate_init_fields(data)

    @field_validator("temperature", mode="before")
    @classmethod
    def _enforce_zero_temperature(cls, value: Any) -> float:
        if value is None:
            return 0.0
        numeric = float(value)
        if numeric != 0.0:
            raise ValueError("IdemcoreLLM requires temperature=0.0.")
        return 0.0

    @property
    def last_receipt(self) -> dict[str, Any] | None:
        """Return a shallow copy of the most recently captured receipt dict."""
        return self.receipt_ledger.last_receipt

    @property
    def last_receipt_entry(self) -> ReceiptEntry | None:
        """Return the most recently recorded turn receipt entry."""
        return self.receipt_ledger.last_entry

    @property
    def receipts(self) -> list[dict[str, Any]]:
        """Return shallow copies of all captured receipt dicts."""
        return self.receipt_ledger.receipts

    @property
    def receipt_entries(self) -> list[ReceiptEntry]:
        """Return a snapshot list of all recorded turn entries."""
        return self.receipt_ledger.entries

    def clear_receipts(self) -> None:
        """Clear all recorded receipt entries from the ledger."""
        self.receipt_ledger.clear()

    def supports_function_calling(self) -> bool:
        """Return True because Idemcore chat completions support tool calling."""
        return True

    def supports_stop_words(self) -> bool:
        """Return True because Idemcore chat completions support stop sequences."""
        return True

    def get_context_window_size(self) -> int:
        """Return the usable context window size for the configured model."""
        if self.context_window_size is not None:
            return super().get_context_window_size()
        raw_window = MODEL_CONTEXT_WINDOWS.get(self.model, _DEFAULT_RAW_CONTEXT_WINDOW)
        return int(raw_window * _CONTEXT_USAGE_RATIO)

    def _resolve_api_key(self) -> str:
        key = self.api_key or os.environ.get("IDEMCORE_API_KEY")
        if not key or not key.strip():
            raise IdemcoreAPIError(
                "Missing Idemcore API key. Pass api_key or set IDEMCORE_API_KEY."
            )
        return key.strip()

    def _build_url(self) -> str:
        return f"{self.base_url.rstrip('/')}/chat/completions"

    def _build_headers(self) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self._resolve_api_key()}",
            "Content-Type": "application/json",
        }
        headers.update(self.extra_headers)
        return headers

    def _build_payload(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        response_model: type[BaseModel] | None = None,
        stream: bool = False,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.0,
        }
        if self.max_tokens is not None:
            payload["max_tokens"] = int(self.max_tokens)
        if self.top_p is not None:
            payload["top_p"] = self.top_p
        if self.seed is not None:
            payload["seed"] = self.seed
        if self.stop:
            payload["stop"] = list(self.stop)
        if tools:
            payload["tools"] = tools
        if response_model is not None and issubclass(response_model, BaseModel):
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": response_model.__name__,
                    "schema": response_model.model_json_schema(),
                },
            }
        if stream:
            payload["stream"] = True
            payload["stream_options"] = {"include_usage": True}
        if self.additional_params:
            for k, v in self.additional_params.items():
                if k != "temperature":
                    payload[k] = v
        return payload

    def _finalize_text(
        self,
        content: str,
        *,
        response_model: type[BaseModel] | None,
    ) -> str | BaseModel:
        text = self._apply_stop_words(content) if self.stop else content
        if response_model is not None:
            return self._validate_structured_output(text, response_model)
        return text

    def _execute_tool_calls_sync(
        self,
        tool_calls: list[dict[str, Any]],
        *,
        available_functions: dict[str, Any] | None,
        from_task: Any,
        from_agent: Any,
        messages: list[dict[str, Any]],
        usage: dict[str, Any] | None,
        finish_reason: str | None,
        response_id: str,
    ) -> Any:
        if not available_functions:
            self._emit_call_completed_event(
                response=tool_calls,
                call_type=LLMCallType.TOOL_CALL,
                from_task=from_task,
                from_agent=from_agent,
                messages=messages,
                usage=usage,
                finish_reason=finish_reason,
                response_id=response_id,
            )
            return tool_calls

        last_result: Any = None
        for tc in tool_calls:
            fn = tc.get("function") if isinstance(tc, Mapping) else None
            if not isinstance(fn, Mapping):
                continue
            fn_name = str(fn.get("name") or "")
            fn_args = _parse_tool_arguments(fn.get("arguments"))
            result = self._handle_tool_execution(
                function_name=fn_name,
                function_args=fn_args,
                available_functions=available_functions,
                from_task=from_task,
                from_agent=from_agent,
            )
            if result is not None:
                last_result = result

        self._emit_call_completed_event(
            response=last_result,
            call_type=LLMCallType.TOOL_CALL,
            from_task=from_task,
            from_agent=from_agent,
            messages=messages,
            usage=usage,
            finish_reason=finish_reason,
            response_id=response_id,
        )
        return last_result

    async def _execute_tool_calls_async(
        self,
        tool_calls: list[dict[str, Any]],
        *,
        available_functions: dict[str, Any] | None,
        from_task: Any,
        from_agent: Any,
        messages: list[dict[str, Any]],
        usage: dict[str, Any] | None,
        finish_reason: str | None,
        response_id: str,
    ) -> Any:
        if not available_functions:
            self._emit_call_completed_event(
                response=tool_calls,
                call_type=LLMCallType.TOOL_CALL,
                from_task=from_task,
                from_agent=from_agent,
                messages=messages,
                usage=usage,
                finish_reason=finish_reason,
                response_id=response_id,
            )
            return tool_calls

        last_result: Any = None
        for tc in tool_calls:
            fn = tc.get("function") if isinstance(tc, Mapping) else None
            if not isinstance(fn, Mapping):
                continue
            fn_name = str(fn.get("name") or "")
            fn_args = _parse_tool_arguments(fn.get("arguments"))
            result = await self._ahandle_tool_execution(
                function_name=fn_name,
                function_args=fn_args,
                available_functions=available_functions,
                from_task=from_task,
                from_agent=from_agent,
            )
            if result is not None:
                last_result = result

        self._emit_call_completed_event(
            response=last_result,
            call_type=LLMCallType.TOOL_CALL,
            from_task=from_task,
            from_agent=from_agent,
            messages=messages,
            usage=usage,
            finish_reason=finish_reason,
            response_id=response_id,
        )
        return last_result

    def _call_sync_stream(
        self,
        client: httpx.Client,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
        *,
        messages: list[dict[str, Any]],
        available_functions: dict[str, Any] | None,
        from_task: Any,
        from_agent: Any,
        response_model: type[BaseModel] | None,
    ) -> str | Any:
        content_parts: list[str] = []
        tool_call_acc: dict[int, dict[str, Any]] = {}
        receipt_fields: dict[str, Any] = {}
        usage: dict[str, Any] | None = None
        response_id = ""
        response_model_name = self.model
        finish_reason: str | None = None

        with client.stream("POST", url, headers=headers, json=payload) as response:
            if response.status_code >= 400:
                response.read()
                msg, body = _parse_error_body(response)
                raise IdemcoreAPIError(msg, status_code=response.status_code, response_body=body)

            _merge_receipt_fields(receipt_fields, extract_receipt_fields({}, response.headers))

            for chunk in iter_sse_json(response.iter_lines()):
                if isinstance(chunk.get("id"), str) and chunk["id"]:
                    response_id = chunk["id"]
                if isinstance(chunk.get("model"), str) and chunk["model"]:
                    response_model_name = chunk["model"]
                if isinstance(chunk.get("usage"), Mapping):
                    usage = dict(chunk["usage"])

                _merge_receipt_fields(
                    receipt_fields, extract_receipt_fields(chunk, response.headers)
                )

                choices = chunk.get("choices")
                if not isinstance(choices, list) or not choices:
                    continue
                choice = choices[0]
                if not isinstance(choice, Mapping):
                    continue
                if isinstance(choice.get("finish_reason"), str):
                    finish_reason = choice["finish_reason"]
                delta = choice.get("delta")
                if not isinstance(delta, Mapping):
                    continue
                delta_text = delta.get("content")
                if isinstance(delta_text, str) and delta_text:
                    content_parts.append(delta_text)
                    self._emit_stream_chunk_event(
                        chunk=delta_text,
                        from_task=from_task,
                        from_agent=from_agent,
                        call_type=LLMCallType.LLM_CALL,
                        response_id=response_id or None,
                    )
                delta_tools = delta.get("tool_calls")
                if isinstance(delta_tools, list) and delta_tools:
                    _accumulate_stream_tool_calls(tool_call_acc, delta_tools)

        self.receipt_ledger.record(
            model=response_model_name,
            response_id=response_id,
            fields=receipt_fields,
        )
        if usage:
            self._track_token_usage_internal(usage)

        if tool_call_acc:
            ordered_tools = [tool_call_acc[i] for i in sorted(tool_call_acc)]
            return self._execute_tool_calls_sync(
                ordered_tools,
                available_functions=available_functions,
                from_task=from_task,
                from_agent=from_agent,
                messages=messages,
                usage=usage,
                finish_reason=finish_reason,
                response_id=response_id,
            )

        result = self._finalize_text("".join(content_parts), response_model=response_model)
        self._emit_call_completed_event(
            response=result,
            call_type=LLMCallType.LLM_CALL,
            from_task=from_task,
            from_agent=from_agent,
            messages=messages,
            usage=usage,
            finish_reason=finish_reason,
            response_id=response_id,
        )
        return result

    async def _call_async_stream(
        self,
        client: httpx.AsyncClient,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
        *,
        messages: list[dict[str, Any]],
        available_functions: dict[str, Any] | None,
        from_task: Any,
        from_agent: Any,
        response_model: type[BaseModel] | None,
    ) -> str | Any:
        content_parts: list[str] = []
        tool_call_acc: dict[int, dict[str, Any]] = {}
        receipt_fields: dict[str, Any] = {}
        usage: dict[str, Any] | None = None
        response_id = ""
        response_model_name = self.model
        finish_reason: str | None = None

        async with client.stream("POST", url, headers=headers, json=payload) as response:
            if response.status_code >= 400:
                await response.aread()
                msg, body = _parse_error_body(response)
                raise IdemcoreAPIError(msg, status_code=response.status_code, response_body=body)

            _merge_receipt_fields(receipt_fields, extract_receipt_fields({}, response.headers))

            async for chunk in aiter_sse_json(response.aiter_lines()):
                if isinstance(chunk.get("id"), str) and chunk["id"]:
                    response_id = chunk["id"]
                if isinstance(chunk.get("model"), str) and chunk["model"]:
                    response_model_name = chunk["model"]
                if isinstance(chunk.get("usage"), Mapping):
                    usage = dict(chunk["usage"])

                _merge_receipt_fields(
                    receipt_fields, extract_receipt_fields(chunk, response.headers)
                )

                choices = chunk.get("choices")
                if not isinstance(choices, list) or not choices:
                    continue
                choice = choices[0]
                if not isinstance(choice, Mapping):
                    continue
                if isinstance(choice.get("finish_reason"), str):
                    finish_reason = choice["finish_reason"]
                delta = choice.get("delta")
                if not isinstance(delta, Mapping):
                    continue
                delta_text = delta.get("content")
                if isinstance(delta_text, str) and delta_text:
                    content_parts.append(delta_text)
                    self._emit_stream_chunk_event(
                        chunk=delta_text,
                        from_task=from_task,
                        from_agent=from_agent,
                        call_type=LLMCallType.LLM_CALL,
                        response_id=response_id or None,
                    )
                delta_tools = delta.get("tool_calls")
                if isinstance(delta_tools, list) and delta_tools:
                    _accumulate_stream_tool_calls(tool_call_acc, delta_tools)

        self.receipt_ledger.record(
            model=response_model_name,
            response_id=response_id,
            fields=receipt_fields,
        )
        if usage:
            self._track_token_usage_internal(usage)

        if tool_call_acc:
            ordered_tools = [tool_call_acc[i] for i in sorted(tool_call_acc)]
            return await self._execute_tool_calls_async(
                ordered_tools,
                available_functions=available_functions,
                from_task=from_task,
                from_agent=from_agent,
                messages=messages,
                usage=usage,
                finish_reason=finish_reason,
                response_id=response_id,
            )

        result = self._finalize_text("".join(content_parts), response_model=response_model)
        self._emit_call_completed_event(
            response=result,
            call_type=LLMCallType.LLM_CALL,
            from_task=from_task,
            from_agent=from_agent,
            messages=messages,
            usage=usage,
            finish_reason=finish_reason,
            response_id=response_id,
        )
        return result

    def _parse_completion_payload(
        self,
        data: Any,
        headers: Mapping[str, str],
    ) -> tuple[str, list[dict[str, Any]], dict[str, Any] | None, str | None, str]:
        if not isinstance(data, Mapping):
            raise IdemcoreAPIError("Expected a JSON object from Idemcore API.")
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], Mapping):
            raise IdemcoreAPIError("Idemcore API response did not contain any choices.")

        choice = choices[0]
        message = choice.get("message")
        if not isinstance(message, Mapping):
            raise IdemcoreAPIError("Idemcore API choice did not contain a message object.")

        response_id = str(data.get("id") or "")
        response_model_name = str(data.get("model") or self.model)
        finish_reason = (
            str(choice["finish_reason"]) if isinstance(choice.get("finish_reason"), str) else None
        )
        usage = dict(data["usage"]) if isinstance(data.get("usage"), Mapping) else None

        fields = extract_receipt_fields(data, headers)
        self.receipt_ledger.record(
            model=response_model_name,
            response_id=response_id,
            fields=fields,
        )
        if usage:
            self._track_token_usage_internal(usage)

        raw_tool_calls = message.get("tool_calls")
        tool_calls = (
            [dict(tc) for tc in raw_tool_calls if isinstance(tc, Mapping)]
            if isinstance(raw_tool_calls, list)
            else []
        )
        content = message.get("content")
        text = content if isinstance(content, str) else ""
        return text, tool_calls, usage, finish_reason, response_id

    def call(
        self,
        messages: str | list[Any],
        tools: list[dict[str, Any]] | None = None,
        callbacks: list[Any] | None = None,
        available_functions: dict[str, Any] | None = None,
        from_task: Any = None,
        from_agent: Any = None,
        response_model: type[BaseModel] | None = None,
    ) -> str | Any:
        """Send a synchronous chat completion request to Idemcore."""
        formatted = _normalize_messages(messages)
        use_stream = bool(self.stream)
        self._emit_call_started_event(
            messages=formatted,
            tools=tools,
            callbacks=callbacks,
            available_functions=available_functions,
            from_task=from_task,
            from_agent=from_agent,
            temperature=0.0,
            top_p=self.top_p,
            max_tokens=self.max_tokens,
            stream=use_stream,
            seed=self.seed,
            stop_sequences=list(self.stop) if self.stop else None,
        )

        url = self._build_url()
        try:
            headers = self._build_headers()
            payload = self._build_payload(
                formatted,
                tools=tools,
                response_model=response_model,
                stream=use_stream,
            )
            owned_client = self.http_client is None
            client = self.http_client or httpx.Client(timeout=self.timeout)
            try:
                if use_stream:
                    return self._call_sync_stream(
                        client,
                        url,
                        headers,
                        payload,
                        messages=formatted,
                        available_functions=available_functions,
                        from_task=from_task,
                        from_agent=from_agent,
                        response_model=response_model,
                    )

                response = client.post(url, headers=headers, json=payload)
                if response.status_code >= 400:
                    msg, body = _parse_error_body(response)
                    raise IdemcoreAPIError(
                        msg, status_code=response.status_code, response_body=body
                    )
                try:
                    data = response.json()
                except Exception as exc:
                    raise IdemcoreAPIError(
                        f"Invalid JSON in Idemcore API response: {exc}",
                        status_code=response.status_code,
                    ) from exc

                text, tool_calls, usage, finish_reason, response_id = (
                    self._parse_completion_payload(data, response.headers)
                )
                if tool_calls:
                    return self._execute_tool_calls_sync(
                        tool_calls,
                        available_functions=available_functions,
                        from_task=from_task,
                        from_agent=from_agent,
                        messages=formatted,
                        usage=usage,
                        finish_reason=finish_reason,
                        response_id=response_id,
                    )

                result = self._finalize_text(text, response_model=response_model)
                self._emit_call_completed_event(
                    response=result,
                    call_type=LLMCallType.LLM_CALL,
                    from_task=from_task,
                    from_agent=from_agent,
                    messages=formatted,
                    usage=usage,
                    finish_reason=finish_reason,
                    response_id=response_id,
                )
                return result
            finally:
                if owned_client:
                    client.close()
        except IdemcoreAPIError as exc:
            self._emit_call_failed_event(error=str(exc), from_task=from_task, from_agent=from_agent)
            raise
        except httpx.HTTPError as exc:
            self._emit_call_failed_event(error=str(exc), from_task=from_task, from_agent=from_agent)
            raise IdemcoreAPIError(f"HTTP transport error calling Idemcore: {exc}") from exc

    async def acall(
        self,
        messages: str | list[Any],
        tools: list[dict[str, Any]] | None = None,
        callbacks: list[Any] | None = None,
        available_functions: dict[str, Any] | None = None,
        from_task: Any = None,
        from_agent: Any = None,
        response_model: type[BaseModel] | None = None,
    ) -> str | Any:
        """Send an asynchronous chat completion request to Idemcore."""
        formatted = _normalize_messages(messages)
        use_stream = bool(self.stream)
        self._emit_call_started_event(
            messages=formatted,
            tools=tools,
            callbacks=callbacks,
            available_functions=available_functions,
            from_task=from_task,
            from_agent=from_agent,
            temperature=0.0,
            top_p=self.top_p,
            max_tokens=self.max_tokens,
            stream=use_stream,
            seed=self.seed,
            stop_sequences=list(self.stop) if self.stop else None,
        )

        url = self._build_url()
        try:
            headers = self._build_headers()
            payload = self._build_payload(
                formatted,
                tools=tools,
                response_model=response_model,
                stream=use_stream,
            )
            owned_client = self.async_http_client is None
            client = self.async_http_client or httpx.AsyncClient(timeout=self.timeout)
            try:
                if use_stream:
                    return await self._call_async_stream(
                        client,
                        url,
                        headers,
                        payload,
                        messages=formatted,
                        available_functions=available_functions,
                        from_task=from_task,
                        from_agent=from_agent,
                        response_model=response_model,
                    )

                response = await client.post(url, headers=headers, json=payload)
                if response.status_code >= 400:
                    msg, body = _parse_error_body(response)
                    raise IdemcoreAPIError(
                        msg, status_code=response.status_code, response_body=body
                    )
                try:
                    data = response.json()
                except Exception as exc:
                    raise IdemcoreAPIError(
                        f"Invalid JSON in Idemcore API response: {exc}",
                        status_code=response.status_code,
                    ) from exc

                text, tool_calls, usage, finish_reason, response_id = (
                    self._parse_completion_payload(data, response.headers)
                )
                if tool_calls:
                    return await self._execute_tool_calls_async(
                        tool_calls,
                        available_functions=available_functions,
                        from_task=from_task,
                        from_agent=from_agent,
                        messages=formatted,
                        usage=usage,
                        finish_reason=finish_reason,
                        response_id=response_id,
                    )

                result = self._finalize_text(text, response_model=response_model)
                self._emit_call_completed_event(
                    response=result,
                    call_type=LLMCallType.LLM_CALL,
                    from_task=from_task,
                    from_agent=from_agent,
                    messages=formatted,
                    usage=usage,
                    finish_reason=finish_reason,
                    response_id=response_id,
                )
                return result
            finally:
                if owned_client:
                    await client.aclose()
        except IdemcoreAPIError as exc:
            self._emit_call_failed_event(error=str(exc), from_task=from_task, from_agent=from_agent)
            raise
        except httpx.HTTPError as exc:
            self._emit_call_failed_event(error=str(exc), from_task=from_task, from_agent=from_agent)
            raise IdemcoreAPIError(f"HTTP transport error calling Idemcore: {exc}") from exc
