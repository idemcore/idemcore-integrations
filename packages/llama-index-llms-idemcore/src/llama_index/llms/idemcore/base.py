"""LlamaIndex LLM backed by the public Idemcore Python SDK."""
from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Union

from idemcore import AsyncIdemcore, ChatResult, Idemcore, InvalidRequestError
from llama_index.core.base.llms.types import (
    ChatMessage,
    ChatResponse,
    ChatResponseAsyncGen,
    ChatResponseGen,
    CompletionResponse,
    CompletionResponseAsyncGen,
    CompletionResponseGen,
    LLMMetadata,
    MessageRole,
)
from llama_index.core.llms.callbacks import llm_chat_callback, llm_completion_callback
from llama_index.core.llms.function_calling import FunctionCallingLLM
from llama_index.core.llms.llm import ToolSelection
from pydantic import Field, PrivateAttr

from .convert import messages_to_idemcore, needs_tool_transport
from .receipt import receipt_payload
from .tools import ToolChatResult, parse_arguments, tool_chat, tool_chat_stream

if TYPE_CHECKING:  # pragma: no cover
    from llama_index.core.tools.types import BaseTool

_BLOCKED_SAMPLING = {
    "top_p": lambda v: v is not None and v != 1,
    "topP": lambda v: v is not None and v != 1,
    "top_k": lambda v: v is not None,
    "topK": lambda v: v is not None,
    "presence_penalty": lambda v: v not in (None, 0, 0.0),
    "presencePenalty": lambda v: v not in (None, 0, 0.0),
    "frequency_penalty": lambda v: v not in (None, 0, 0.0),
    "frequencyPenalty": lambda v: v not in (None, 0, 0.0),
    "seed": lambda v: v is not None,
    "n": lambda v: v is not None and v != 1,
}


def _chat_kwargs(
    *,
    model: Optional[str],
    max_tokens: Optional[int],
    privacy: Optional[str],
    temperature: Optional[float],
    kwargs: Dict[str, Any],
) -> Dict[str, Any]:
    kwargs = dict(kwargs)
    temperature = kwargs.pop("temperature", temperature)
    if temperature not in (None, 0, 0.0):
        raise InvalidRequestError(
            "Idemcore uses greedy decoding: temperature is fixed at 0.",
            type="invalid_request_error",
        )
    for key, is_blocked in _BLOCKED_SAMPLING.items():
        if key in kwargs and is_blocked(kwargs[key]):
            raise InvalidRequestError(
                f"Idemcore does not accept the sampling parameter {key!r}. "
                "Decoding is greedy and temperature is fixed at 0.",
                type="invalid_request_error",
            )
        kwargs.pop(key, None)
    tools = kwargs.pop("tools", None)
    tool_choice = kwargs.pop("tool_choice", None)
    for legacy in ("functions", "function_call"):
        if kwargs.get(legacy):
            raise InvalidRequestError(
                "Use tools/tool_choice (chat_with_tools) instead of the legacy functions API.",
                type="invalid_request_error",
            )
        kwargs.pop(legacy, None)
    if kwargs.get("stop"):
        raise InvalidRequestError(
            "Idemcore does not support stop sequences; they would not be "
            "reflected in the signed receipt.",
            type="invalid_request_error",
        )
    kwargs.pop("stop", None)
    model = kwargs.pop("model", model)
    max_tokens = kwargs.pop("max_tokens", None) or kwargs.pop("max_output_tokens", max_tokens)
    kwargs.pop("max_output_tokens", None)
    privacy = kwargs.pop("privacy", privacy)
    kwargs.pop("formatted", None)  # LlamaIndex complete() flag, not an API field
    if kwargs:
        unexpected = ", ".join(sorted(kwargs))
        raise InvalidRequestError(
            f"Unsupported Idemcore chat argument(s): {unexpected}.",
            type="invalid_request_error",
        )
    out: Dict[str, Any] = {}
    if model is not None:
        out["model"] = model
    if max_tokens is not None:
        out["max_tokens"] = max_tokens
    if privacy is not None:
        out["privacy"] = privacy
    if temperature is not None:
        out["temperature"] = temperature
    if tools:
        out["tools"] = list(tools)
    if tool_choice is not None:
        out["tool_choice"] = tool_choice
    return out


def _chat_response(result: ChatResult, tool_result: Optional[ToolChatResult] = None) -> ChatResponse:
    payload = receipt_payload(result, tool_result)
    extra: Dict[str, Any] = {"idemcore": payload}
    if tool_result is not None and tool_result.tool_calls:
        extra["tool_calls"] = tool_result.tool_calls
    return ChatResponse(
        message=ChatMessage(
            role=MessageRole.ASSISTANT,
            content=result.text,
            additional_kwargs=extra,
        ),
        raw=result.raw or payload,
        additional_kwargs=payload,
    )


def _completion_response(result: ChatResult) -> CompletionResponse:
    payload = receipt_payload(result)
    return CompletionResponse(
        text=result.text,
        raw=result.raw or payload,
        additional_kwargs=payload,
    )


class IdemcoreLLM(FunctionCallingLLM):
    """LlamaIndex LLM that calls Idemcore and attaches a signed receipt.

    The receipt is stored on ``ChatResponse.additional_kwargs`` and on
    ``ChatMessage.additional_kwargs["idemcore"]``. Decoding is greedy:
    ``temperature`` must be omitted or 0.

    Tool calling follows the OpenAI format: use ``chat_with_tools`` /
    ``predict_and_call`` or a LlamaIndex agent. Tool calls are returned on
    ``ChatMessage.additional_kwargs["tool_calls"]``.
    """

    model: Optional[str] = Field(
        default=None,
        description="Idemcore model id. If omitted, the API default is used.",
    )
    api_key: Optional[str] = Field(
        default=None,
        description="API key. Defaults to the IDEMCORE_API_KEY environment variable.",
    )
    base_url: Optional[str] = Field(
        default=None,
        description="API base URL. Defaults to IDEMCORE_BASE_URL or https://api.idemcore.net.",
    )
    max_tokens: Optional[int] = Field(
        default=None,
        description="Maximum completion tokens (1–2048, per the public SDK).",
    )
    privacy: Optional[str] = Field(
        default=None,
        description="Receipt privacy: 'hash_only' (default) or 'full'.",
    )
    timeout: float = Field(default=120.0, description="Request timeout in seconds.")
    temperature: Optional[float] = Field(
        default=None,
        description="Must be omitted or 0. Idemcore decoding is greedy.",
    )
    context_window: int = Field(
        default=8192,
        description="Hint only; the public API does not advertise a context window.",
    )

    _sync_client: Optional[Idemcore] = PrivateAttr(default=None)
    _async_client: Optional[AsyncIdemcore] = PrivateAttr(default=None)

    @classmethod
    def class_name(cls) -> str:
        return "idemcore_llm"

    @property
    def metadata(self) -> LLMMetadata:
        return LLMMetadata(
            context_window=self.context_window,
            num_output=self.max_tokens or 2048,
            is_chat_model=True,
            is_function_calling_model=True,
            model_name=self.model or "idemcore",
            system_role=MessageRole.SYSTEM,
        )

    def _get_sync(self) -> Idemcore:
        if self._sync_client is None:
            self._sync_client = Idemcore(
                api_key=self.api_key, base_url=self.base_url, timeout=self.timeout
            )
        return self._sync_client

    def _get_async(self) -> AsyncIdemcore:
        if self._async_client is None:
            self._async_client = AsyncIdemcore(
                api_key=self.api_key, base_url=self.base_url, timeout=self.timeout
            )
        return self._async_client

    def _kwargs(self, **kwargs: Any) -> Dict[str, Any]:
        return _chat_kwargs(
            model=self.model,
            max_tokens=self.max_tokens,
            privacy=self.privacy,
            temperature=self.temperature,
            kwargs=kwargs,
        )

    # ------------------------------------------------------------ tool calling
    def _prepare_chat_with_tools(
        self,
        tools: Sequence["BaseTool"],
        user_msg: Optional[Union[str, ChatMessage]] = None,
        chat_history: Optional[List[ChatMessage]] = None,
        verbose: bool = False,
        allow_parallel_tool_calls: bool = False,
        tool_required: bool = False,
        tool_choice: Optional[Union[str, dict]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        tool_specs = [t.metadata.to_openai_tool(skip_length_check=True) for t in tools]
        messages = list(chat_history or [])
        if isinstance(user_msg, str):
            user_msg = ChatMessage(role=MessageRole.USER, content=user_msg)
        if user_msg is not None:
            messages.append(user_msg)
        if tool_choice is None and tool_specs:
            tool_choice = "required" if tool_required else "auto"
        out: Dict[str, Any] = {"messages": messages, **kwargs}
        if tool_specs:
            out["tools"] = tool_specs
            out["tool_choice"] = tool_choice
        return out

    def _validate_chat_with_tools_response(
        self,
        response: ChatResponse,
        tools: Sequence["BaseTool"],
        allow_parallel_tool_calls: bool = False,
        **kwargs: Any,
    ) -> ChatResponse:
        calls = response.message.additional_kwargs.get("tool_calls") or []
        if not allow_parallel_tool_calls and len(calls) > 1:
            response.message.additional_kwargs["tool_calls"] = calls[:1]
        return response

    def get_tool_calls_from_response(
        self,
        response: ChatResponse,
        error_on_no_tool_call: bool = True,
        **kwargs: Any,
    ) -> List[ToolSelection]:
        calls = response.message.additional_kwargs.get("tool_calls") or []
        if not calls:
            if error_on_no_tool_call:
                raise ValueError(f"Expected at least one tool call, but got {len(calls)} tool calls.")
            return []
        out: List[ToolSelection] = []
        for c in calls:
            fn = c.get("function") or {}
            try:
                args = parse_arguments(fn.get("arguments"))
            except ValueError:
                args = {}
            out.append(ToolSelection(tool_id=c.get("id") or "", tool_name=fn.get("name") or "", tool_kwargs=args))
        return out

    def _tool_client(self, async_mode: bool = False) -> Any:
        if async_mode:
            client = self._get_async()
            return getattr(client, "_sync", client)
        return self._get_sync()

    @staticmethod
    def _use_tools(kw: Dict[str, Any], msgs: List[dict]) -> bool:
        return bool(kw.get("tools")) or "tool_choice" in kw or needs_tool_transport(msgs)

    @staticmethod
    def _stream_responses(ts: Any) -> Any:
        """Turn tool-stream events into cumulative ChatResponses."""
        text = ""
        calls: Dict[int, Dict[str, Any]] = {}
        for kind, value in ts:
            if kind == "text":
                text += value
                delta = value
            else:
                slot = calls.setdefault(value["index"], {"id": None, "type": "function",
                                                         "function": {"name": "", "arguments": ""}})
                if value.get("id"):
                    slot["id"] = value["id"]
                if value.get("name"):
                    slot["function"]["name"] += value["name"]
                slot["function"]["arguments"] += value.get("arguments") or ""
                delta = ""
            extra = {"tool_calls": [dict(calls[i]) for i in sorted(calls)]} if calls else {}
            yield ChatResponse(
                message=ChatMessage(role=MessageRole.ASSISTANT, content=text, additional_kwargs=extra),
                delta=delta,
            )

    # ------------------------------------------------------------------- chat
    @llm_chat_callback()
    def chat(self, messages: Sequence[ChatMessage], **kwargs: Any) -> ChatResponse:
        msgs = messages_to_idemcore(messages)
        kw = self._kwargs(**kwargs)
        if self._use_tools(kw, msgs):
            tr = tool_chat(self._tool_client(), msgs, **kw)
            return _chat_response(tr.result, tr)
        return _chat_response(self._get_sync().chat(msgs, **kw))

    @llm_chat_callback()
    async def achat(self, messages: Sequence[ChatMessage], **kwargs: Any) -> ChatResponse:
        msgs = messages_to_idemcore(messages)
        kw = self._kwargs(**kwargs)
        if self._use_tools(kw, msgs):
            tr = await asyncio.to_thread(tool_chat, self._tool_client(True), msgs, **kw)
            return _chat_response(tr.result, tr)
        return _chat_response(await self._get_async().chat(msgs, **kw))

    @llm_chat_callback()
    def stream_chat(self, messages: Sequence[ChatMessage], **kwargs: Any) -> ChatResponseGen:
        msgs = messages_to_idemcore(messages)
        kw = self._kwargs(**kwargs)
        if self._use_tools(kw, msgs):
            ts = tool_chat_stream(self._tool_client(), msgs, **kw)
            yield from self._stream_responses(ts)
            assert ts.result is not None
            final = _chat_response(ts.result.result, ts.result)
            final.delta = ""
            yield final
            return
        stream = self._get_sync().chat_stream(msgs, **kw)
        text = ""
        for chunk in stream:
            if not chunk.delta:
                continue
            text += chunk.delta
            yield ChatResponse(
                message=ChatMessage(role=MessageRole.ASSISTANT, content=text),
                delta=chunk.delta,
                raw=chunk.raw,
            )
        result = stream.result
        if result is None:
            raise RuntimeError("Idemcore stream ended without a signed receipt.")
        final = _chat_response(result)
        final.delta = ""
        yield final

    @llm_chat_callback()
    async def astream_chat(self, messages: Sequence[ChatMessage], **kwargs: Any) -> ChatResponseAsyncGen:
        msgs = messages_to_idemcore(messages)
        kw = self._kwargs(**kwargs)
        if self._use_tools(kw, msgs):
            ts = await asyncio.to_thread(tool_chat_stream, self._tool_client(True), msgs, **kw)

            async def tool_gen() -> ChatResponseAsyncGen:
                it = self._stream_responses(ts)
                end = object()
                while True:
                    item = await asyncio.to_thread(next, it, end)
                    if item is end:
                        break
                    yield item  # type: ignore[misc]
                assert ts.result is not None
                final = _chat_response(ts.result.result, ts.result)
                final.delta = ""
                yield final

            return tool_gen()

        stream = await self._get_async().chat_stream(msgs, **kw)

        async def gen() -> ChatResponseAsyncGen:
            text = ""
            async for chunk in stream:
                if not chunk.delta:
                    continue
                text += chunk.delta
                yield ChatResponse(
                    message=ChatMessage(role=MessageRole.ASSISTANT, content=text),
                    delta=chunk.delta,
                    raw=chunk.raw,
                )
            result = stream.result
            if result is None:
                raise RuntimeError("Idemcore stream ended without a signed receipt.")
            final = _chat_response(result)
            final.delta = ""
            yield final

        return gen()

    @llm_completion_callback()
    def complete(self, prompt: str, formatted: bool = False, **kwargs: Any) -> CompletionResponse:
        result = self._get_sync().chat(
            [{"role": "user", "content": prompt}], **self._kwargs(formatted=formatted, **kwargs)
        )
        return _completion_response(result)

    @llm_completion_callback()
    async def acomplete(self, prompt: str, formatted: bool = False, **kwargs: Any) -> CompletionResponse:
        result = await self._get_async().chat(
            [{"role": "user", "content": prompt}], **self._kwargs(formatted=formatted, **kwargs)
        )
        return _completion_response(result)

    @llm_completion_callback()
    def stream_complete(self, prompt: str, formatted: bool = False, **kwargs: Any) -> CompletionResponseGen:
        stream = self._get_sync().chat_stream(
            [{"role": "user", "content": prompt}], **self._kwargs(formatted=formatted, **kwargs)
        )
        text = ""
        for chunk in stream:
            if not chunk.delta:
                continue
            text += chunk.delta
            yield CompletionResponse(text=text, delta=chunk.delta, raw=chunk.raw)
        result = stream.result
        if result is None:
            raise RuntimeError("Idemcore stream ended without a signed receipt.")
        payload = receipt_payload(result)
        yield CompletionResponse(
            text=result.text, delta="", raw=result.raw or payload, additional_kwargs=payload
        )

    @llm_completion_callback()
    async def astream_complete(
        self, prompt: str, formatted: bool = False, **kwargs: Any
    ) -> CompletionResponseAsyncGen:
        stream = await self._get_async().chat_stream(
            [{"role": "user", "content": prompt}], **self._kwargs(formatted=formatted, **kwargs)
        )

        async def gen() -> CompletionResponseAsyncGen:
            text = ""
            async for chunk in stream:
                if not chunk.delta:
                    continue
                text += chunk.delta
                yield CompletionResponse(text=text, delta=chunk.delta, raw=chunk.raw)
            result = stream.result
            if result is None:
                raise RuntimeError("Idemcore stream ended without a signed receipt.")
            payload = receipt_payload(result)
            yield CompletionResponse(
                text=result.text, delta="", raw=result.raw or payload, additional_kwargs=payload
            )

        return gen()
