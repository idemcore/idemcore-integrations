"""LangChain chat model backed by the public Idemcore Python SDK."""
from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable, Iterator, Sequence
from typing import (
    Any,
)

from idemcore import AsyncIdemcore, ChatResult, Idemcore, InvalidRequestError
from langchain_core.callbacks import AsyncCallbackManagerForLLMRun, CallbackManagerForLLMRun
from langchain_core.language_models import LanguageModelInput
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.messages.ai import UsageMetadata
from langchain_core.messages.tool import invalid_tool_call, tool_call, tool_call_chunk
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk
from langchain_core.outputs import ChatResult as LCChatResult
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import Field, PrivateAttr

from ._convert import messages_to_idemcore, needs_tool_transport
from ._receipt import receipt_payload
from ._tools import ToolChatResult, parse_arguments, tool_chat, tool_chat_stream
from .verify import verify_langchain_receipt

DEFAULT_BASE_URL = "https://api.idemcore.net/v1"
LIVE_MODELS: tuple[str, ...] = (
    "qwen3-30b-a3b-fp8",
    "qwen3-coder-30b-a3b-fp8",
    "qwen3-vl-30b-a3b-fp8",
)

# Sampling keys the public SDK does not accept. A value of 0 or 1 that means
# "off / default" is ignored; any other value is rejected.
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


def _usage_metadata(result: ChatResult) -> UsageMetadata | None:
    usage = result.usage or {}
    if not usage:
        return None
    return UsageMetadata(
        input_tokens=int(usage.get("prompt_tokens") or 0),
        output_tokens=int(usage.get("completion_tokens") or 0),
        total_tokens=int(usage.get("total_tokens") or 0),
    )


def _ai_message(result: ChatResult, tool_result: ToolChatResult | None = None) -> AIMessage:
    payload = receipt_payload(result, tool_result)
    calls: list[Any] = []
    invalid: list[Any] = []
    raw_calls: list[dict[str, Any]] = []
    for c in (tool_result.tool_calls if tool_result else []):
        fn = c.get("function") or {}
        raw_calls.append(c)
        try:
            args = parse_arguments(fn.get("arguments"))
        except ValueError as exc:
            invalid.append(invalid_tool_call(name=fn.get("name"), args=fn.get("arguments"),
                                             id=c.get("id"), error=str(exc)))
            continue
        calls.append(tool_call(name=fn.get("name") or "", args=args, id=c.get("id")))
    extra: dict[str, Any] = {"idemcore": payload}
    if raw_calls:
        extra["tool_calls"] = raw_calls
    return AIMessage(
        content=result.text,
        id=result.id or None,
        usage_metadata=_usage_metadata(result),
        response_metadata=payload,
        additional_kwargs=extra,
        tool_calls=calls,
        invalid_tool_calls=invalid,
    )


class ChatIdemcore(BaseChatModel):
    """LangChain chat model that calls Idemcore and attaches a signed receipt.

    Decoding is greedy: ``temperature`` must be omitted or 0, matching the
    public SDK. The signed receipt is stored on ``AIMessage.response_metadata``.
    """

    model: str | None = Field(
        default=None,
        description="Idemcore model id. If omitted, the API default is used.",
    )
    api_key: str | None = Field(
        default=None,
        description="API key. Defaults to the IDEMCORE_API_KEY environment variable.",
    )
    base_url: str = Field(
        default=DEFAULT_BASE_URL,
        description="API base URL. Defaults to https://api.idemcore.net/v1.",
    )
    max_tokens: int | None = Field(
        default=None,
        description="Maximum completion tokens (1–2048, per the public SDK).",
    )
    privacy: str | None = Field(
        default=None,
        description="Receipt privacy: 'hash_only' (default) or 'full'.",
    )
    timeout: float = Field(default=120.0, description="Request timeout in seconds.")
    temperature: float | None = Field(
        default=None,
        description="Must be omitted or 0. Idemcore decoding is greedy.",
    )
    verify_receipts: bool = Field(
        default=False,
        description="If True, verify signed receipts offline on every _generate/_agenerate call.",
    )
    trusted_keys: Any = Field(
        default=None,
        exclude=True,
        description="Optional trusted Ed25519 JWK key set for offline receipt verification.",
    )

    _sync_client: Idemcore | None = PrivateAttr(default=None)
    _async_client: AsyncIdemcore | None = PrivateAttr(default=None)

    @property
    def _llm_type(self) -> str:
        return "idemcore"

    @property
    def _identifying_params(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "privacy": self.privacy,
            "base_url": self.base_url,
        }

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Callable | BaseTool],
        *,
        tool_choice: dict | str | bool | None = None,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, BaseMessage]:
        """Bind OpenAI-format tools to this model.

        ``tools`` may be LangChain tools, Pydantic models, functions or
        OpenAI tool dicts. ``tool_choice`` accepts ``"auto"``, ``"none"``,
        ``"required"`` (``"any"`` or ``True`` mean the same), or a tool name.
        """
        formatted = [convert_to_openai_tool(t) for t in tools]
        if tool_choice is not None and tool_choice is not False:
            kwargs["tool_choice"] = tool_choice
        return super().bind(tools=formatted, **kwargs)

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

    def _chat_kwargs(self, **kwargs: Any) -> dict[str, Any]:
        stop = kwargs.pop("stop", None)
        if stop:
            raise InvalidRequestError(
                "Idemcore does not support stop sequences; they would not be "
                "reflected in the signed receipt.",
                type="invalid_request_error",
            )
        temperature = kwargs.pop("temperature", self.temperature)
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
                    "Use tools/tool_choice (bind_tools) instead of the legacy functions API.",
                    type="invalid_request_error",
                )
            kwargs.pop(legacy, None)
        model = kwargs.pop("model", self.model)
        max_tokens = kwargs.pop("max_tokens", None)
        if max_tokens is None:
            max_tokens = kwargs.pop("max_output_tokens", None)
        if max_tokens is None:
            max_tokens = kwargs.pop("maxOutputTokens", self.max_tokens)
        privacy = kwargs.pop("privacy", self.privacy)
        if kwargs:
            unexpected = ", ".join(sorted(kwargs))
            raise InvalidRequestError(
                f"Unsupported Idemcore chat argument(s): {unexpected}.",
                type="invalid_request_error",
            )
        out: dict[str, Any] = {}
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

    @staticmethod
    def _split(kw: dict[str, Any], msgs: list[dict]) -> tuple[bool, dict[str, Any]]:
        use_tools = bool(kw.get("tools")) or "tool_choice" in kw or needs_tool_transport(msgs)
        return use_tools, kw

    def _tool_client(self, async_mode: bool = False) -> Any:
        if async_mode:
            client = self._get_async()
            return getattr(client, "_sync", client)
        return self._get_sync()

    @staticmethod
    def _result(result: ChatResult, tool_result: ToolChatResult | None = None) -> LCChatResult:
        message = _ai_message(result, tool_result)
        payload = receipt_payload(result, tool_result)
        return LCChatResult(
            generations=[ChatGeneration(message=message, generation_info=payload, text=result.text)],
            llm_output=payload,
        )

    @staticmethod
    def _final_chunk(result: ChatResult, tool_result: ToolChatResult | None = None) -> ChatGenerationChunk:
        payload = receipt_payload(result, tool_result)
        return ChatGenerationChunk(
            message=AIMessageChunk(
                content="",
                response_metadata=payload,
                additional_kwargs={"idemcore": payload},
                usage_metadata=_usage_metadata(result),
            ),
            generation_info=payload,
            text="",
        )

    @staticmethod
    def _tool_chunk(ev: dict[str, Any]) -> ChatGenerationChunk:
        return ChatGenerationChunk(
            message=AIMessageChunk(
                content="",
                tool_call_chunks=[tool_call_chunk(name=ev.get("name"), args=ev.get("arguments") or "",
                                                  id=ev.get("id"), index=ev.get("index"))],
            ),
            text="",
        )

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> LCChatResult:
        kw = self._chat_kwargs(stop=stop, **kwargs)
        msgs = messages_to_idemcore(messages)
        use_tools, kw = self._split(kw, msgs)
        if use_tools:
            tr = tool_chat(self._tool_client(), msgs, **kw)
            lc_result = self._result(tr.result, tr)
        else:
            lc_result = self._result(self._get_sync().chat(msgs, **kw))
        if self.verify_receipts:
            bundle = verify_langchain_receipt(
                lc_result,
                keys=self.trusted_keys,
                messages=msgs,
            )
            if not bundle.ok:
                raise ValueError(f"Idemcore receipt verification failed for {bundle.receipt_id}.")
        return lc_result

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> LCChatResult:
        kw = self._chat_kwargs(stop=stop, **kwargs)
        msgs = messages_to_idemcore(messages)
        use_tools, kw = self._split(kw, msgs)
        if use_tools:
            tr = await asyncio.to_thread(tool_chat, self._tool_client(True), msgs, **kw)
            lc_result = self._result(tr.result, tr)
        else:
            lc_result = self._result(await self._get_async().chat(msgs, **kw))
        if self.verify_receipts:
            bundle = verify_langchain_receipt(
                lc_result,
                keys=self.trusted_keys,
                messages=msgs,
            )
            if not bundle.ok:
                raise ValueError(f"Idemcore receipt verification failed for {bundle.receipt_id}.")
        return lc_result

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        kw = self._chat_kwargs(stop=stop, **kwargs)
        msgs = messages_to_idemcore(messages)
        use_tools, kw = self._split(kw, msgs)
        if use_tools:
            ts = tool_chat_stream(self._tool_client(), msgs, **kw)
            for kind, value in ts:
                if kind == "text":
                    cg = ChatGenerationChunk(message=AIMessageChunk(content=value), text=value)
                    if run_manager:
                        run_manager.on_llm_new_token(value, chunk=cg)
                else:
                    cg = self._tool_chunk(value)
                yield cg
            assert ts.result is not None
            yield self._final_chunk(ts.result.result, ts.result)
            return
        stream = self._get_sync().chat_stream(msgs, **kw)
        for chunk in stream:
            if not chunk.delta:
                continue
            cg = ChatGenerationChunk(message=AIMessageChunk(content=chunk.delta), text=chunk.delta)
            if run_manager:
                run_manager.on_llm_new_token(chunk.delta, chunk=cg)
            yield cg
        result = stream.result
        if result is None:
            raise RuntimeError("Idemcore stream ended without a signed receipt.")
        yield self._final_chunk(result)

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        kw = self._chat_kwargs(stop=stop, **kwargs)
        msgs = messages_to_idemcore(messages)
        use_tools, kw = self._split(kw, msgs)
        if use_tools:
            ts = await asyncio.to_thread(tool_chat_stream, self._tool_client(True), msgs, **kw)
            it = iter(ts)
            end = object()
            while True:
                item = await asyncio.to_thread(next, it, end)
                if item is end:
                    break
                kind, value = item  # type: ignore[misc]
                if kind == "text":
                    cg = ChatGenerationChunk(message=AIMessageChunk(content=value), text=value)
                    if run_manager:
                        await run_manager.on_llm_new_token(value, chunk=cg)
                else:
                    cg = self._tool_chunk(value)
                yield cg
            assert ts.result is not None
            yield self._final_chunk(ts.result.result, ts.result)
            return
        stream = await self._get_async().chat_stream(msgs, **kw)
        async for chunk in stream:
            if not chunk.delta:
                continue
            cg = ChatGenerationChunk(message=AIMessageChunk(content=chunk.delta), text=chunk.delta)
            if run_manager:
                await run_manager.on_llm_new_token(chunk.delta, chunk=cg)
            yield cg
        result = stream.result
        if result is None:
            raise RuntimeError("Idemcore stream ended without a signed receipt.")
        yield self._final_chunk(result)
