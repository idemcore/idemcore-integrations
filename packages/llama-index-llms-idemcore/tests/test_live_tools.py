"""Live tool-calling checks against the Idemcore API (run only with IDEMCORE_API_KEY)."""
from __future__ import annotations

import json
import os

import pytest
from llama_index.core.base.llms.types import ChatMessage, MessageRole
from llama_index.core.tools import FunctionTool

from llama_index.llms.idemcore import IdemcoreLLM, verify_llamaindex_receipt

pytestmark = pytest.mark.skipif(not os.environ.get("IDEMCORE_API_KEY"), reason="IDEMCORE_API_KEY not set")

MODEL = os.environ.get("IDEMCORE_TOOL_MODEL", "qwen3-coder-30b-a3b-fp8")
HANOI = "What is the weather in Hanoi right now?"
RESULT = json.dumps({"city": "Hanoi", "temp_c": 24, "condition": "light rain"})


def get_weather(city: str) -> str:
    """Get the current weather for a city."""
    return RESULT


WEATHER = FunctionTool.from_defaults(fn=get_weather)


def _llm():
    return IdemcoreLLM(model=MODEL, max_tokens=128)


def test_live_tool_call():
    llm = _llm()
    resp = llm.chat_with_tools([WEATHER], user_msg=HANOI)
    calls = llm.get_tool_calls_from_response(resp)
    assert calls[0].tool_name == "get_weather"
    assert "hanoi" in json.dumps(calls[0].tool_kwargs).lower()
    assert verify_llamaindex_receipt(resp).ok


def test_live_tool_call_stream():
    llm = _llm()
    items = list(llm.stream_chat_with_tools([WEATHER], user_msg=HANOI))
    calls = llm.get_tool_calls_from_response(items[-1])
    assert calls[0].tool_name == "get_weather"
    assert verify_llamaindex_receipt(items[-1]).ok


def test_live_round_trip_and_final_receipt():
    llm = _llm()
    history = [ChatMessage(role=MessageRole.USER, content=HANOI)]
    first = llm.chat_with_tools([WEATHER], chat_history=history)
    call = llm.get_tool_calls_from_response(first)[0]
    history += [first.message, ChatMessage(role=MessageRole.TOOL, content=get_weather(**call.tool_kwargs),
                                           additional_kwargs={"tool_call_id": call.tool_id, "name": call.tool_name})]
    final = llm.chat_with_tools([WEATHER], chat_history=history)
    assert final.message.content
    assert not llm.get_tool_calls_from_response(final, error_on_no_tool_call=False)
    bundle = verify_llamaindex_receipt(final)
    assert bundle.ok, bundle.verification
    assert "disclosure" in bundle.verification.levels
    server = llm._get_sync().verify_remote(final.additional_kwargs["receipt"])
    assert server.get("ok") is True, server
    print("LIVE", json.dumps({"call": [call.tool_name, call.tool_kwargs], "final": final.message.content,
                               "receipt_id": final.additional_kwargs["receipt_id"]}))
