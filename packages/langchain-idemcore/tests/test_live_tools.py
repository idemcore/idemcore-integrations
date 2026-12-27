"""Live tool-calling checks against the Idemcore API (run only with IDEMCORE_API_KEY)."""
from __future__ import annotations

import json
import os

import pytest
from langchain_core.messages import HumanMessage, ToolMessage

from langchain_idemcore import ChatIdemcore, verify_langchain_receipt

pytestmark = pytest.mark.skipif(not os.environ.get("IDEMCORE_API_KEY"), reason="IDEMCORE_API_KEY not set")

MODEL = os.environ.get("IDEMCORE_TOOL_MODEL", "qwen3-coder-30b-a3b-fp8")
HANOI = "What is the weather in Hanoi right now?"
WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    },
}
RESULT = json.dumps({"city": "Hanoi", "temp_c": 24, "condition": "light rain"})


def _llm():
    return ChatIdemcore(model=MODEL, max_tokens=128).bind_tools([WEATHER])


def test_live_tool_call():
    msg = _llm().invoke([HumanMessage(content=HANOI)])
    assert msg.tool_calls, msg
    assert msg.tool_calls[0]["name"] == "get_weather"
    assert "hanoi" in json.dumps(msg.tool_calls[0]["args"]).lower()
    assert verify_langchain_receipt(msg).ok


def test_live_tool_call_stream():
    chunks = list(_llm().stream([HumanMessage(content=HANOI)]))
    merged = chunks[0]
    for c in chunks[1:]:
        merged = merged + c
    assert merged.tool_calls and merged.tool_calls[0]["name"] == "get_weather"
    assert merged.response_metadata["receipt_id"].startswith("rcpt_")
    assert verify_langchain_receipt(merged).ok


def test_live_round_trip_and_final_receipt():
    llm = _llm()
    history = [HumanMessage(content=HANOI)]
    ai = llm.invoke(history)
    assert ai.tool_calls
    history += [ai, ToolMessage(content=RESULT, tool_call_id=ai.tool_calls[0]["id"])]
    final = llm.invoke(history)
    assert final.content and not final.tool_calls
    bundle = verify_langchain_receipt(final)
    assert bundle.ok, bundle.verification
    assert "disclosure" in bundle.verification.levels
    # Server-side check of the same receipt.
    server = llm.bound._get_sync().verify_remote(final.response_metadata["receipt"])  # type: ignore[attr-defined]
    assert server.get("ok") is True, server
    print("LIVE", json.dumps({"call": ai.tool_calls[0], "final": final.content,
                               "receipt_id": final.response_metadata["receipt_id"]}))
