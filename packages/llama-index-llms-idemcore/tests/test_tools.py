from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from llama_index.core.base.llms.types import ChatMessage, MessageRole
from llama_index.core.tools import FunctionTool

sys.path.insert(0, str(Path(__file__).resolve().parent))
from conftest import FIXTURES, FakeTransport, load_fixture  # noqa: E402

from llama_index.llms.idemcore import IdemcoreLLM, verify_llamaindex_receipt

HANOI = "What is the weather in Hanoi right now?"
TOOL_RESULT = '{"city": "Hanoi", "temp_c": 24, "condition": "light rain"}'


def get_weather(city: str) -> str:
    """Get the current weather for a city."""
    return TOOL_RESULT


WEATHER = FunctionTool.from_defaults(fn=get_weather)


def _llm(transport) -> IdemcoreLLM:
    llm = IdemcoreLLM(model="qwen3-coder-30b-a3b-fp8", max_tokens=128)
    llm._sync_client = transport
    llm._async_client = transport
    return llm


def test_is_function_calling_llm():
    from llama_index.core.llms.function_calling import FunctionCallingLLM

    llm = IdemcoreLLM()
    assert isinstance(llm, FunctionCallingLLM)
    assert llm.metadata.is_function_calling_model


def test_chat_with_tools_sends_tools_and_parses_tool_calls():
    transport = FakeTransport([load_fixture("tool_call.json")])
    llm = _llm(transport)
    resp = llm.chat_with_tools([WEATHER], user_msg=HANOI)
    body = transport.bodies[0]
    assert body["tools"][0]["function"]["name"] == "get_weather"
    assert body["tools"][0]["function"]["parameters"]["properties"]["city"]["type"] == "string"
    assert body["tool_choice"] == "auto"
    assert body["messages"] == [{"role": "user", "content": HANOI}]
    calls = llm.get_tool_calls_from_response(resp)
    assert calls[0].tool_name == "get_weather"
    assert calls[0].tool_kwargs == {"city": "Hanoi"}
    assert calls[0].tool_id.startswith("call_")
    assert resp.additional_kwargs["receipt_id"].startswith("rcpt_")
    assert resp.additional_kwargs["prompt_messages"]
    assert resp.additional_kwargs["finish_reason"] == "tool_calls"


def test_tool_required_and_named_tool_choice():
    transport = FakeTransport([load_fixture("tool_call.json")] * 2)
    llm = _llm(transport)
    llm.chat_with_tools([WEATHER], user_msg=HANOI, tool_required=True)
    assert transport.bodies[-1]["tool_choice"] == "required"
    llm.chat_with_tools([WEATHER], user_msg=HANOI, tool_choice="get_weather")
    assert transport.bodies[-1]["tool_choice"] == {"type": "function", "function": {"name": "get_weather"}}


def test_no_tool_call_raises_or_returns_empty():
    transport = FakeTransport([load_fixture("tool_final.json")])
    llm = _llm(transport)
    resp = llm.chat_with_tools([WEATHER], user_msg=HANOI)
    assert llm.get_tool_calls_from_response(resp, error_on_no_tool_call=False) == []
    with pytest.raises(ValueError):
        llm.get_tool_calls_from_response(resp)


def test_tool_call_receipt_verifies_offline():
    resp = _llm(FakeTransport([load_fixture("tool_call.json")])).chat_with_tools([WEATHER], user_msg=HANOI)
    bundle = verify_llamaindex_receipt(resp)
    assert bundle.ok, bundle.verification
    assert "disclosure" in bundle.verification.levels


def test_round_trip_and_final_receipt():
    transport = FakeTransport([load_fixture("tool_call.json"), load_fixture("tool_final.json")])
    llm = _llm(transport)
    history = [ChatMessage(role=MessageRole.USER, content=HANOI)]
    first = llm.chat_with_tools([WEATHER], chat_history=history)
    call = llm.get_tool_calls_from_response(first)[0]
    history += [first.message, ChatMessage(role=MessageRole.TOOL, content=TOOL_RESULT,
                                           additional_kwargs={"tool_call_id": call.tool_id, "name": call.tool_name})]
    final = llm.chat_with_tools([WEATHER], chat_history=history)
    sent = transport.bodies[1]["messages"]
    assert sent[1]["role"] == "assistant" and sent[1]["content"] is None
    assert sent[1]["tool_calls"][0]["function"]["arguments"] == '{"city":"Hanoi"}'
    assert sent[2] == {"role": "tool", "tool_call_id": call.tool_id, "content": TOOL_RESULT}
    assert "Hanoi" in final.message.content
    bundle = verify_llamaindex_receipt(final)
    assert bundle.ok, bundle.verification


def test_predict_and_call_runs_the_tool():
    transport = FakeTransport([load_fixture("tool_call.json")])
    out = _llm(transport).predict_and_call([WEATHER], user_msg=HANOI)
    assert TOOL_RESULT in str(out)


def test_stream_chat_with_tools_accumulates_tool_calls():
    sse = (FIXTURES / "tool_stream.sse").read_text()
    llm = _llm(FakeTransport(sse=sse))
    items = list(llm.stream_chat_with_tools([WEATHER], user_msg=HANOI))
    last = items[-1]
    calls = llm.get_tool_calls_from_response(last)
    assert calls[0].tool_name == "get_weather" and calls[0].tool_kwargs == {"city": "Hanoi"}
    assert last.additional_kwargs["receipt_id"].startswith("rcpt_")
    assert last.additional_kwargs["prompt_messages"]


@pytest.mark.asyncio
async def test_async_tools():
    sse = (FIXTURES / "tool_stream.sse").read_text()
    llm = _llm(FakeTransport([load_fixture("tool_call.json")], sse=sse))
    resp = await llm.achat_with_tools([WEATHER], user_msg=HANOI)
    assert llm.get_tool_calls_from_response(resp)[0].tool_kwargs == {"city": "Hanoi"}
    gen = await llm.astream_chat_with_tools([WEATHER], user_msg=HANOI)
    items = [r async for r in gen]
    assert llm.get_tool_calls_from_response(items[-1])[0].tool_name == "get_weather"
    assert items[-1].additional_kwargs["receipt_id"].startswith("rcpt_")


def test_tool_call_blocks_are_sent_as_tool_calls():
    from llama_index.llms.idemcore.convert import messages_to_idemcore

    try:
        from llama_index.core.base.llms.types import ToolCallBlock
    except ImportError:  # older llama-index-core
        pytest.skip("ToolCallBlock not available")
    msg = ChatMessage(role=MessageRole.ASSISTANT, blocks=[
        ToolCallBlock(tool_call_id="call_1", tool_name="get_weather", tool_kwargs={"city": "Hanoi"})])
    out = messages_to_idemcore([ChatMessage(role=MessageRole.USER, content="hi"), msg])
    assert out[1]["tool_calls"][0]["function"] == {"name": "get_weather", "arguments": '{"city":"Hanoi"}'}
