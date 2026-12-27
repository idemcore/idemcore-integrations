from __future__ import annotations

import os

import pytest
from idemcore import InvalidRequestError
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from langchain_idemcore import ChatIdemcore, IdemcoreReceiptHandler
from tests.conftest import (
    FIXTURES,
    FakeAsyncClient,
    FakeClient,
    FakeTransport,
    load_fixture,
    make_result,
)


def _model(client, async_client=None) -> ChatIdemcore:
    llm = ChatIdemcore(model="demo-model", max_tokens=64, privacy="hash_only")
    llm._sync_client = client
    llm._async_client = async_client or FakeAsyncClient(client.result)
    return llm


def test_invoke_attaches_receipt_to_response_metadata():
    result = make_result()
    client = FakeClient(result)
    llm = _model(client)
    handler = IdemcoreReceiptHandler()

    msg = llm.invoke(
        [SystemMessage(content="Be brief."), HumanMessage(content="Name the three primary colours.")],
        config={"callbacks": [handler]},
    )

    assert isinstance(msg, AIMessage)
    assert msg.content == "red green blue"
    assert msg.response_metadata["receipt_id"] == result.receipt_id
    assert msg.response_metadata["receipt"]["receipt_version"] == "r2"
    assert msg.response_metadata["salt"] == "c2FsdA"
    assert msg.additional_kwargs["idemcore"]["receipt_id"] == result.receipt_id
    assert msg.usage_metadata["total_tokens"] == 11
    assert client.last_messages == [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Name the three primary colours."},
    ]
    assert client.last_kwargs["model"] == "demo-model"
    assert client.last_kwargs["max_tokens"] == 64
    assert client.last_kwargs["privacy"] == "hash_only"
    assert len(handler.receipts) == 1
    assert handler.receipts[0]["receipt_id"] == result.receipt_id
    assert "run_id" in handler.receipts[0]
    jsonl = handler.to_jsonl()
    assert result.receipt_id in jsonl
    assert jsonl.endswith("\n")


@pytest.mark.asyncio
async def test_ainvoke_attaches_receipt():
    result = make_result(text="ok")
    async_client = FakeAsyncClient(result)
    llm = _model(FakeClient(result), async_client)
    msg = await llm.ainvoke([HumanMessage(content="Hi")])
    assert msg.content == "ok"
    assert msg.response_metadata["receipt_id"] == result.receipt_id
    assert async_client.last_messages == [{"role": "user", "content": "Hi"}]


def test_stream_attaches_receipt_on_final_chunk():
    result = make_result(text="abc")
    llm = _model(FakeClient(result, stream_text="abc"))
    chunks = list(llm.stream([HumanMessage(content="go")]))
    text = "".join(c.content for c in chunks)
    assert text == "abc"
    # LangChain may append an empty trailing chunk; the receipt is on a chunk
    # and is preserved when AIMessageChunks are merged.
    with_receipt = [c for c in chunks if c.response_metadata.get("receipt_id")]
    assert with_receipt
    assert with_receipt[0].response_metadata["receipt_id"] == result.receipt_id
    assert with_receipt[0].response_metadata["receipt"]["receipt_version"] == "r2"
    merged = chunks[0]
    for c in chunks[1:]:
        merged = merged + c
    assert merged.response_metadata["receipt_id"] == result.receipt_id


@pytest.mark.asyncio
async def test_astream_attaches_receipt_on_final_chunk():
    result = make_result(text="xyz")
    async_client = FakeAsyncClient(result, stream_text="xyz")
    llm = _model(FakeClient(result), async_client)
    chunks = [c async for c in llm.astream([HumanMessage(content="go")])]
    assert "".join(c.content for c in chunks) == "xyz"
    with_receipt = [c for c in chunks if c.response_metadata.get("receipt_id")]
    assert with_receipt and with_receipt[0].response_metadata["receipt_id"] == result.receipt_id


def test_rejects_nonzero_temperature():
    llm = _model(FakeClient(make_result()))
    with pytest.raises(InvalidRequestError, match="temperature is fixed at 0"):
        llm.invoke([HumanMessage(content="hi")], temperature=0.7)


def test_rejects_top_p_and_seed():
    llm = _model(FakeClient(make_result()))
    with pytest.raises(InvalidRequestError, match="sampling"):
        llm.invoke([HumanMessage(content="hi")], top_p=0.9)
    with pytest.raises(InvalidRequestError, match="sampling"):
        llm.invoke([HumanMessage(content="hi")], seed=1)


def test_rejects_stop_sequences():
    llm = _model(FakeClient(make_result()))
    with pytest.raises(InvalidRequestError, match="stop sequences"):
        llm.invoke([HumanMessage(content="hi")], stop=["\n"])


WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    },
}
HANOI = "What is the weather in Hanoi right now?"


def _tool_model(transport) -> ChatIdemcore:
    llm = ChatIdemcore(model="qwen3-coder-30b-a3b-fp8", max_tokens=128)
    llm._sync_client = transport
    llm._async_client = transport
    return llm


def test_bind_tools_sends_openai_tools_and_parses_tool_calls():
    transport = FakeTransport([load_fixture("tool_call.json")])
    llm = _tool_model(transport).bind_tools([WEATHER_TOOL], tool_choice="auto")
    msg = llm.invoke([HumanMessage(content=HANOI)])
    body = transport.bodies[0]
    assert body["tools"] == [WEATHER_TOOL]
    assert body["tool_choice"] == "auto"
    assert body["messages"] == [{"role": "user", "content": HANOI}]
    assert msg.tool_calls and msg.tool_calls[0]["name"] == "get_weather"
    assert msg.tool_calls[0]["args"] == {"city": "Hanoi"}
    assert msg.tool_calls[0]["id"].startswith("call_")
    assert msg.response_metadata["finish_reason"] == "tool_calls"
    assert msg.response_metadata["receipt_id"].startswith("rcpt_")
    assert msg.response_metadata["prompt_messages"]
    assert msg.additional_kwargs["idemcore"]["receipt_id"] == msg.response_metadata["receipt_id"]


def test_bind_tools_accepts_langchain_tools_and_tool_choice_names():
    from langchain_core.tools import tool

    @tool
    def get_weather(city: str) -> str:
        """Get the current weather for a city."""
        return "rain"

    transport = FakeTransport([load_fixture("tool_call.json")] * 3)
    base = _tool_model(transport)
    base.bind_tools([get_weather], tool_choice="get_weather").invoke(HANOI)
    assert transport.bodies[-1]["tools"][0]["function"]["name"] == "get_weather"
    assert transport.bodies[-1]["tool_choice"] == {"type": "function", "function": {"name": "get_weather"}}
    base.bind_tools([get_weather], tool_choice="any").invoke(HANOI)
    assert transport.bodies[-1]["tool_choice"] == "required"
    base.bind_tools([get_weather]).invoke(HANOI)
    assert "tool_choice" not in transport.bodies[-1]


def test_tool_call_receipt_verifies_offline():
    from langchain_idemcore import verify_langchain_receipt

    msg = _tool_model(FakeTransport([load_fixture("tool_call.json")])).bind_tools([WEATHER_TOOL]).invoke(HANOI)
    bundle = verify_langchain_receipt(msg)
    assert bundle.ok, bundle.verification
    assert "disclosure" in bundle.verification.levels


def test_round_trip_sends_tool_messages_and_verifies_final_answer():
    from langchain_idemcore import verify_langchain_receipt

    call = load_fixture("tool_call.json")
    final = load_fixture("tool_final.json")
    transport = FakeTransport([call, final])
    llm = _tool_model(transport).bind_tools([WEATHER_TOOL])
    history = [HumanMessage(content=HANOI)]
    ai = llm.invoke(history)
    history += [ai, ToolMessage(content='{"city": "Hanoi", "temp_c": 24, "condition": "light rain"}',
                                tool_call_id=ai.tool_calls[0]["id"])]
    answer = llm.invoke(history)
    sent = transport.bodies[1]["messages"]
    assert sent[1]["role"] == "assistant" and sent[1]["content"] is None
    assert sent[1]["tool_calls"][0]["function"] == {"name": "get_weather", "arguments": '{"city":"Hanoi"}'}
    assert sent[2] == {"role": "tool", "tool_call_id": ai.tool_calls[0]["id"],
                       "content": '{"city": "Hanoi", "temp_c": 24, "condition": "light rain"}'}
    assert "Hanoi" in answer.content and not answer.tool_calls
    bundle = verify_langchain_receipt(answer)
    assert bundle.ok, bundle.verification


def test_tool_messages_without_tools_use_tool_transport():
    transport = FakeTransport([load_fixture("tool_final.json")])
    llm = _tool_model(transport)
    llm.invoke([HumanMessage(content="hi"), AIMessage(content="", tool_calls=[
        {"name": "get_weather", "args": {"city": "Hanoi"}, "id": "call_1"}]),
        ToolMessage(content="rain", tool_call_id="call_1")])
    assert transport.bodies[0]["messages"][2]["role"] == "tool"
    assert "tools" not in transport.bodies[0]


def test_invalid_tool_arguments_become_invalid_tool_calls():
    data = load_fixture("tool_call.json")
    data["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] = "{not json"
    msg = _tool_model(FakeTransport([data])).bind_tools([WEATHER_TOOL]).invoke(HANOI)
    assert not msg.tool_calls
    assert msg.invalid_tool_calls[0]["name"] == "get_weather"


def test_stream_tool_call_chunks_merge_into_tool_calls():
    sse = (FIXTURES / "tool_stream.sse").read_text()
    llm = _tool_model(FakeTransport(sse=sse)).bind_tools([WEATHER_TOOL])
    chunks = list(llm.stream([HumanMessage(content=HANOI)]))
    assert any(c.tool_call_chunks for c in chunks)
    merged = chunks[0]
    for c in chunks[1:]:
        merged = merged + c
    assert merged.tool_calls[0]["name"] == "get_weather"
    assert merged.tool_calls[0]["args"] == {"city": "Hanoi"}
    assert merged.response_metadata["receipt_id"].startswith("rcpt_")
    assert merged.response_metadata["prompt_messages"]


@pytest.mark.asyncio
async def test_ainvoke_and_astream_with_tools():
    sse = (FIXTURES / "tool_stream.sse").read_text()
    transport = FakeTransport([load_fixture("tool_call.json")], sse=sse)
    llm = _tool_model(transport).bind_tools([WEATHER_TOOL])
    msg = await llm.ainvoke(HANOI)
    assert msg.tool_calls[0]["args"] == {"city": "Hanoi"}
    chunks = [c async for c in llm.astream(HANOI)]
    merged = chunks[0]
    for c in chunks[1:]:
        merged = merged + c
    assert merged.tool_calls[0]["name"] == "get_weather"
    assert merged.response_metadata["receipt_id"].startswith("rcpt_")


def test_rejects_legacy_functions_api():
    llm = _model(FakeClient(make_result()))
    with pytest.raises(InvalidRequestError, match="legacy functions"):
        llm.invoke([HumanMessage(content="hi")], functions=[{"name": "x"}])


def test_temperature_zero_is_allowed():
    client = FakeClient(make_result())
    llm = _model(client)
    llm.invoke([HumanMessage(content="hi")], temperature=0)
    assert client.last_kwargs.get("temperature") == 0


@pytest.mark.skipif(not os.environ.get("IDEMCORE_API_KEY"), reason="IDEMCORE_API_KEY not set")
def test_live_smoke_chat():
    llm = ChatIdemcore(max_tokens=16)
    models = llm._get_sync().models()
    assert models, "API returned no models"
    llm.model = models[0]["id"]
    handler = IdemcoreReceiptHandler()
    msg = llm.invoke(
        [HumanMessage(content="Reply with the single word yes.")],
        config={"callbacks": [handler]},
    )
    assert msg.content
    assert msg.response_metadata.get("receipt_id", "").startswith("rcpt_")
    assert handler.receipts
