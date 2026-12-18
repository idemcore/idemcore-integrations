from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
from idemcore import InvalidRequestError
from llama_index.core.base.llms.types import ChatMessage, MessageRole

# Make local test helpers importable when pytest is started from this package.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from conftest import FakeAsyncClient, FakeClient, make_result  # noqa: E402

from llama_index.llms.idemcore import IdemcoreLLM
from llama_index.llms.idemcore.convert import UnsupportedMessageError


def _llm(client, async_client=None) -> IdemcoreLLM:
    llm = IdemcoreLLM(model="demo-model", max_tokens=64, privacy="hash_only")
    llm._sync_client = client
    llm._async_client = async_client or FakeAsyncClient(client.result)
    return llm


def test_chat_attaches_receipt():
    result = make_result()
    client = FakeClient(result)
    llm = _llm(client)
    response = llm.chat([
        ChatMessage(role=MessageRole.SYSTEM, content="Be brief."),
        ChatMessage(role=MessageRole.USER, content="Name the three primary colours."),
    ])
    assert response.message.content == "red green blue"
    assert response.additional_kwargs["receipt_id"] == result.receipt_id
    assert response.additional_kwargs["receipt"]["receipt_version"] == "r2"
    assert response.message.additional_kwargs["idemcore"]["salt"] == "c2FsdA"
    assert client.last_messages == [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Name the three primary colours."},
    ]
    assert client.last_kwargs["model"] == "demo-model"
    assert client.last_kwargs["max_tokens"] == 64
    assert llm.metadata.is_chat_model is True
    assert llm.metadata.is_function_calling_model is True


def test_complete_sends_user_message():
    result = make_result(text="hello")
    client = FakeClient(result)
    llm = _llm(client)
    response = llm.complete("Say hello")
    assert response.text == "hello"
    assert response.additional_kwargs["receipt_id"] == result.receipt_id
    assert client.last_messages == [{"role": "user", "content": "Say hello"}]


@pytest.mark.asyncio
async def test_achat_and_acomplete():
    result = make_result(text="ok")
    async_client = FakeAsyncClient(result)
    llm = _llm(FakeClient(result), async_client)
    chat = await llm.achat([ChatMessage(role=MessageRole.USER, content="Hi")])
    assert chat.additional_kwargs["receipt_id"] == result.receipt_id
    comp = await llm.acomplete("Hi")
    assert comp.text == "ok"


def test_stream_chat_attaches_receipt_on_last_item():
    result = make_result(text="abc")
    llm = _llm(FakeClient(result, stream_text="abc"))
    items = list(llm.stream_chat([ChatMessage(role=MessageRole.USER, content="go")]))
    assert "".join(i.delta or "" for i in items) == "abc"
    assert items[-1].additional_kwargs["receipt_id"] == result.receipt_id
    assert items[-1].message.content == "abc"


@pytest.mark.asyncio
async def test_astream_chat_attaches_receipt_on_last_item():
    result = make_result(text="xy")
    async_client = FakeAsyncClient(result, stream_text="xy")
    llm = _llm(FakeClient(result), async_client)
    items = [i async for i in await llm.astream_chat([ChatMessage(role=MessageRole.USER, content="go")])]
    # astream_chat is decorated and may return the async gen directly
    assert items[-1].additional_kwargs["receipt_id"] == result.receipt_id


def test_stream_complete_attaches_receipt():
    result = make_result(text="ab")
    llm = _llm(FakeClient(result, stream_text="ab"))
    items = list(llm.stream_complete("go"))
    assert items[-1].text == "ab"
    assert items[-1].additional_kwargs["receipt_id"] == result.receipt_id


def test_rejects_nonzero_temperature_and_tools_and_tool_role():
    llm = _llm(FakeClient(make_result()))
    msgs = [ChatMessage(role=MessageRole.USER, content="hi")]
    with pytest.raises(InvalidRequestError, match="temperature is fixed at 0"):
        llm.chat(msgs, temperature=0.4)
    with pytest.raises(InvalidRequestError, match="sampling"):
        llm.chat(msgs, top_p=0.8)
    with pytest.raises(UnsupportedMessageError):
        llm.chat([ChatMessage(role=MessageRole.TOOL, content="tool result")])


@pytest.mark.skipif(not os.environ.get("IDEMCORE_API_KEY"), reason="IDEMCORE_API_KEY not set")
def test_live_smoke_chat():
    llm = IdemcoreLLM(max_tokens=16)
    models = llm._get_sync().models()
    assert models, "API returned no models"
    llm.model = models[0]["id"]
    response = llm.chat([
        ChatMessage(role=MessageRole.USER, content="Reply with the single word yes."),
    ])
    assert response.message.content
    assert response.additional_kwargs.get("receipt_id", "").startswith("rcpt_")
