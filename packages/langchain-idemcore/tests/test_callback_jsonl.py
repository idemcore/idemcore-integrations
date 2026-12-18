from __future__ import annotations

from uuid import uuid4

from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from langchain_idemcore import IdemcoreReceiptHandler
from langchain_idemcore._receipt import receipt_payload
from tests.conftest import make_result


def test_handler_dump_jsonl(tmp_path):
    result = make_result()
    payload = receipt_payload(result)
    message = AIMessage(content=result.text, response_metadata=payload)
    llm_result = LLMResult(generations=[[ChatGeneration(message=message, generation_info=payload)]])
    handler = IdemcoreReceiptHandler()
    handler.on_llm_end(llm_result, run_id=uuid4())
    path = tmp_path / "receipts.jsonl"
    handler.dump_jsonl(path)
    text = path.read_text(encoding="utf-8")
    assert result.receipt_id in text
    assert text.endswith("\n")
    handler.clear()
    assert handler.to_list() == []
    assert handler.to_jsonl() == ""
