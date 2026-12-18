from __future__ import annotations

import sys
from pathlib import Path

import pytest
from idemcore import VerificationResult
from idemcore.verify import LevelResult
from llama_index.core.base.llms.types import ChatMessage, ChatResponse, MessageRole

sys.path.insert(0, str(Path(__file__).resolve().parent))
from conftest import make_result  # noqa: E402

from llama_index.llms.idemcore.receipt import receipt_payload
from llama_index.llms.idemcore.verify import verify_llamaindex_receipt


def test_verify_helper(monkeypatch):
    result = make_result()
    payload = receipt_payload(result)
    response = ChatResponse(
        message=ChatMessage(role=MessageRole.ASSISTANT, content=result.text, additional_kwargs={"idemcore": payload}),
        additional_kwargs=payload,
    )

    def fake_verify_receipt(receipt, **kwargs):
        return VerificationResult(ok=True, levels={"L1": LevelResult(level="L1", ok=True)})

    monkeypatch.setattr("llama_index.llms.idemcore.verify.verify_receipt", fake_verify_receipt)

    bundle = verify_llamaindex_receipt(response, log_text="0 0 0123456789abcdef 0123456789abcdef\n")
    assert bundle.ok is True
    assert bundle.receipt_id == result.receipt_id
    assert bundle.log_ok is None

    core = pytest.importorskip("idemcore_verify.core")
    v2 = core.format_v2_log([(0, 0, "a" * 64, "b" * 64)])
    bundle = verify_llamaindex_receipt(response, log_text=v2)
    assert bundle.log_ok is True, bundle.log_errors
    assert verify_llamaindex_receipt(response, log_text=v2.replace("a" * 64, "e" * 64)).ok is False


def test_verify_requires_receipt():
    with pytest.raises(ValueError, match="No Idemcore receipt"):
        verify_llamaindex_receipt(ChatResponse(message=ChatMessage(role=MessageRole.ASSISTANT, content="x")))
