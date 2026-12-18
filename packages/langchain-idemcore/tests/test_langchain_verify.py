from __future__ import annotations

from types import SimpleNamespace

import pytest
from idemcore import VerificationResult
from idemcore.verify import LevelResult

from langchain_idemcore import verify_langchain_receipt
from langchain_idemcore._receipt import receipt_payload
from tests.conftest import make_result


def test_verify_helper_uses_sdk_and_open_verifier(monkeypatch):
    result = make_result()
    payload = receipt_payload(result)
    message = SimpleNamespace(content=result.text, response_metadata=payload, messages=result.messages)

    calls = {}

    def fake_verify_receipt(receipt, **kwargs):
        calls["verify"] = {"receipt": receipt, **kwargs}
        return VerificationResult(
            ok=True,
            levels={"L1": LevelResult(level="L1", ok=True)},
        )

    monkeypatch.setattr("langchain_idemcore.verify.verify_receipt", fake_verify_receipt)

    # Earlier log format: checked by idemcore.verify_receipt (L2) only.
    log_text = "0 0 0123456789abcdef 0123456789abcdef\n"
    bundle = verify_langchain_receipt(message, log_text=log_text)
    assert bundle.ok is True
    assert bundle.receipt_id == result.receipt_id
    assert calls["verify"]["receipt"]["receipt_id"] == result.receipt_id
    assert calls["verify"]["log_text"] == log_text
    assert calls["verify"]["salt"] == result.salt
    assert calls["verify"]["output_text"] == result.text
    assert bundle.log_ok is None

    # Format v2 log: also checked by the open verifier when it is installed.
    core = pytest.importorskip("idemcore_verify.core")
    v2 = core.format_v2_log([(0, 0, "a" * 64, "b" * 64), (0, 1, "c" * 64, "d" * 64)])
    bundle = verify_langchain_receipt(message, log_text=v2)
    assert bundle.log_ok is True, bundle.log_errors
    assert bundle.log_details["n_positions"] == 2
    bad = v2.replace("a" * 64, "e" * 64)
    assert verify_langchain_receipt(message, log_text=bad).ok is False


def test_verify_helper_requires_a_receipt():
    with pytest.raises(ValueError, match="No Idemcore receipt"):
        verify_langchain_receipt({"foo": "bar"})
