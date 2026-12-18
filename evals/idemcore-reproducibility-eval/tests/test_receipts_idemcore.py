# SPDX-License-Identifier: Apache-2.0
"""Receipt checks through the real `inspect-idemcore` provider against a local fake API.

The fake signs receipts with an ephemeral Ed25519 key; the tests pass that public key
through a keys file, so no live key, network or GPU is needed.

The public `idemcore` SDK rejects an Idemcore response that carries no receipt
("response carried no receipt"), so a missing receipt can reach the scorer from a
provider that returns answers without receipts. That case is covered with a mock model
whose outputs carry `metadata["idemcore"]` receipts on some passes.
"""
from __future__ import annotations

import json

import pytest
from inspect_ai import eval as inspect_eval

pytest.importorskip("inspect_idemcore")

from conftest import mock_model, out
from fake_idemcore import PUBLIC_JWK, FakeIdemcore

from idemcore_reproducibility_eval import task as task_mod
from idemcore_reproducibility_eval.report import build_report
from idemcore_reproducibility_eval.task import idemcore_reproducibility


@pytest.fixture
def fake(monkeypatch):
    monkeypatch.setenv("IDEMCORE_API_KEY", "ick_test_key")
    with FakeIdemcore() as f:
        yield f


@pytest.fixture
def keys_file(tmp_path):
    p = tmp_path / "keys.json"
    p.write_text(json.dumps({"keys": [PUBLIC_JWK]}))
    return str(p)


def run(fake, tmp_path, **task_args):
    logs = inspect_eval(
        idemcore_reproducibility(**task_args),
        model="idemcore/test-model",
        model_base_url=fake.base_url,
        log_dir=str(tmp_path / "logs"),
        display="none",
    )
    return logs[0], build_report(logs[0])


def ok(log):
    assert log.status == "success", log.error
    return build_report(log)


def test_receipts_present_and_verified(fake, keys_file, tmp_path):
    rep = ok(run(fake, tmp_path, passes=3, keys_file=keys_file)[0])
    s = rep["summary"]
    assert s["bit_exact_pass_rate"] == 1.0
    assert s["receipt_verified_rate"] == 1.0
    assert s["receipt_checked_passes"] == 36
    assert len(fake.requests) == 36
    assert all(x["receipt_mode"] == "checked" and x["receipts_all_verified"] for x in rep["samples"])
    assert all(row["receipt_id"] for x in rep["samples"] for row in x["digest_table"])


def test_disclosure_check_binds_prompt_and_answer(fake, keys_file, tmp_path):
    rep = ok(run(fake, tmp_path, passes=2, keys_file=keys_file, check_disclosure=True)[0])
    assert rep["summary"]["receipt_verified_rate"] == 1.0


def test_tampered_receipt_fails_verification(fake, keys_file, tmp_path):
    fake.tamper_receipt = True
    rep = ok(run(fake, tmp_path, passes=2, keys_file=keys_file)[0])
    assert rep["summary"]["bit_exact_pass_rate"] == 1.0
    assert rep["summary"]["receipt_verified_rate"] == 0.0
    assert all(x["receipt_status_counts"] == {"invalid": 2} for x in rep["samples"])


def test_untrusted_key_fails_verification(fake, tmp_path):
    rep = ok(run(fake, tmp_path, passes=2)[0])  # bundled keys do not include the ephemeral test key
    assert rep["summary"]["receipt_verified_rate"] == 0.0


def test_provider_without_receipt_fails_closed(fake, keys_file, tmp_path):
    fake.drop_receipt = True
    log, _ = run(fake, tmp_path, passes=2, keys_file=keys_file)
    assert log.status == "error"
    assert "receipt" in (log.error.message if log.error else "")


def test_divergence_and_receipts_reported_separately(fake, keys_file, tmp_path):
    fake.diverge_every = 2
    rep = ok(run(fake, tmp_path, passes=4, keys_file=keys_file)[0])
    assert rep["summary"]["bit_exact_pass_rate"] == 0.0
    assert rep["summary"]["receipt_verified_rate"] == 1.0
    assert all(x["distinct_digests"] == 2 for x in rep["samples"])


# ------------------------------------------------ missing receipts from a non-Idemcore provider
@pytest.fixture
def stub_verifier(monkeypatch):
    def factory(keys=None, check_disclosure=False):
        return lambda record: (record["receipt"].get("good") is True, ["stub: invalid"])
    monkeypatch.setattr(task_mod, "default_verifier", factory)


def partial_receipt_model():
    seen = {}

    def fn(messages, tools, tool_choice, config):
        k = messages[-1].text
        seen[k] = seen.get(k, 0) + 1
        if seen[k] == 2:
            return out("same answer")  # no receipt on pass 1
        return out("same answer", {"idemcore": {"receipt_id": "r", "receipt": {"receipt_id": "r", "good": True}}})

    return mock_model(fn)


def run_mock(model, tmp_path, **task_args):
    logs = inspect_eval(idemcore_reproducibility(**task_args), model=model, log_dir=str(tmp_path / "logs"), display="none")
    return ok(logs[0])


def test_missing_receipt_on_some_passes_auto(stub_verifier, tmp_path):
    rep = run_mock(partial_receipt_model(), tmp_path, passes=3)
    assert rep["summary"]["bit_exact_pass_rate"] == 1.0
    assert rep["summary"]["receipt_verified_rate"] == pytest.approx(24 / 36)
    assert all(x["receipt_status_counts"] == {"missing": 1, "verified": 2} for x in rep["samples"])


def test_missing_receipt_required_policy_without_any_receipt(stub_verifier, tmp_path):
    rep = run_mock(mock_model(lambda m, t, c, g: out("x")), tmp_path, passes=2, receipt_policy="required")
    assert rep["summary"]["receipt_verified_rate"] == 0.0
    assert all(x["receipt_status_counts"] == {"missing": 2} for x in rep["samples"])


def test_invalid_receipt_from_mock_provider(stub_verifier, tmp_path):
    m = mock_model(lambda m, t, c, g: out("x", {"idemcore": {"receipt": {"receipt_id": "z", "good": False}}}))
    rep = run_mock(m, tmp_path, passes=2)
    assert rep["summary"]["receipt_verified_rate"] == 0.0
    assert all(x["receipt_status_counts"] == {"invalid": 2} for x in rep["samples"])


def test_receipt_policy_off(stub_verifier, tmp_path):
    m = mock_model(lambda m, t, c, g: out("x", {"idemcore": {"receipt": {"good": False}}}))
    rep = run_mock(m, tmp_path, passes=2, receipt_policy="off")
    assert rep["summary"]["receipt_verified_rate"] is None
