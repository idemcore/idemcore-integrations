# SPDX-License-Identifier: Apache-2.0
"""End-to-end Inspect runs with mock models: offline, no keys, no GPU."""
from __future__ import annotations

import json

import pytest
from conftest import mock_model, out, prompt_key
from inspect_ai import eval as inspect_eval

from idemcore_reproducibility_eval.report import build_report, format_table
from idemcore_reproducibility_eval.task import idemcore_reproducibility, load_suite


def run(model, tmp_path, **task_args):
    logs = inspect_eval(idemcore_reproducibility(**task_args), model=model, log_dir=str(tmp_path / "logs"), display="none")
    assert logs[0].status == "success", logs[0].error
    return logs[0], build_report(logs[0])


def metrics(log):
    m = {}
    for s in log.results.scores:
        for k, v in s.metrics.items():
            m[k] = v.value
    return m


def test_suite_is_bundled_diverse_and_stable():
    rows = load_suite()
    assert len(rows) == 12
    cats = {r["category"] for r in rows}
    assert cats == {"structured_json", "math_reasoning", "code_generation", "summarization"}
    assert len({r["id"] for r in rows}) == 12
    assert all(r["input"].strip() for r in rows)


def test_deterministic_mock_is_100_percent_bit_exact(tmp_path):
    calls = []

    def fn(messages, tools, tool_choice, config):
        calls.append(prompt_key(messages))
        return out("ANSWER-" + prompt_key(messages))

    log, rep = run(mock_model(fn), tmp_path, passes=4)
    assert rep["summary"]["samples"] == 12
    assert rep["summary"]["bit_exact_pass_rate"] == 1.0
    assert rep["summary"]["receipt_verified_rate"] is None  # mock provider returns no receipts
    assert metrics(log)["bit_exact_pass_rate"] == 1.0
    assert metrics(log)["mean_distinct_digests"] == 1.0
    # cache disabled: every pass is a real call
    assert len(calls) == 12 * 4
    assert all(len(s["digest_table"]) == 4 for s in rep["samples"])


def test_single_bit_divergence_in_one_pass_is_detected(tmp_path):
    seen = {}

    def fn(messages, tools, tool_choice, config):
        k = prompt_key(messages)
        seen[k] = seen.get(k, 0) + 1
        text = "result " + k
        if seen[k] == 3 and messages[-1].text == load_suite()[0]["input"]:
            b = bytearray(text.encode())
            b[0] ^= 0x01
            text = b.decode("latin-1")
        return out(text)

    _, rep = run(mock_model(fn), tmp_path, passes=5)
    bad = [s for s in rep["samples"] if not s["bit_exact"]]
    assert [s["sample_id"] for s in bad] == ["json-01"]
    assert bad[0]["divergences"][0]["pass"] == 2
    assert bad[0]["divergences"][0]["diff_byte_offset"] == 0
    assert rep["summary"]["bit_exact_pass_rate"] == pytest.approx(11 / 12)
    assert "divergence: pass 2" in format_table(rep)


def test_multipass_aggregation_counts_each_prompt(tmp_path):
    seen = {}
    flip_ids = {r["input"]: r["id"] for r in load_suite() if r["category"] == "summarization"}

    def fn(messages, tools, tool_choice, config):
        k = prompt_key(messages)
        seen[k] = seen.get(k, 0) + 1
        if messages[-1].text in flip_ids and seen[k] % 2 == 0:
            return out("B")
        return out("A")

    _, rep = run(mock_model(fn), tmp_path, passes=3)
    assert rep["summary"]["bit_exact_pass_rate"] == pytest.approx(9 / 12)
    assert rep["summary"]["by_category"]["summarization"] == {"samples": 3, "bit_exact": 0}
    assert rep["summary"]["by_category"]["code_generation"] == {"samples": 3, "bit_exact": 3}


def test_passes_must_be_at_least_two():
    with pytest.raises(ValueError):
        idemcore_reproducibility(passes=1)


def test_report_json_roundtrip(tmp_path):
    from idemcore_reproducibility_eval.cli import main

    log, _ = run(mock_model(lambda m, t, c, g: out("x")), tmp_path, passes=2)
    outp = tmp_path / "rep.json"
    assert main(["report", str(log.location), "--report", str(outp)]) == 0
    rep = json.loads(outp.read_text())
    assert rep["summary"]["bit_exact_pass_rate"] == 1.0
    assert len(rep["samples"]) == 12
