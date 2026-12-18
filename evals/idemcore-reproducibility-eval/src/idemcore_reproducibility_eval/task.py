# SPDX-License-Identifier: Apache-2.0
"""Inspect AI task: multi-pass bit-exact reproducibility and receipt verification."""
from __future__ import annotations

import json
from importlib import resources
from typing import Any

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import ChatMessageSystem, ChatMessageUser, GenerateConfig, get_model
from inspect_ai.scorer import Metric, SampleScore, Score, Target, metric, scorer
from inspect_ai.solver import Generate, TaskState, solver

from .analysis import (
    DEFAULT_PASSES,
    MIN_PASSES,
    RECEIPT_POLICIES,
    SUITE_VERSION,
    PassRecord,
    analyse_sample,
    classify_receipts,
    default_verifier,
    extract_receipt,
    sha256_text,
)

STORE_KEY = "reproducibility_passes"


def load_suite(version: str = SUITE_VERSION) -> list[dict[str, Any]]:
    """Load the bundled prompt suite (committed in this package, pinned by version)."""
    name = f"prompt_suite_{version}.jsonl"
    text = resources.files(__package__).joinpath("data", name).read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def suite_dataset(version: str = SUITE_VERSION, categories: list[str] | None = None) -> MemoryDataset:
    rows = load_suite(version)
    if categories:
        rows = [r for r in rows if r["category"] in categories]
    return MemoryDataset(
        [Sample(id=r["id"], input=r["input"], metadata={"category": r["category"], "suite": version}) for r in rows],
        name=f"idemcore-reproducibility-suite-{version}",
    )


def _request_messages(state: TaskState, system_message: str | None) -> list[Any]:
    msgs = list(state.messages)
    if system_message and not (msgs and isinstance(msgs[0], ChatMessageSystem)):
        msgs = [ChatMessageSystem(content=system_message)] + msgs
    return msgs


@solver
def repeated_passes(
    passes: int = DEFAULT_PASSES,
    max_tokens: int | None = 512,
    temperature: float | None = 0.0,
    seed: int | None = None,
    system_message: str | None = None,
):
    """Send the identical request `passes` times with Inspect's response cache disabled."""
    if passes < MIN_PASSES:
        raise ValueError(f"passes must be >= {MIN_PASSES}")

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        model = get_model()
        msgs = _request_messages(state, system_message)
        cfg = GenerateConfig(temperature=temperature, max_tokens=max_tokens, seed=seed, cache=False)
        records: list[dict[str, Any]] = []
        last = None
        for i in range(passes):
            out = await model.generate(msgs, config=cfg, cache=False)
            receipt, rid, disc = extract_receipt(out.metadata)
            completion = out.completion
            records.append({
                "index": i,
                "completion": completion,
                "digest": sha256_text(completion),
                "stop_reason": out.choices[0].stop_reason if out.choices else None,
                "receipt": receipt,
                "receipt_id": rid,
                "disclosure": disc,
            })
            last = out
        state.store.set(STORE_KEY, records)
        state.metadata["request_messages"] = [
            {"role": m.role, "content": m.text} for m in msgs if isinstance(m, (ChatMessageSystem, ChatMessageUser)) or hasattr(m, "text")
        ]
        if last is not None:
            state.output = last
            if msgs and state.messages[: len(msgs)] != msgs:
                state.messages = msgs + state.messages[len(state.messages):]
        return state

    return solve


# ---------------------------------------------------------------- metrics
def _vals(scores: list[SampleScore], key: str) -> list[Any]:
    return [s.score.metadata.get(key) if s.score.metadata else None for s in scores]


@metric
def bit_exact_pass_rate() -> Metric:
    """Share of prompts whose passes are all byte-identical."""
    def m(scores: list[SampleScore]) -> float:
        v = [1.0 if x else 0.0 for x in _vals(scores, "bit_exact")]
        return sum(v) / len(v) if v else 0.0
    return m


@metric
def receipt_verified_rate() -> Metric:
    """Share of checked passes whose receipt verified (0.0 when no receipts were checked)."""
    def m(scores: list[SampleScore]) -> float:
        ok = tot = 0
        for s in scores:
            md = s.score.metadata or {}
            if md.get("receipt_mode") != "checked":
                continue
            counts = md.get("receipt_status_counts") or {}
            ok += int(counts.get("verified", 0))
            tot += sum(int(c) for c in counts.values())
        return ok / tot if tot else 0.0
    return m


@metric
def receipt_checked_passes() -> Metric:
    """Number of passes for which a receipt check was scored."""
    def m(scores: list[SampleScore]) -> float:
        tot = 0
        for s in scores:
            md = s.score.metadata or {}
            if md.get("receipt_mode") == "checked":
                tot += sum(int(c) for c in (md.get("receipt_status_counts") or {}).values())
        return float(tot)
    return m


@metric
def mean_distinct_digests() -> Metric:
    """Mean number of distinct answer digests per prompt (1.0 means every prompt was bit-exact)."""
    def m(scores: list[SampleScore]) -> float:
        v = [float(x) for x in _vals(scores, "distinct_digests") if x is not None]
        return sum(v) / len(v) if v else 0.0
    return m


@scorer(metrics=[bit_exact_pass_rate(), receipt_verified_rate(), receipt_checked_passes(), mean_distinct_digests()])
def reproducibility_scorer(
    receipt_policy: str = "auto",
    keys_file: str | None = None,
    check_disclosure: bool = False,
):
    if receipt_policy not in RECEIPT_POLICIES:
        raise ValueError(f"receipt_policy must be one of {RECEIPT_POLICIES}")
    keys = None
    if keys_file:
        from inspect_idemcore.receipts import load_keys_file  # type: ignore
        keys = load_keys_file(keys_file)
    verifier = default_verifier(keys=keys, check_disclosure=check_disclosure) if receipt_policy != "off" else None

    async def score(state: TaskState, target: Target) -> Score:
        raw = state.store.get(STORE_KEY) or []
        records = [PassRecord(**r) for r in raw]
        mode = classify_receipts(
            records,
            policy=receipt_policy,
            verifier=verifier,
            messages=state.metadata.get("request_messages"),
            check_disclosure=check_disclosure,
        )
        result = analyse_sample(records, mode)
        result["category"] = (state.metadata or {}).get("category")
        value = {
            "bit_exact": 1.0 if result["bit_exact"] else 0.0,
            "receipts_verified": (
                1.0 if result["receipts_all_verified"] else 0.0
            ) if mode == "checked" else -1.0,
        }
        return Score(value=value, answer=records[0].completion if records else "", metadata=result)

    return score


@task
def idemcore_reproducibility(
    passes: int = DEFAULT_PASSES,
    suite: str = SUITE_VERSION,
    max_tokens: int | None = 512,
    temperature: float | None = 0.0,
    seed: int | None = None,
    system_message: str | None = None,
    receipt_policy: str = "auto",
    keys_file: str | None = None,
    check_disclosure: bool = False,
) -> Task:
    """Multi-pass bit-exact reproducibility and receipt verification on a fixed prompt suite.

    Args:
        passes: repeated calls per prompt (>= 2, default 5).
        suite: bundled prompt suite version (default "v1").
        max_tokens: answer length cap sent with every pass (default 512).
        temperature: sent with every pass (default 0.0).
        seed: optional seed sent with every pass (providers that ignore it are unaffected).
        system_message: optional system message prepended to every prompt.
        receipt_policy: "auto" (check receipts when the provider returns them),
            "required" (a missing receipt counts as not verified) or "off".
        keys_file: optional trusted public keys (JWK / JWKS) for receipt checks.
        check_disclosure: also check prompt/answer commitments when disclosure data is present.
    """
    return Task(
        dataset=suite_dataset(suite),
        solver=repeated_passes(passes=passes, max_tokens=max_tokens, temperature=temperature,
                               seed=seed, system_message=system_message),
        scorer=reproducibility_scorer(receipt_policy=receipt_policy, keys_file=keys_file,
                                      check_disclosure=check_disclosure),
        metadata={"suite": suite, "passes": passes},
        version=1,
    )
