# SPDX-License-Identifier: Apache-2.0
"""Build a per-sample digest table and summary from an Inspect eval log."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

SCORER = "reproducibility_scorer"


def _score_meta(sample: Any) -> dict[str, Any] | None:
    scores = getattr(sample, "scores", None) or {}
    for name, sc in scores.items():
        if name.split("/")[-1] == SCORER or SCORER in name:
            return dict(sc.metadata or {})
    return None


def build_report(log: Any) -> dict[str, Any]:
    """Return {"summary": ..., "samples": [...]} from an EvalLog (or a path to one)."""
    if isinstance(log, (str, Path)):
        from inspect_ai.log import read_eval_log
        log = read_eval_log(str(log))
    samples = []
    for s in log.samples or []:
        md = _score_meta(s)
        if md is None:
            continue
        samples.append({
            "sample_id": s.id,
            "category": md.get("category"),
            "passes": md.get("passes"),
            "bit_exact": md.get("bit_exact"),
            "distinct_digests": md.get("distinct_digests"),
            "reference_sha256": md.get("reference_sha256"),
            "receipt_mode": md.get("receipt_mode"),
            "receipts_all_verified": md.get("receipts_all_verified"),
            "receipt_status_counts": md.get("receipt_status_counts"),
            "digest_table": md.get("digest_table"),
            "divergences": md.get("divergences"),
        })
    n = len(samples)
    bit_ok = sum(1 for x in samples if x["bit_exact"])
    r_ok = r_tot = 0
    for x in samples:
        if x["receipt_mode"] == "checked":
            counts = x["receipt_status_counts"] or {}
            r_ok += int(counts.get("verified", 0))
            r_tot += sum(int(c) for c in counts.values())
    by_cat: dict[str, dict[str, int]] = {}
    for x in samples:
        c = by_cat.setdefault(str(x["category"]), {"samples": 0, "bit_exact": 0})
        c["samples"] += 1
        c["bit_exact"] += 1 if x["bit_exact"] else 0
    summary = {
        "model": getattr(log.eval, "model", None),
        "task": getattr(log.eval, "task", None),
        "samples": n,
        "bit_exact_pass_rate": (bit_ok / n) if n else 0.0,
        "receipt_verified_rate": (r_ok / r_tot) if r_tot else None,
        "receipt_checked_passes": r_tot,
        "by_category": by_cat,
    }
    return {"summary": summary, "samples": samples}


def write_report(log: Any, out: str | Path) -> dict[str, Any]:
    rep = build_report(log)
    Path(out).write_text(json.dumps(rep, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    return rep


def format_table(rep: dict[str, Any]) -> str:
    lines = ["sample_id        category          passes  bit_exact  distinct_digests  receipts"]
    for x in rep["samples"]:
        rc = "n/a" if x["receipt_mode"] != "checked" else ("PASS" if x["receipts_all_verified"] else "FAIL")
        lines.append(f"{x['sample_id']!s:<16} {x['category']!s:<17} {x['passes']!s:>6}  "
                     f"{'PASS' if x['bit_exact'] else 'FAIL':<9}  {x['distinct_digests']!s:>14}  {rc}")
        for d in x["divergences"] or []:
            lines.append(f"    divergence: pass {d['pass']} differs from pass {d['reference_pass']} "
                         f"at byte {d['diff_byte_offset']} ({d['pass_sha256'][:12]} vs {d['reference_sha256'][:12]})")
    s = rep["summary"]
    rv = "n/a" if s["receipt_verified_rate"] is None else f"{s['receipt_verified_rate']:.4f}"
    lines.append(f"bit_exact_pass_rate={s['bit_exact_pass_rate']:.4f}  receipt_verified_rate={rv}  "
                 f"receipt_checked_passes={s['receipt_checked_passes']}")
    return "\n".join(lines)
