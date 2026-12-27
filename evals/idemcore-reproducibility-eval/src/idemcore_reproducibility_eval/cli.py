# SPDX-License-Identifier: Apache-2.0
"""Reproducible command-line harness: `idemcore-repro-eval run|report`."""
from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from .analysis import DEFAULT_PASSES
from .report import format_table, write_report


def _run(a: argparse.Namespace) -> int:
    from inspect_ai import eval as inspect_eval

    from .task import idemcore_reproducibility

    task_args = {"passes": a.passes, "max_tokens": a.max_tokens, "temperature": a.temperature,
                 "receipt_policy": a.receipt_policy, "check_disclosure": a.check_disclosure}
    if a.seed is not None:
        task_args["seed"] = a.seed
    if a.keys_file:
        task_args["keys_file"] = a.keys_file
    model_args = {}
    if a.receipt_log:
        model_args["receipt_log"] = a.receipt_log
    logs = inspect_eval(
        idemcore_reproducibility(**task_args),
        model=a.model,
        model_args=model_args,
        log_dir=a.log_dir,
        max_connections=a.max_connections,
        display="plain" if not a.quiet else "none",
    )
    log = logs[0]
    if log.status != "success":
        print(f"eval status: {log.status}", file=sys.stderr)
        return 2
    out = Path(a.report or (Path(a.log_dir) / "reproducibility_report.json"))
    rep = write_report(log.location, out)
    print(format_table(rep))
    print(f"report: {out}")
    print(f"log: {log.location}")
    return 0


def _report(a: argparse.Namespace) -> int:
    rep = write_report(a.log, a.report)
    print(format_table(rep))
    print(f"report: {a.report}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="idemcore-repro-eval",
                                description="Multi-pass bit-exact reproducibility and receipt verification eval.")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run the eval against a model and write the report")
    r.add_argument("--model", required=True, help="Inspect model id, e.g. idemcore/<id>, openai/<id>, mockllm/model")
    r.add_argument("--passes", type=int, default=DEFAULT_PASSES)
    r.add_argument("--max-tokens", type=int, default=512)
    r.add_argument("--temperature", type=float, default=0.0)
    r.add_argument("--seed", type=int, default=None)
    r.add_argument("--receipt-policy", choices=["auto", "required", "off"], default="auto")
    r.add_argument("--keys-file", default=None)
    r.add_argument("--check-disclosure", action="store_true")
    r.add_argument("--receipt-log", default=None, help="inspect-idemcore receipt log path (idemcore provider)")
    r.add_argument("--log-dir", default="./logs")
    r.add_argument("--report", default=None)
    r.add_argument("--max-connections", type=int, default=1)
    r.add_argument("--quiet", action="store_true")
    r.set_defaults(fn=_run)
    q = sub.add_parser("report", help="rebuild the report from an existing eval log")
    q.add_argument("log")
    q.add_argument("--report", default="reproducibility_report.json")
    q.set_defaults(fn=_report)
    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
