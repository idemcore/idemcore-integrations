# SPDX-License-Identifier: Apache-2.0
"""Task file entry point: `inspect eval reproducibility_eval.py@idemcore_reproducibility`.

Inspect finds `@task` functions declared in the file it loads, so the task is declared
here and delegates to the implementation in the installed package.
"""
from inspect_ai import Task, task

from idemcore_reproducibility_eval import task as _impl


@task
def idemcore_reproducibility(
    passes: int = _impl.DEFAULT_PASSES,
    suite: str = _impl.SUITE_VERSION,
    max_tokens: int | None = 512,
    temperature: float | None = 0.0,
    seed: int | None = None,
    system_message: str | None = None,
    receipt_policy: str = "auto",
    keys_file: str | None = None,
    check_disclosure: bool = False,
) -> Task:
    """Multi-pass bit-exact reproducibility and receipt verification (see package docs)."""
    return _impl.idemcore_reproducibility(
        passes=passes, suite=suite, max_tokens=max_tokens, temperature=temperature, seed=seed,
        system_message=system_message, receipt_policy=receipt_policy, keys_file=keys_file,
        check_disclosure=check_disclosure,
    )
