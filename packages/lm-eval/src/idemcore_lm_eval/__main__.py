"""Command-line wrapper: registers the Idemcore provider, then runs the lm-eval CLI.

Usage is the same as `lm-eval`, for example::

    idemcore-lm-eval run --model idemcore --model_args model=qwen3-30b-a3b-fp8 --tasks gsm8k
"""

from __future__ import annotations

import sys


def main(argv: list[str] | None = None) -> None:
    """Register `idemcore` and forward arguments to `lm_eval.__main__.cli_evaluate`."""
    from lm_eval.__main__ import cli_evaluate

    import idemcore_lm_eval  # noqa: F401  (registers the "idemcore" model)

    if argv is not None:
        sys.argv = [sys.argv[0], *argv]
    cli_evaluate()


if __name__ == "__main__":  # pragma: no cover
    main()
