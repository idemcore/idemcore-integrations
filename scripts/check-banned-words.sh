#!/usr/bin/env bash
# Fail if docs or source in this repo use words reserved for engine internals.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
# Pattern is assembled so this file itself is not a hit.
PATTERN="$(printf '%s' 'inte''ger|int32|u''int|FNV|fnv|selection table|CDF|fixed''-point|reduc''tion|kern''el|accum''ulation order|float contrast|SI''MD|code path')"
# LICENSE / **/LICENSE are excluded: official Apache-2.0 and GPL-2 texts
# are not project source and the GPL-2 wording trips one of the reserved tokens.
TARGETS=(README.md packages)
if command -v rg >/dev/null 2>&1; then
  if rg -n -i -w --hidden -g '!.git/**' -g '!**/node_modules/**' -g '!**/.venv/**' -g '!**/dist/**' -g '!**/*.egg-info/**' -g '!fixtures/**' -g '!**/fixtures/**' -g '!LICENSE' -g '!**/LICENSE' "$PATTERN" "${TARGETS[@]}"; then
    echo "Banned-word check FAILED." >&2
    exit 1
  fi
else
  if grep -R -n -E -i --exclude-dir=.git --exclude-dir=node_modules --exclude-dir=.venv --exclude-dir=dist "$PATTERN" "${TARGETS[@]}"; then
    echo "Banned-word check FAILED." >&2
    exit 1
  fi
fi
echo "Banned-word check passed: no forbidden terms in repo source or docs."
# Official public r1 test vectors under fixtures/ are excluded: they keep the published field names.
