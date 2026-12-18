#!/usr/bin/env bash
# Run the staged Idemcore connector tests against an aiverify-evals-toolkit checkout.
# Usage: ./run_upstream_tests.sh /path/to/aiverify-evals-toolkit [python-with-toolkit-deps]
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
UPSTREAM="${1:?usage: $0 /path/to/aiverify-evals-toolkit [python]}"
PY="${2:-python3}"
CORE="$UPSTREAM/moonshot_core"
ADAPTER_DST="$CORE/src/adapters/connector/idemcore_adapter.py"
TEST_DST="$CORE/tests/adapters/connector/test_idemcore_adapter.py"
for f in "$ADAPTER_DST" "$TEST_DST"; do
  if [ -e "$f" ]; then
    echo "Refusing to overwrite existing $f" >&2
    exit 2
  fi
done
trap 'rm -f "$ADAPTER_DST" "$TEST_DST"' EXIT
cp "$HERE/upstream/moonshot_core/src/adapters/connector/idemcore_adapter.py" "$ADAPTER_DST"
cp "$HERE/upstream/moonshot_core/tests/adapters/connector/test_idemcore_adapter.py" "$TEST_DST"
cd "$CORE"
"$PY" -m pytest -q -p no:cacheprovider tests/adapters/connector/test_idemcore_adapter.py
"$PY" -m pytest -q -p no:cacheprovider tests/adapters/connector/
