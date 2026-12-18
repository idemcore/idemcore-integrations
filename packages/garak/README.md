# Idemcore Generator for NVIDIA garak

Staging package for the upstream `NVIDIA/garak` `idemcore` generator module,
unit tests, and Sphinx documentation snippet.

## Overview

`IdemcoreGenerator` extends `garak.generators.openai.OpenAICompatible` to run
NVIDIA `garak` vulnerability scans and red-team probes against Idemcore's
OpenAI-compatible API with deterministic defaults (`temperature=0.0`, `seed=0`)
and non-intrusive cryptographic receipt metadata capture.

- **Environment variable:** `IDEMCORE_API_KEY`
- **Default API URI:** `https://api.idemcore.net/v1`
- **Generator family:** `Idemcore`
- **Default class:** `IdemcoreGenerator`
- **Receipt capture:** Inspects `x-idemcore-receipt`,
  `x-idemcore-receipt-sha256`, and `x-idemcore-receipt-id` HTTP response
  headers as well as JSON body receipt fields (`idemcore_receipt`, `receipt`,
  `idemcore.receipt`), exposing records via `generator.last_receipt` and
  `generator.receipts` while keeping garak's `List[Union[Message, None]]`
  return contract intact.

## CLI Usage (once installed in `garak`)

```bash
export IDEMCORE_API_KEY="idem_..."
garak --target_type idemcore --target_name <model-id> --probes dan
```

Custom endpoint override via generator options:

```bash
garak \
  --target_type idemcore \
  --target_name <model-id> \
  --generator_options '{"idemcore": {"IdemcoreGenerator": {"uri": "https://api.idemcore.net/v1", "temperature": 0.0, "seed": 42}}}'
```

## Upstream `NVIDIA/garak` Placement

The files under `upstream/` mirror the exact directory layout of `NVIDIA/garak`:

| Staged file in this package | Target path in `NVIDIA/garak` |
| --- | --- |
| `upstream/garak/generators/idemcore.py` | `garak/generators/idemcore.py` |
| `upstream/tests/generators/test_idemcore.py` | `tests/generators/test_idemcore.py` |
| `upstream/docs/source/generators/idemcore.rst` | `docs/source/generators/idemcore.rst` |
| `upstream/docs/source/index_generators.rst` | `docs/source/index_generators.rst` (adds `generators/idemcore` in alphabetical order) |

The staged `upstream/docs/source/index_generators.rst` is upstream's file with
`generators/idemcore` added in alphabetical order, so it can replace
`docs/source/index_generators.rst` directly.

## Running Tests Locally

```bash
pytest packages/garak/tests
```

All unit tests run offline using mocked HTTP transports with zero live API calls.
