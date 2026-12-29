# idemcore-inspect-ai

Inspect AI (`inspect-ai`) `ModelAPI` provider for [Idemcore](https://idemcore.net) deterministic inference with signed verifiable receipts.

## Features

- Implements the Inspect AI `ModelAPI` interface and registers it under the provider name `idemcore` through the `inspect_ai` entry-point group, so `inspect eval <task> --model idemcore/qwen3-30b-a3b-fp8` and `get_model("idemcore/qwen3-30b-a3b-fp8")` resolve the provider without a manual import.
- Calls the Idemcore OpenAI-compatible `/v1/chat/completions` endpoint with `temperature=0.0` enforced (greedy decoding), whatever `GenerateConfig` or model argument is supplied.
- Supports Idemcore hosted models:
  - `qwen3-30b-a3b-fp8` (default)
  - `qwen3-coder-30b-a3b-fp8`
  - `qwen3-vl-30b-a3b-fp8`
- Maps Inspect system, user, assistant and tool messages (including text and image content), `ToolInfo` definitions, `ToolChoice`, assistant tool calls, stop reasons and token usage (`ModelUsage`).
- Attaches the signed Idemcore receipt and its `receipt_sha256` to `ModelOutput.metadata["idemcore_receipt"]` when the response carries a receipt.
- Records receipts in a thread-safe `ReceiptLedger` (`model.api.last_receipt`, `model.api.last_receipt_entry`, `model.api.receipts`, `model.api.receipt_entries`, `model.api.clear_receipts()`).
- Includes an offline Ed25519 + canonical SHA-256 `verify_receipt()` helper.

## Installation

```bash
pip install idemcore-inspect-ai
```

## Quick start

Set your Idemcore API key:

```bash
export IDEMCORE_API_KEY=...
```

Run an evaluation with the Inspect CLI:

```bash
inspect eval my_task.py --model idemcore/qwen3-30b-a3b-fp8
```

Or call the model from Python:

```python
import asyncio

from inspect_ai.model import get_model

from idemcore_inspect_ai import verify_receipt

model = get_model("idemcore/qwen3-30b-a3b-fp8")
output = asyncio.run(model.generate("Say hello."))
print(output.completion)

attached = (output.metadata or {}).get("idemcore_receipt")
if attached is not None:
    check = verify_receipt(attached["receipt"], expected_sha256=attached["receipt_sha256"])
    print("Receipt valid:", check.valid)
```

The base URL defaults to `https://api.idemcore.net/v1`. Override it with `base_url=...` in `get_model()` (`-M base_url=...` on the CLI) or with the `IDEMCORE_BASE_URL` environment variable.

## Receipts

Each successful response that carries a signed Idemcore receipt is appended to the provider ledger:

```python
api = model.api
print(len(api.receipts))
entry = api.last_receipt_entry
if entry is not None:
    result = verify_receipt(
        entry.receipt,
        expected_sha256=entry.receipt_sha256,
    )
    print(result.valid, result.reason)
api.clear_receipts()
```

Verification runs offline. It recomputes the canonical SHA-256 digest of the receipt payload (signature fields excluded) and checks the Ed25519 signature against the supplied public key.

## Development

```bash
pip install -e ".[dev]"
pytest -v
ruff check .
ruff format --check .
python -m build
```

## Receipt verification keys

Receipt verification follows the Idemcore SDK. It accepts the `r1`, `r2` and `r6-draft` receipt formats and checks the Ed25519 signature over the `idemcore-receipt/r1` domain and the canonical receipt body. By default it trusts the bundled Idemcore production public keys. Pass `public_key` to trust your own key instead.

## License

Apache-2.0

