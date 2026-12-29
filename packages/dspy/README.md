# idemcore-dspy

DSPy `BaseLM` wrapper for the [Idemcore](https://idemcore.net) OpenAI-compatible API (`/v1/chat/completions`).

Every call enforces `temperature=0.0` (greedy decoding) and captures the signed Idemcore receipt in a thread-safe `ReceiptLedger`, with an offline Ed25519 `verify_receipt()` helper.

## Installation

```bash
pip install idemcore-dspy
```

## Quick start

```python
import dspy
from idemcore_dspy import IdemcoreLM, verify_receipt

lm = IdemcoreLM(
    model="qwen3-30b-a3b-fp8",
    api_key="ic_live_...",  # or set IDEMCORE_API_KEY
)
dspy.configure(lm=lm)

qa = dspy.Predict("question -> answer")
result = qa(question="What is the capital of France?")
print(result.answer)

# Inspect the signed receipt captured for the turn
receipt = lm.last_receipt
print(receipt)

# Verify offline against the published Ed25519 public key
verification = verify_receipt(receipt, public_key=PUBLIC_KEY_PEM)
assert verification.ok
```

## Supported live models

- `qwen3-30b-a3b-fp8` (default)
- `qwen3-coder-30b-a3b-fp8`
- `qwen3-vl-30b-a3b-fp8`

## Features

- **Native DSPy `BaseLM` integration**: implements DSPy's sync and async engine contracts (`complete` and `stream`), working with `dspy.configure(lm=...)`, `dspy.Predict`, `dspy.ChainOfThought`, `lm(...)`, `await lm.acall(...)`, plus `forward()` / `aforward()` helpers.
- **Greedy decoding enforced**: `temperature` is fixed at `0.0`; non-zero values are rejected at construction, `copy()`, and request time.
- **Thread-safe `ReceiptLedger`**: inspect `lm.last_receipt`, `lm.last_receipt_entry`, `lm.receipts`, `lm.receipt_entries`, or clear with `lm.clear_receipts()`.
- **Offline Ed25519 verification**: `verify_receipt(receipt, public_key=...)` checks canonical JSON SHA-256 and the Ed25519 signature without network access.

## Receipt verification keys

Receipt verification follows the Idemcore SDK. It accepts the `r1`, `r2` and `r6-draft` receipt formats and checks the Ed25519 signature over the `idemcore-receipt/r1` domain and the canonical receipt body. By default it trusts the bundled Idemcore production public keys. Pass `public_key` to trust your own key instead.

## License

Apache-2.0. See [LICENSE](./LICENSE).
