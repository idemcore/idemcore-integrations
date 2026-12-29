# idemcore-wandb

Weights & Biases (W&B) experiment tracking and tracing integration for [Idemcore](https://idemcore.net) deterministic inference with offline Ed25519 signed receipt verification.

## Features

- **Sync and async client**: `IdemcoreWandbClient` provides `chat()` and `achat()` over `httpx`, calling `https://api.idemcore.net/v1/chat/completions` with `temperature=0.0` enforced.
- **Duck-typed W&B support**: Works with the `wandb` module, an active `wandb.Run`, or the built-in in-memory `FallbackWandbClient` for offline tests without installing `wandb`.
- **Receipt metadata & metrics**: Records `idemcore.receipt.present`, `idemcore.receipt.sha256`, `idemcore.receipt.verified`, `idemcore.receipt.key_id` (and `idemcore.receipt.reason` on failure) in run summary, config, and W&B tables, plus numeric metric `idemcore_receipt_verified` (`1.0` when verified, `0.0` when missing, malformed, or tampered).
- **Optional receipt artifacts**: When `log_receipt_artifacts=True`, writes canonical receipt JSON payloads to `receipts/<sha256>.json` inside a W&B `Artifact` (`type="idemcore-receipt"`), omitting raw signatures, embedded public keys, credentials, and internal compute fields.
- **Fail-closed strict mode**: With `strict_receipts=True`, records failed metadata and `idemcore_receipt_verified=0.0` before raising `IdemcoreReceiptError`.
- **Offline verification & ledger**: Thread-safe `ReceiptLedger`, optional JSONL `receipt_log_path`, and standalone `verify_receipt()` using Ed25519 and canonical SHA-256.

## Installation

```bash
pip install idemcore-wandb
```

To install with the optional Weights & Biases SDK extra:

```bash
pip install "idemcore-wandb[wandb]"
```

## Quickstart with Weights & Biases

```python
import os
import wandb
from idemcore_wandb import IdemcoreWandbClient

run = wandb.init(project="idemcore-eval", name="deterministic-run")

with IdemcoreWandbClient(
    api_key=os.environ["IDEMCORE_API_KEY"],
    model="qwen3-30b-a3b-fp8",
    run=run,
    public_key=os.environ.get("IDEMCORE_RECEIPT_PUBLIC_KEY"),
    strict_receipts=True,
    log_receipt_artifacts=True,
    receipt_log_path="receipts.jsonl",
) as client:
    result = client.chat("Summarize the deterministic receipt workflow in one sentence.")
    print(result.content)
    print("Receipt verified:", result.receipt_verified)
    print("Receipt SHA-256:", result.receipt_sha256)

run.finish()
```

## Offline Quickstart with `FallbackWandbClient`

```python
from idemcore_wandb import FallbackWandbClient, record_receipt_in_wandb

wb = FallbackWandbClient()
wb.init(project="offline-check", name="unit-test")

outcome = record_receipt_in_wandb(
    wb,
    receipt,
    public_key=public_key_bytes,
    step=1,
    model="qwen3-30b-a3b-fp8",
    record_table=True,
    log_artifact=True,
)
print(outcome.valid, wb.summary, wb.logs)
```

## Logged Fields

| Location | Key | Description |
| --- | --- | --- |
| Run summary / config / table | `idemcore.receipt.present` | Boolean indicating whether a receipt was returned |
| Run summary / config / table | `idemcore.receipt.sha256` | Canonical SHA-256 hex digest of the receipt payload |
| Run summary / config / table | `idemcore.receipt.verified` | Boolean Ed25519 + SHA-256 verification status |
| Run summary / config / table | `idemcore.receipt.key_id` | Signing key identifier from the receipt |
| Run summary / config / table | `idemcore.receipt.reason` | Failure reason when verification fails |
| Metric (`wandb.log`) | `idemcore_receipt_verified` | `1.0` when verified; `0.0` when missing, malformed, or tampered |
| Table (`wandb.log`) | `idemcore_receipts` | Per-call table rows with step, model, response ID, and receipt fields |
| Artifact (`log_artifact`) | `receipts/<sha256>.json` | Canonical receipt JSON payload with secrets and raw signatures omitted |

## Supported Hosted Models

- `qwen3-30b-a3b-fp8` (default)
- `qwen3-coder-30b-a3b-fp8`
- `qwen3-vl-30b-a3b-fp8`

## Receipt verification keys

Receipt verification follows the Idemcore SDK. It accepts the `r1`, `r2` and `r6-draft` receipt formats and checks the Ed25519 signature over the `idemcore-receipt/r1` domain and the canonical receipt body. By default it trusts the bundled Idemcore production public keys. Pass `public_key` to trust your own key instead.

## License

Apache-2.0. See [LICENSE](LICENSE).
