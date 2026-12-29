# idemcore-braintrust

Braintrust experiment, eval logging, and tracing integration for [Idemcore](https://idemcore.net) deterministic inference with offline Ed25519 signed receipt verification.

## Features

- **Sync and async client**: `IdemcoreBraintrustClient` provides `chat()` and `achat()` over `httpx`, calling `https://api.idemcore.net/v1/chat/completions` with `temperature=0.0` enforced.
- **Duck-typed Braintrust support**: Works with a Braintrust `Experiment` (`braintrust.init`), `Logger` (`braintrust.init_logger`), or `Span`, and with the built-in in-memory `FallbackBraintrustClient` for offline tests without installing `braintrust`.
- **Receipt metadata & scores**: Records `idemcore.receipt.present`, `idemcore.receipt.sha256`, `idemcore.receipt.verified`, `idemcore.receipt.key_id` (and `idemcore.receipt.reason` on failure) in span or eval metadata, plus numeric score `idemcore_receipt_verified` (`1.0` when verified, `0.0` when missing, malformed, or tampered).
- **Optional redacted receipt attachment**: When `attach_receipts=True`, attaches the canonical receipt JSON as `receipts/<sha256>.json` under the `idemcore_receipt` output field, omitting raw signatures, embedded public keys, credentials, and internal compute fields.
- **Fail-closed strict mode**: With `strict_receipts=True`, records failed metadata and `idemcore_receipt_verified=0.0` before raising `IdemcoreReceiptError`.
- **Offline verification & ledger**: Thread-safe `ReceiptLedger`, optional JSONL `receipt_log_path`, and standalone `verify_receipt()` using Ed25519 and canonical SHA-256.

## Installation

```bash
pip install idemcore-braintrust
```

To install with the optional Braintrust SDK extra:

```bash
pip install "idemcore-braintrust[braintrust]"
```

## Quickstart with Braintrust

```python
import os
import braintrust
from idemcore_braintrust import IdemcoreBraintrustClient

logger = braintrust.init_logger(project="idemcore-eval")
# Or use an experiment: experiment = braintrust.init(project="idemcore-eval")

with IdemcoreBraintrustClient(
    api_key=os.environ["IDEMCORE_API_KEY"],
    model="qwen3-30b-a3b-fp8",
    logger=logger,
    public_key=os.environ.get("IDEMCORE_RECEIPT_PUBLIC_KEY"),
    strict_receipts=True,
    attach_receipts=True,
    receipt_log_path="receipts.jsonl",
) as client:
    result = client.chat("Summarize the deterministic receipt workflow in one sentence.")
    print(result.content)
    print("Receipt verified:", result.receipt_verified)
    print("Receipt SHA-256:", result.receipt_sha256)

logger.flush()
```

Inside a Braintrust eval, pass the current span with `span=...` so each call is logged as a child span of that eval case.

## Offline Quickstart with `FallbackBraintrustClient`

```python
from idemcore_braintrust import FallbackBraintrustClient, record_receipt_in_braintrust

bt = FallbackBraintrustClient(project="offline-check")

outcome = record_receipt_in_braintrust(
    bt,
    receipt,
    public_key=public_key_bytes,
    model="qwen3-30b-a3b-fp8",
    attach_receipt=True,
)
print(outcome.valid, outcome.scores, bt.all_records())
```

## `record_receipt_in_braintrust`

`record_receipt_in_braintrust(target, receipt, ...)` verifies a receipt offline (or accepts a precomputed `verification`) and logs it to any duck-typed Braintrust target. When the target supports `start_span`, a child span named `idemcore.chat` is opened, logged, and closed; otherwise the event is logged on the target itself. Use `start_span=False` to log on the target directly.

## Logged Fields

| Location | Key | Description |
| --- | --- | --- |
| Span / eval metadata | `idemcore.receipt.present` | Boolean indicating whether a receipt was returned |
| Span / eval metadata | `idemcore.receipt.sha256` | Canonical SHA-256 hex digest of the receipt payload |
| Span / eval metadata | `idemcore.receipt.verified` | Boolean Ed25519 + SHA-256 verification status |
| Span / eval metadata | `idemcore.receipt.key_id` | Signing key identifier from the receipt |
| Span / eval metadata | `idemcore.receipt.reason` | Failure reason when verification fails |
| Scores | `idemcore_receipt_verified` | `1.0` when verified; `0.0` when missing, malformed, or tampered |
| Output attachment (optional) | `idemcore_receipt` -> `receipts/<sha256>.json` | Canonical receipt JSON payload with secrets and raw signatures omitted |

The raw signature and embedded public key are kept in the in-memory `ReceiptLedger` and the optional JSONL receipt log for offline verification, and are never written to Braintrust.

## Supported Hosted Models

- `qwen3-30b-a3b-fp8` (default)
- `qwen3-coder-30b-a3b-fp8`
- `qwen3-vl-30b-a3b-fp8`

## Receipt verification keys

Receipt verification follows the Idemcore SDK. It accepts the `r1`, `r2` and `r6-draft` receipt formats and checks the Ed25519 signature over the `idemcore-receipt/r1` domain and the canonical receipt body. By default it trusts the bundled Idemcore production public keys. Pass `public_key` to trust your own key instead.

## License

Apache-2.0. See [LICENSE](LICENSE).
