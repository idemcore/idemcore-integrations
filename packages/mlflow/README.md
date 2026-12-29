# idemcore-mlflow

MLflow tracing and experiment tracking integration for Idemcore inference. `idemcore-mlflow` logs Idemcore chat completions to MLflow runs and traces, records Idemcore signed-receipt tags and span attributes, and logs a numeric receipt verification metric.

- Sync and async calls through `httpx` to `https://api.idemcore.net/v1/chat/completions`.
- `temperature=0.0` is enforced on every request.
- Hosted models: `qwen3-30b-a3b-fp8` (default), `qwen3-coder-30b-a3b-fp8`, `qwen3-vl-30b-a3b-fp8`.
- Thread-safe `ReceiptLedger`, optional JSONL `receipt_log_path`, offline Ed25519 + canonical SHA-256 `verify_receipt()`.
- Works with the `mlflow` module, an `MlflowClient`, or any duck-typed object with `set_tag`/`set_tags` and `log_metric`; without one, a small built-in in-memory `FallbackMlflowClient` keeps the same API.

## Install

```bash
pip install idemcore-mlflow
pip install "idemcore-mlflow[mlflow]"   # with MLflow (mlflow>=2.14)
```

Set your API key in `IDEMCORE_API_KEY` (or pass `api_key=`).

## Quickstart with MLflow

```python
import mlflow

from idemcore_mlflow import IdemcoreMlflowClient

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("idemcore-eval")

client = IdemcoreMlflowClient(mlflow=mlflow)

with mlflow.start_run(run_name="receipt-check"):
    result = client.chat("Summarize the release notes.")
    print(result.content, result.receipt_verified)

# Async
import asyncio


async def main():
    async with IdemcoreMlflowClient(mlflow=mlflow) as client:
        result = await client.achat("Hello", model="qwen3-vl-30b-a3b-fp8")
        print(result.content)


asyncio.run(main())
```

Each call opens an MLflow trace span (`idemcore.chat`) when `mlflow.start_span` is available, writes the receipt tags to the active run, sets the same values as span attributes, and logs the `idemcore_receipt_verified` metric. Pass an existing span with `client.chat(..., span=span)` to record on it instead.

## Quickstart with FallbackMlflowClient

```python
from idemcore_mlflow import FallbackMlflowClient, IdemcoreMlflowClient

tracker = FallbackMlflowClient()
client = IdemcoreMlflowClient(mlflow=tracker)

with tracker.start_run(run_name="offline"):
    result = client.chat("Hello")
    print(tracker.tags)
    print(tracker.metrics)
```

The fallback keeps runs, tags, metrics, artifacts, and spans in memory, so it also works in tests without MLflow installed.

## Record a receipt yourself

```python
import mlflow

from idemcore_mlflow import record_receipt_in_mlflow

with mlflow.start_run():
    check = record_receipt_in_mlflow(
        mlflow, result.receipt, receipt_sha256=result.receipt_sha256, log_artifact=True
    )
    print(check.valid, check.reason)
```

`record_receipt_in_mlflow` returns the `ReceiptVerificationResult`. Pass `span=` to write span attributes, or `run_id=` when using an `MlflowClient`.

## Verify a receipt offline

```python
from idemcore_mlflow import verify_receipt

check = verify_receipt(result.receipt, expected_sha256=result.receipt_sha256)
print(check.valid, check.reason, check.key_id)
```

- `verify_receipts=True` (default): records the tags, span attributes, and the `idemcore_receipt_verified` metric.
- `strict_receipts=True`: still records the failed tags and the `0.0` metric, marks the span with status `ERROR`, then raises `IdemcoreReceiptError`.
- `public_key=`: use your own Ed25519 public key instead of the bundled Idemcore production keys.
- `receipt_log_path="receipts.jsonl"`: append one JSON line per call with the receipt and its verification outcome.
- `log_artifact=True`: also log the canonical receipt payload as `receipts/<sha256>.json`.

```python
client = IdemcoreMlflowClient(
    mlflow=mlflow,
    strict_receipts=True,
    log_artifact=True,
    receipt_log_path="receipts.jsonl",
)
```

## Tags, span attributes, metrics, and artifacts

| Run tag / span attribute | Meaning |
| --- | --- |
| `idemcore.receipt.present` | `true` when the response carried a receipt, otherwise `false` |
| `idemcore.receipt.sha256` | Canonical SHA-256 digest of the receipt |
| `idemcore.receipt.verified` | `true` or `false` from offline verification |
| `idemcore.receipt.key_id` | Receipt signing key id, when present |
| `idemcore.receipt.reason` | Failure reason, recorded when verification fails (for example `missing_receipt`, `invalid_signature`, `sha256_mismatch`) |

| Metric | Value |
| --- | --- |
| `idemcore_receipt_verified` | `1.0` when the receipt verifies; `0.0` when it is missing, malformed, or tampered |

| Artifact (optional) | Content |
| --- | --- |
| `receipts/<sha256>.json` | Canonical receipt payload without the raw signature and embedded public key; written when the receipt is present and the digest is valid |

Spans also carry `gen_ai.request.model`, `gen_ai.request.temperature`, `gen_ai.response.model`, `gen_ai.response.id`, and token usage attributes.

API keys, authorization headers, receipt signatures, public keys, and internal compute fields are never written to MLflow run tags, span attributes, metrics, or artifacts.

## Supported models

| Model | Notes |
| --- | --- |
| `qwen3-30b-a3b-fp8` | Default model |
| `qwen3-coder-30b-a3b-fp8` | Supported |
| `qwen3-vl-30b-a3b-fp8` | Supported |

## Development

```bash
pip install -e ".[dev]"
pytest
ruff check .
ruff format --check .
python -m build
```

## Receipt verification keys

Receipt verification follows the Idemcore SDK. It accepts the `r1`, `r2` and `r6-draft` receipt formats and checks the Ed25519 signature over the `idemcore-receipt/r1` domain and the canonical receipt body. By default it trusts the bundled Idemcore production public keys. Pass `public_key` to trust your own key instead.

## License

Apache-2.0
