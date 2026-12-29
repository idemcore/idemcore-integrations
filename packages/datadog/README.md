# idemcore-datadog

Datadog LLM Observability integration for [Idemcore](https://idemcore.net) deterministic inference with offline Ed25519 signed receipt verification.

## Features

- **Sync and async clients**: `IdemcoreDatadogClient` (`chat()`) and `AsyncIdemcoreDatadogClient` (`chat()` / `achat()`) send chat completions to Idemcore and annotate Datadog LLM Observability spans with the signed receipt proof.
- **Duck-typed Datadog targets**: spans are written to a duck-typed `ddtrace.llmobs.LLMObs` (`LLMObs.llm(model_name=..., model_provider="idemcore", name=..., ml_app=...)`, `LLMObs.annotate(...)`, `LLMObs.submit_evaluation(...)`, `export_span(...)`), to a plain `ddtrace`-style span (`set_tag` / `set_tags`), or to the in-memory `FallbackDatadogLLMObs`.
- **Receipt metadata**: each span carries `idemcore.receipt.present`, `idemcore.receipt.sha256`, `idemcore.receipt.verified`, `idemcore.receipt.key_id`, `idemcore.receipt.id` / `receipt_id`, `chain_digest` (when present in the receipt), `model`, and `verified` (plus `idemcore.receipt.reason` on failure), as annotation metadata and span tags.
- **Evaluation score**: submits the evaluation `idemcore_receipt_verified` with `metric_type="score"`, `1.0` when verified and `0.0` when the receipt is missing, malformed, or tampered.
- **Disabled mode**: `enabled=False` runs Idemcore inference and receipt verification without writing Datadog spans and without requiring `ddtrace` (`NoOpDatadogLLMObs`).
- **Privacy mode**: `privacy_mode=True` redacts prompt and output content in span `input_data` / `output_data` while keeping receipt hashes, verification proofs, and evaluations.
- **Standard-library transport**: HTTP uses `urllib.request` for sync calls and `asyncio.to_thread` for async calls. Custom transport callables can be injected for tests.
- **Zero required runtime dependencies**: the package runs on the Python standard library and never imports `ddtrace`. Ed25519 signature verification uses the optional `cryptography` extra. `ddtrace` is an optional extra.
- **Deterministic decoding**: `temperature=0.0` is enforced; a non-zero `temperature` is rejected.
- **Strict mode**: `strict_receipts=True` annotates the span with failure metadata and submits the `0.0` evaluation, then raises `IdemcoreReceiptError` (fail-closed).
- **Redacted payload**: optionally attaches the redacted canonical receipt as metadata `receipts/<sha256>.json`.
- **Offline verification**: thread-safe `ReceiptLedger`, optional JSONL `receipt_log_path` (for example `receipts.jsonl`), and `verify_receipt()` (Ed25519 signature plus canonical SHA-256).
- **No secret leakage**: `IDEMCORE_API_KEY` is sent in the request authorization header and never written to spans. `DD_API_KEY` is used by `ddtrace` itself and is never written by this package. Metadata drops secret-named keys and redacts configured API key values.

## Installation

```bash
pip install idemcore-datadog
pip install "idemcore-datadog[verify]"  # adds cryptography for Ed25519 signature checks
pip install "idemcore-datadog[datadog]"  # adds ddtrace
```

The `verify` and `crypto` extras both install `cryptography>=42.0`. Without the extra, `verify_receipt()` still computes and checks the canonical SHA-256 with the standard library; when a signature check is requested it returns `valid=False` with the reason `signature_verification_unavailable`.

## Quickstart: Datadog LLM Observability with `IdemcoreDatadogClient`

```python
from ddtrace.llmobs import LLMObs

from idemcore_datadog import IdemcoreDatadogClient

LLMObs.enable(ml_app="my-llm-app")

client = IdemcoreDatadogClient(
    api_key="...",  # or set IDEMCORE_API_KEY
    llmobs=LLMObs,  # duck-typed; omit to keep spans in a FallbackDatadogLLMObs
    ml_app="my-llm-app",
    strict_receipts=True,
    attach_receipts=True,
)

result = client.chat("Explain signed inference receipts.")
print(result.content)
print(result.metadata["idemcore.receipt.sha256"], result.metadata["idemcore_receipt_verified"])
```

When `llmobs` is not given, the client keeps spans in an in-memory `FallbackDatadogLLMObs`, so unit tests run without `ddtrace` and without Datadog credentials.

## In-memory spans with `FallbackDatadogLLMObs`

```python
from idemcore_datadog import FallbackDatadogLLMObs, IdemcoreDatadogClient

obs = FallbackDatadogLLMObs()
client = IdemcoreDatadogClient(llmobs=obs)
client.chat("Hello")
print(obs.spans[0].metadata, obs.evaluations)
```

## Async usage

```python
import asyncio

from idemcore_datadog import AsyncIdemcoreDatadogClient


async def main() -> None:
    async with AsyncIdemcoreDatadogClient(privacy_mode=True) as client:
        result = await client.achat("Hello")
        print(result.content, result.verified)


asyncio.run(main())
```

## Recording receipts with `record_receipt_in_datadog()`

```python
from ddtrace.llmobs import LLMObs

from idemcore_datadog import IdemcoreDatadogClient, record_receipt_in_datadog

client = IdemcoreDatadogClient()
client.chat("Hello", record=False)

record = record_receipt_in_datadog(
    LLMObs,  # or a plain span, or a FallbackDatadogLLMObs
    client.last_receipt,
    attach_receipt=True,
)
print(record["evaluation"]["value"])
```

## Disabled mode

```python
from idemcore_datadog import IdemcoreDatadogClient

client = IdemcoreDatadogClient(enabled=False)
result = client.chat("Hello")  # inference and receipt verification still run; no span is written
print(result.verified)
```

## Span metadata

| Field | Description |
| --- | --- |
| `idemcore.receipt.present` | Whether a receipt was returned |
| `idemcore.receipt.sha256` | Canonical SHA-256 hex digest of the receipt payload |
| `idemcore.receipt.verified` | Ed25519 + SHA-256 verification status |
| `idemcore.receipt.key_id` | Signing key identifier from the receipt |
| `idemcore.receipt.id` / `receipt_id` | Receipt identifier from the receipt |
| `chain_digest` | Chain digest, when present in the receipt |
| `model` | Model that produced the completion |
| `verified` | Same status as `idemcore.receipt.verified` |
| `idemcore.receipt.reason` | Failure reason when verification fails |
| `idemcore_receipt_verified` | Evaluation score: `1.0` when verified, `0.0` otherwise |
| `receipts/<sha256>.json` | Optional redacted canonical receipt payload |

The optional payload stores the canonical receipt payload with the raw signature, the embedded public key, API keys, authorization values, and internal compute fields removed. The raw signature and embedded public key are kept in the in-memory `ReceiptLedger` and the optional JSONL receipt log for offline verification.

## Supported hosted models

- `qwen3-30b-a3b-fp8` (default)
- `qwen3-coder-30b-a3b-fp8`
- `qwen3-vl-30b-a3b-fp8`

## Receipt verification keys

Receipt verification follows the Idemcore SDK. It accepts the `r1`, `r2` and `r6-draft` receipt formats and checks the Ed25519 signature over the `idemcore-receipt/r1` domain and the canonical receipt body. By default it trusts the bundled Idemcore production public keys. Pass `public_key` to trust your own key instead.

## License

Apache-2.0. See [LICENSE](LICENSE).
