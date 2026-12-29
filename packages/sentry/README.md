# idemcore-sentry

Sentry AI monitoring integration for [Idemcore](https://idemcore.net) deterministic inference with offline Ed25519 signed receipt verification.

## Features

- **Sync and async clients**: `IdemcoreSentryClient` (`chat()`) and `AsyncIdemcoreSentryClient` (`chat()` / `achat()`) send chat completions to Idemcore and record Sentry GenAI spans, breadcrumbs, and contexts with the signed receipt proof.
- **Duck-typed Sentry targets**: records are written to the duck-typed `sentry_sdk` module (`start_span(op="gen_ai.chat", name=..., description=...)`, `add_breadcrumb(...)`, `set_context(...)`, `set_tag(...)`, `capture_exception(...)`, `capture_message(...)`), to a `Scope` / `Hub` object, to a plain Sentry span (`set_data` or `set_attribute`, `set_tag`, `set_status`), or to the in-memory `FallbackSentryHub`.
- **GenAI span data**: each span carries `gen_ai.system` (`"idemcore"`), `gen_ai.operation.name` (`"chat"`), `gen_ai.request.model`, `gen_ai.response.model`, and `gen_ai.usage.*` token counts.
- **Receipt metadata**: each span carries `idemcore.receipt.present`, `idemcore.receipt.sha256`, `idemcore.receipt.verified`, `idemcore.receipt.key_id`, `idemcore.receipt.id` / `receipt_id`, `chain_digest` (when present in the receipt), `model`, and `verified` (plus `idemcore.receipt.reason` on failure), as span data, span tags, breadcrumb data, and the `idemcore_receipt` context.
- **Span status**: `ok` when the receipt is verified, `data_loss` when a present receipt fails verification, and `internal_error` when the receipt is missing.
- **Breadcrumbs**: category `gen_ai.idemcore`, level `info` when verified, `warning` when the receipt is missing or fails verification, and `error` on a failed call.
- **Disabled mode**: `enabled=False` runs Idemcore inference and receipt verification without writing Sentry spans, breadcrumbs, or contexts and without requiring `sentry-sdk` (`NoOpSentryHub`).
- **Privacy mode**: `privacy_mode=True` redacts prompt and output content in span data while keeping receipt hashes, proofs, and the verification status.
- **Standard-library transport**: HTTP uses `urllib.request` for sync calls and `asyncio.to_thread` for async calls. Custom transport callables can be injected for tests.
- **Zero required runtime dependencies**: the package runs on the Python standard library and never imports `sentry_sdk`. Ed25519 signature verification uses the optional `cryptography` extra. `sentry-sdk` is an optional extra.
- **Deterministic decoding**: `temperature=0.0` is enforced; a non-zero `temperature` is rejected.
- **Strict mode**: `strict_receipts=True` records the failure span data, a warning breadcrumb, and the context, then raises `IdemcoreReceiptError` (fail-closed).
- **Redacted payload**: optionally attaches the redacted canonical receipt as span data `receipts/<sha256>.json`.
- **Offline verification**: thread-safe `ReceiptLedger`, optional JSONL `receipt_log_path` (for example `receipts.jsonl`), and `verify_receipt()` (Ed25519 signature plus canonical SHA-256).
- **No secret leakage**: `IDEMCORE_API_KEY` is sent in the request authorization header and never written to Sentry. `SENTRY_DSN` is used by `sentry-sdk` itself and is never written by this package. Metadata drops secret-named keys (including DSN keys) and redacts configured secret values.

## Installation

```bash
pip install idemcore-sentry
pip install "idemcore-sentry[verify]"  # adds cryptography for Ed25519 signature checks
pip install "idemcore-sentry[sentry]"  # adds sentry-sdk
```

The `verify` and `crypto` extras both install `cryptography>=42.0`. Without the extra, `verify_receipt()` still computes and checks the canonical SHA-256 with the standard library; when a signature check is requested it returns `valid=False` with the reason `signature_verification_unavailable`.

## Quickstart: Sentry AI monitoring with `IdemcoreSentryClient`

```python
import sentry_sdk

from idemcore_sentry import IdemcoreSentryClient

sentry_sdk.init(traces_sample_rate=1.0)  # configure the DSN through your Sentry setup

client = IdemcoreSentryClient(
    api_key="...",  # or set IDEMCORE_API_KEY
    sentry=sentry_sdk,  # duck-typed; omit to keep records in a FallbackSentryHub
    strict_receipts=True,
    attach_receipts=True,
)

result = client.chat("Explain signed inference receipts.")
print(result.content)
print(result.metadata["idemcore.receipt.sha256"], result.metadata["idemcore.receipt.verified"])
```

When `sentry` is not given, the client keeps records in an in-memory `FallbackSentryHub`, so unit tests run without `sentry-sdk` and without a Sentry DSN.

## In-memory records with `FallbackSentryHub`

```python
from idemcore_sentry import FallbackSentryHub, IdemcoreSentryClient

hub = FallbackSentryHub()
client = IdemcoreSentryClient(sentry=hub)
result = client.chat("Hello")

span = hub.spans[0]
print(span.op, span.status)
print(span.data["gen_ai.system"], span.data["idemcore.receipt.sha256"])
print(hub.breadcrumbs[0]["category"], hub.contexts["idemcore_receipt"]["verified"])
```

## Async usage with `AsyncIdemcoreSentryClient`

```python
import asyncio

from idemcore_sentry import AsyncIdemcoreSentryClient


async def main() -> None:
    async with AsyncIdemcoreSentryClient(privacy_mode=True) as client:
        result = await client.achat("Summarize signed receipts.")
        print(result.content, result.verified)


asyncio.run(main())
```

## Recording receipts with `record_receipt_in_sentry()`

```python
import sentry_sdk

from idemcore_sentry import IdemcoreSentryClient, record_receipt_in_sentry

client = IdemcoreSentryClient()
result = client.chat("Hello", record=False)

record = record_receipt_in_sentry(
    sentry_sdk,  # or a Scope / Hub, a plain span, or a FallbackSentryHub
    result.receipt,
    expected_sha256=result.receipt_sha256,
    model=result.model,
    attach_receipt=True,
)
print(record["status"], record["written"])
```

## Disabled (no-op) mode

```python
from idemcore_sentry import IdemcoreSentryClient

client = IdemcoreSentryClient(enabled=False)
result = client.chat("Hello")  # inference and receipt verification still run
print(result.verified)
```

## Privacy mode

```python
from idemcore_sentry import IdemcoreSentryClient

client = IdemcoreSentryClient(privacy_mode=True)
result = client.chat("Sensitive prompt")
assert result.span["data"]["idemcore.input"] == "[redacted]"
```

## Supported models

| Model | Default |
| --- | --- |
| `qwen3-30b-a3b-fp8` | yes |
| `qwen3-coder-30b-a3b-fp8` | no |
| `qwen3-vl-30b-a3b-fp8` | no |

## Offline verification

```python
from idemcore_sentry import IdemcoreSentryClient, verify_receipt

client = IdemcoreSentryClient(receipt_log_path="receipts.jsonl")
client.chat("Hello")

for receipt in client.ledger.receipts:
    outcome = verify_receipt(receipt)
    print(outcome.valid, outcome.reason, outcome.receipt_sha256)
```

## Receipt verification keys

Receipt verification follows the Idemcore SDK. It accepts the `r1`, `r2` and `r6-draft` receipt formats and checks the Ed25519 signature over the `idemcore-receipt/r1` domain and the canonical receipt body. By default it trusts the bundled Idemcore production public keys. Pass `public_key` to trust your own key instead.

## License

Apache-2.0
