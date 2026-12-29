# idemcore-trulens

TruLens LLM provider and verifiable feedback wrapper for [Idemcore](https://idemcore.net) deterministic inference with offline Ed25519 signed receipt verification.

## Features

- **Sync and async providers**: `IdemcoreTruLensProvider` and `AsyncIdemcoreTruLensProvider` implement the TruLens `OpenAI`-style feedback provider surface, including `_create_chat_completion()`, `relevance()`, `groundedness()`, and `coherence()`.
- **Custom prompt scoring**: `score_prompt()`, `score_custom()`, and the with-reasons helpers `relevance_with_cot_reasons()`, `groundedness_measure_with_cot_reasons()`, `coherence_with_cot_reasons()`, and `score_custom_with_reasons()` return a score in `[0.0, 1.0]` or `(score, details)` with a non-sensitive reason and receipt metadata.
- **Receipt recording**: `record_receipt_in_trulens()` attaches `idemcore.receipt.present`, `idemcore.receipt.sha256`, `idemcore.receipt.verified`, and `idemcore.receipt.key_id` (plus `idemcore.receipt.reason` on failure) and the feedback score `idemcore_receipt_verified` (`1.0` when verified, `0.0` when missing, malformed, or tampered) to duck-typed TruLens records, recorders, dicts, or lists, or to the built-in in-memory `FallbackTruLensRecorder`.
- **Standard-library transport**: HTTP uses `urllib.request` for sync calls and `asyncio.to_thread` for async calls. Custom transport callables can be injected for tests.
- **Zero required runtime dependencies**: the package runs on the Python standard library. Ed25519 signature verification uses the optional `cryptography` extra. `trulens` is an optional extra; the providers are duck-typed and do not import it.
- **Deterministic decoding**: `temperature=0.0` is enforced. A non-zero `temperature` passed directly to `chat_result()` is rejected, and a `temperature` passed by TruLens to `_create_chat_completion()` is overridden to `0.0`.
- **Strict mode**: `strict_receipts=True` records the failed metadata and the `0.0` feedback score, then raises `IdemcoreReceiptError` (fail-closed).
- **Redacted payload**: optionally attaches the redacted canonical receipt as `receipts/<sha256>.json`.
- **Offline verification**: thread-safe `ReceiptLedger`, optional JSONL `receipt_log_path` (for example `receipts.jsonl`), and `verify_receipt()` (Ed25519 signature plus canonical SHA-256).
- **No secret leakage**: `IDEMCORE_API_KEY` is sent in the request authorization header and never written to TruLens records, feedback results, metadata, reasons, or redacted receipts. Raw signatures, embedded public keys, authorization values, and internal compute fields are stripped from recorded data.

## Installation

```bash
pip install idemcore-trulens
pip install "idemcore-trulens[verify]"  # adds cryptography for Ed25519 signature checks
pip install "idemcore-trulens[trulens]"  # adds trulens
```

The `verify` and `crypto` extras both install `cryptography>=42.0`. Without the extra, `verify_receipt()` still computes and checks the canonical SHA-256 with the standard library; when a signature check is requested it returns `valid=False` with the reason `signature_verification_unavailable`.

## Quickstart: TruLens feedback with `IdemcoreTruLensProvider`

```python
from idemcore_trulens import IdemcoreTruLensProvider

provider = IdemcoreTruLensProvider(
    api_key="...",  # or set IDEMCORE_API_KEY
    strict_receipts=True,
    attach_receipts=True,
)

relevance = provider.relevance("What is a receipt?", "A receipt is a signed record.")
groundedness = provider.groundedness(["Receipts are signed with Ed25519."], "Receipts are signed.")
coherence = provider.coherence("Receipts are signed. Verification is offline.")
score, details = provider.relevance_with_cot_reasons("What is a receipt?", "A signed record.")

print(relevance, groundedness, coherence)
print(details["reason"], details["metadata"])
print(provider.ledger.receipts)
```

The provider can be used wherever a TruLens feedback provider object is expected, because it exposes `_create_chat_completion(prompt=..., messages=...)`, `relevance()`, `groundedness()`, and `coherence()`.

## Async usage

```python
import asyncio

from idemcore_trulens import AsyncIdemcoreTruLensProvider


async def main() -> None:
    async with AsyncIdemcoreTruLensProvider(strict_receipts=True) as provider:
        print(await provider.relevance("q", "a"))
        print(await provider.groundedness("source", "statement"))
        print(await provider._create_chat_completion(prompt="hello"))


asyncio.run(main())
```

## Recording receipts in TruLens records

```python
from idemcore_trulens import (
    FallbackTruLensRecorder,
    IdemcoreTruLensProvider,
    record_receipt_in_trulens,
)

provider = IdemcoreTruLensProvider()
provider.relevance("q", "a")

recorder = FallbackTruLensRecorder()
entry = record_receipt_in_trulens(recorder, provider.last_receipt)
print(entry["metadata"], entry["feedback"])

# Duck-typed TruLens records: a dict, or an object with a metadata dict,
# an update_metadata() method, or an add_feedback() method.
record: dict = {}
provider.record_receipt(record)
print(record["idemcore_receipt_verified"])
```

`FallbackTruLensRecorder` keeps records in memory, so unit tests run without `trulens` and without network access.

## Feedback fields

| Field | Description |
| --- | --- |
| `idemcore.receipt.present` | Boolean indicating whether a receipt was returned |
| `idemcore.receipt.sha256` | Canonical SHA-256 hex digest of the receipt payload |
| `idemcore.receipt.verified` | Boolean Ed25519 + SHA-256 verification status |
| `idemcore.receipt.key_id` | Signing key identifier from the receipt |
| `idemcore.receipt.reason` | Failure reason when verification fails |
| `idemcore_receipt_verified` | Feedback score: `1.0` when verified, `0.0` otherwise |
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
