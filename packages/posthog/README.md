# idemcore-posthog

PostHog LLM Analytics integration for [Idemcore](https://idemcore.net) deterministic inference with offline Ed25519 signed receipt verification.

## Features

- **Sync and async clients**: `IdemcorePostHogClient` (`chat()`) and `AsyncIdemcorePostHogClient` (`chat()` / `achat()`) send chat completions to Idemcore and emit PostHog LLM Analytics `$ai_generation` events.
- **PostHog targets**: events go to a duck-typed `posthog.capture(...)` client or module, to the HTTP `PostHogCaptureClient` (posts to `/capture/`, default host `https://us.i.posthog.com`, configurable), or to the in-memory `FallbackPostHogRecorder`.
- **Receipt properties**: each event carries `idemcore.receipt.present`, `idemcore.receipt.sha256`, `idemcore.receipt.verified`, and `idemcore.receipt.key_id` (plus `idemcore.receipt.reason` on failure) and the numeric score `idemcore_receipt_verified` (`1.0` when verified, `0.0` when missing, malformed, or tampered).
- **Privacy mode**: `privacy_mode=True` omits `$ai_input` and `$ai_output_choices` while keeping trace and span ids, model, provider, HTTP status, receipt hashes, and verification proofs.
- **Standard-library transport**: HTTP uses `urllib.request` for sync calls and `asyncio.to_thread` for async calls. Custom transport callables can be injected for tests.
- **Zero required runtime dependencies**: the package runs on the Python standard library. Ed25519 signature verification uses the optional `cryptography` extra. `posthog` is an optional extra; targets are duck-typed and the package does not import it.
- **Deterministic decoding**: `temperature=0.0` is enforced; a non-zero `temperature` is rejected.
- **Strict mode**: `strict_receipts=True` emits the failed `$ai_generation` event with `idemcore.receipt.verified: false` and `idemcore_receipt_verified: 0.0`, then raises `IdemcoreReceiptError` (fail-closed).
- **Redacted payload**: optionally attaches the redacted canonical receipt as the property `receipts/<sha256>.json`.
- **Offline verification**: thread-safe `ReceiptLedger`, optional JSONL `receipt_log_path` (for example `receipts.jsonl`), and `verify_receipt()` (Ed25519 signature plus canonical SHA-256).
- **No secret leakage**: `IDEMCORE_API_KEY` is sent in the request authorization header and never written to events. `POSTHOG_API_KEY` is sent by `PostHogCaptureClient` as the top-level `api_key` field of the `/capture/` body and never inside event properties. Custom properties drop secret-named keys and redact configured API key values.

## Installation

```bash
pip install idemcore-posthog
pip install "idemcore-posthog[verify]"  # adds cryptography for Ed25519 signature checks
pip install "idemcore-posthog[posthog]"  # adds the posthog SDK
```

The `verify` and `crypto` extras both install `cryptography>=42.0`. Without the extra, `verify_receipt()` still computes and checks the canonical SHA-256 with the standard library; when a signature check is requested it returns `valid=False` with the reason `signature_verification_unavailable`.

## Quickstart: PostHog LLM Analytics with `IdemcorePostHogClient`

```python
from idemcore_posthog import FallbackPostHogRecorder, IdemcorePostHogClient

recorder = FallbackPostHogRecorder()  # or your posthog client / module
client = IdemcorePostHogClient(
    api_key="...",  # or set IDEMCORE_API_KEY
    posthog_client=recorder,
    distinct_id="user-123",
    strict_receipts=True,
    attach_receipts=True,
)

result = client.chat("Explain signed inference receipts.")
print(result.content)
print(result.properties["idemcore.receipt.sha256"], result.properties["idemcore_receipt_verified"])
```

When `posthog_client` is not given and a PostHog project key is available (`posthog_api_key=...` or `POSTHOG_API_KEY`), the client uses `PostHogCaptureClient`. Otherwise it keeps events in a `FallbackPostHogRecorder`.

## HTTP capture with `PostHogCaptureClient`

```python
from idemcore_posthog import IdemcorePostHogClient, PostHogCaptureClient

posthog = PostHogCaptureClient("phc_...", host="https://us.i.posthog.com")
client = IdemcorePostHogClient(posthog_client=posthog)
client.chat("Hello", trace_id="trace-1")
```

## Async usage

```python
import asyncio

from idemcore_posthog import AsyncIdemcorePostHogClient


async def main() -> None:
    async with AsyncIdemcorePostHogClient(privacy_mode=True) as client:
        result = await client.achat("Hello")
        print(result.content, result.verified)


asyncio.run(main())
```

## Recording receipts with `record_receipt_in_posthog()`

```python
import posthog

from idemcore_posthog import IdemcorePostHogClient, record_receipt_in_posthog

client = IdemcorePostHogClient()
client.chat("Hello", record=False)

event = record_receipt_in_posthog(
    posthog,  # any object with capture(...), or a FallbackPostHogRecorder
    client.last_receipt,
    distinct_id="user-123",
    attach_receipt=True,
)
print(event["properties"]["idemcore_receipt_verified"])
```

`FallbackPostHogRecorder` keeps events in memory, so unit tests run without the `posthog` SDK and without network access.

## `$ai_generation` properties

| Property | Description |
| --- | --- |
| `$ai_trace_id` | Trace identifier (generated when not supplied) |
| `$ai_span_id` | Span identifier (generated when not supplied) |
| `$ai_parent_id` | Optional parent span identifier |
| `$ai_model` | Model that produced the completion |
| `$ai_provider` | `"idemcore"` |
| `$ai_input` | Input messages (omitted in privacy mode) |
| `$ai_output_choices` | Output choices (omitted in privacy mode) |
| `$ai_http_status` | HTTP status of the Idemcore response |
| `idemcore.receipt.present` | Whether a receipt was returned |
| `idemcore.receipt.sha256` | Canonical SHA-256 hex digest of the receipt payload |
| `idemcore.receipt.verified` | Ed25519 + SHA-256 verification status |
| `idemcore.receipt.key_id` | Signing key identifier from the receipt |
| `idemcore.receipt.reason` | Failure reason when verification fails |
| `idemcore_receipt_verified` | Score: `1.0` when verified, `0.0` otherwise |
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
