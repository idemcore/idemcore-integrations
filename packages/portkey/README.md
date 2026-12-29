# idemcore-portkey

Portkey AI Gateway and observability integration for [Idemcore](https://idemcore.net) deterministic inference with offline Ed25519 signed receipt verification.

## Features

- **Sync and async clients**: `IdemcorePortkeyClient` provides sync `chat()` and `AsyncIdemcorePortkeyClient` provides async `chat()` / `achat()`, with `temperature=0.0` enforced.
- **Standard-library transport**: HTTP uses `urllib.request` for sync calls and `asyncio.to_thread` for async calls. Custom sync or async transport callables can be injected for tests. No third-party HTTP library is required.
- **Zero required runtime dependencies**: the package runs on the Python standard library. Ed25519 signature verification uses the optional `cryptography` extra.
- **Proxy header mode**: routes requests through the Portkey gateway (default `https://api.portkey.ai/v1`, configurable) with `x-portkey-api-key`, `x-portkey-provider: custom`, `x-portkey-custom-host`, `x-portkey-trace-id`, `x-portkey-metadata`, and optional `x-portkey-config` headers.
- **Direct + manual / async feedback mode**: sends requests directly to `https://api.idemcore.net/v1/chat/completions` and records the receipt metadata and feedback after the call through `record_receipt_in_portkey`.
- **Recording targets**: a duck-typed Portkey logger, the HTTP `PortkeyFeedbackClient` / `AsyncPortkeyFeedbackClient` (Portkey `/v1/feedback`), dict or list collectors, and the built-in in-memory `FallbackPortkeyLogger`.
- **Receipt metadata**: records `idemcore.receipt.present`, `idemcore.receipt.sha256`, `idemcore.receipt.verified`, and `idemcore.receipt.key_id` (plus `idemcore.receipt.reason` on failure) in Portkey metadata and feedback.
- **Feedback score**: records `idemcore_receipt_verified` as weighted feedback with `value` `1` when verified and `0` when the receipt is missing, malformed, or tampered, and `weight` `1.0`.
- **Strict mode**: `strict_receipts=True` records the failed metadata and the `0` feedback value, then raises `IdemcoreReceiptError` (fail-closed).
- **Redacted payload**: optionally includes the redacted canonical receipt as `receipts/<sha256>.json`.
- **Offline verification**: thread-safe `ReceiptLedger`, optional JSONL `receipt_log_path`, and `verify_receipt()` (Ed25519 signature plus canonical SHA-256).
- **No secret leakage**: `IDEMCORE_API_KEY` and `PORTKEY_API_KEY` are sent in request headers and never written to Portkey metadata, feedback payloads, logs, or receipts. Raw signatures, embedded public keys, authorization values, and internal compute fields are stripped from recorded data.

## Installation

```bash
pip install idemcore-portkey
pip install "idemcore-portkey[verify]"  # adds cryptography for Ed25519 signature checks
```

The `verify` and `crypto` extras both install `cryptography>=42.0`. Without the extra, `verify_receipt()` still computes and checks the canonical SHA-256 with the standard library; when a signature check is requested it returns `valid=False` with the reason `signature_verification_unavailable`.

## Quickstart: proxy header mode

```python
from idemcore_portkey import FallbackPortkeyLogger, IdemcorePortkeyClient

logger = FallbackPortkeyLogger()

with IdemcorePortkeyClient(
    api_key="...",  # or set IDEMCORE_API_KEY
    portkey_api_key="...",  # or set PORTKEY_API_KEY
    mode="proxy",  # or use_proxy=True, or pass portkey_gateway_url=...
    metadata={"team": "evals"},
    portkey_logger=logger,
    attach_receipts=True,
) as client:
    result = client.chat("Summarize the receipt format.", trace_id="trace-123")
    print(result.content, result.receipt_verified, result.trace_id)
```

In proxy mode the request is sent to the Portkey gateway. `x-portkey-custom-host` carries the Idemcore base URL, and `Authorization: Bearer <IDEMCORE_API_KEY>` authenticates with Idemcore. The trace id is taken from the call, the client default, or generated. User metadata is sanitized before it is placed in the `x-portkey-metadata` JSON header. Receipt metadata is known after the response arrives, so it is written by a post-call record on the logging target, correlated by the trace id. When the gateway returns an `x-portkey-trace-id` response header, that value is used as the trace id.

## Quickstart: direct + manual / async feedback mode

```python
import asyncio
from idemcore_portkey import AsyncIdemcorePortkeyClient


async def main() -> None:
    async with AsyncIdemcorePortkeyClient(
        portkey_api_key="...",  # or set PORTKEY_API_KEY
        attach_receipts=True,
    ) as client:
        result = await client.achat("hello")
        print(result.content, result.portkey_metadata, result.feedback)


asyncio.run(main())
```

In direct mode (the default) requests go straight to the Idemcore API. After each call the client records an entry through `record_receipt_in_portkey`:

- to `portkey_logger` when one is passed,
- otherwise to the HTTP `PortkeyFeedbackClient` when `PORTKEY_API_KEY` (or `portkey_api_key`) is available,
- otherwise to the in-memory `FallbackPortkeyLogger`.

`PortkeyFeedbackClient` posts weighted feedback to `<gateway>/feedback` and sends the Portkey API key in the `x-portkey-api-key` request header. The key is never placed in the feedback payload or in metadata.

## Offline quickstart with `FallbackPortkeyLogger`

```python
from idemcore_portkey import FallbackPortkeyLogger, record_receipt_in_portkey

logger = FallbackPortkeyLogger()
outcome = record_receipt_in_portkey(logger, receipt, trace_id="trace-123", attach_receipt=True)
print(outcome.valid, outcome.portkey_metadata, outcome.feedback)

for entry in logger.entries:
    print(entry["metadata"], entry["feedback"], entry.get("payloads"))
```

`FallbackPortkeyLogger` keeps entries, metadata, feedback, and payloads in memory, so tests run without network access.

## `record_receipt_in_portkey`

`record_receipt_in_portkey(target, receipt, ...)` verifies a receipt offline (or accepts a precomputed `verification`) and records it on a target. `arecord_receipt_in_portkey` is the async variant.

- **Logger** (`FallbackPortkeyLogger` or any object with `log()`, `record()`, `add_feedback()`, or `feedback()`): stores one entry with `metadata`, `feedback`, and optional `payloads`.
- **HTTP** (`PortkeyFeedbackClient` / `AsyncPortkeyFeedbackClient`): posts the feedback record to Portkey `/v1/feedback`.
- **Collector** (a `dict` or `list`): appends the entry.
- **Metadata object** (an object exposing `metadata` or `properties` dictionaries): merges the receipt metadata and score.
- Pass `strict_receipts=True` to raise `IdemcoreReceiptError` after the failed entry is recorded.
- After proxy mode, call `client.record_receipt(result.receipt, trace_id=result.trace_id)` to record post-call with the request or response trace id.

## Recorded fields

| Location | Key | Description |
| --- | --- | --- |
| Metadata / feedback metadata | `idemcore.receipt.present` | Boolean indicating whether a receipt was returned |
| Metadata / feedback metadata | `idemcore.receipt.sha256` | Canonical SHA-256 hex digest of the receipt payload |
| Metadata / feedback metadata | `idemcore.receipt.verified` | Boolean Ed25519 + SHA-256 verification status |
| Metadata / feedback metadata | `idemcore.receipt.key_id` | Signing key identifier from the receipt |
| Metadata / feedback metadata | `idemcore.receipt.reason` | Failure reason when verification fails |
| Feedback | `idemcore_receipt_verified` | `1` when verified; `0` when missing, malformed, or tampered |
| Feedback | `value`, `weight`, `trace_id` | Weighted feedback for Portkey `/v1/feedback` (`weight` is `1.0`) |
| Payload (optional) | `receipts/<sha256>.json` | Canonical receipt JSON payload with secrets and raw signatures omitted |

The optional payload stores the canonical receipt payload with the raw signature, the embedded public key, API keys, authorization values, and internal compute fields removed. The name carries the canonical SHA-256 digest of the full receipt. The raw signature and embedded public key are kept in the in-memory `ReceiptLedger` and the optional JSONL receipt log (for example `receipts.jsonl`) for offline verification, and are never written to Portkey.

User-supplied metadata is sanitized: keys whose names look secret (`token`, `secret`, `api_key`, `password`, `authorization`, and similar) are dropped, and any configured API key value found inside metadata is replaced with `[redacted]`.

## Supported hosted models

- `qwen3-30b-a3b-fp8` (default)
- `qwen3-coder-30b-a3b-fp8`
- `qwen3-vl-30b-a3b-fp8`

## Receipt verification keys

Receipt verification follows the Idemcore SDK. It accepts the `r1`, `r2` and `r6-draft` receipt formats and checks the Ed25519 signature over the `idemcore-receipt/r1` domain and the canonical receipt body. By default it trusts the bundled Idemcore production public keys. Pass `public_key` to trust your own key instead.

## License

Apache-2.0. See [LICENSE](LICENSE).
