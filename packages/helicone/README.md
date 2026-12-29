# idemcore-helicone

Helicone gateway and observability logging integration for [Idemcore](https://idemcore.net) deterministic inference with offline Ed25519 signed receipt verification.

## Features

- **Sync and async client**: `IdemcoreHeliconeClient` provides `chat()` and `achat()` over `httpx`, with `temperature=0.0` enforced.
- **Proxy header mode**: routes requests through the Helicone gateway (default `https://gateway.helicone.ai/v1`, configurable) with `Helicone-Auth`, `Helicone-Target-Url`, `Helicone-Property-*`, and optional `Helicone-User-Id` / `Helicone-Session-Id` headers.
- **Manual / async logging mode**: sends requests directly to `https://api.idemcore.net/v1/chat/completions` and logs the receipt properties and score after the call through `record_receipt_in_helicone`.
- **Duck-typed logging targets**: a duck-typed Helicone logger, the HTTP `HeliconeLogClient` (Helicone manual logging endpoint), dict or list collectors, and the built-in in-memory `FallbackHeliconeLogger`.
- **Receipt properties**: records `idemcore.receipt.present`, `idemcore.receipt.sha256`, `idemcore.receipt.verified`, and `idemcore.receipt.key_id` (plus `idemcore.receipt.reason` on failure) in Helicone custom properties and metadata.
- **Score**: records `idemcore_receipt_verified` with value `1.0` when verified and `0.0` when the receipt is missing, malformed, or tampered, with a short non-sensitive reason on failure.
- **Strict mode**: `strict_receipts=True` records the failed properties and the `0.0` score, then raises `IdemcoreReceiptError` (fail-closed).
- **Redacted payload**: optionally includes the redacted canonical receipt as `receipts/<sha256>.json`.
- **Offline verification**: thread-safe `ReceiptLedger`, optional JSONL `receipt_log_path`, and `verify_receipt()` (Ed25519 signature plus canonical SHA-256).
- **No secret leakage**: `IDEMCORE_API_KEY` and `HELICONE_API_KEY` are sent in request headers and never written to Helicone properties, logs, metadata, scores, or receipts. Raw signatures, embedded public keys, authorization values, and internal compute fields are stripped from logged data.

## Installation

```bash
pip install idemcore-helicone
```

## Quickstart: proxy header mode

```python
from idemcore_helicone import FallbackHeliconeLogger, IdemcoreHeliconeClient

logger = FallbackHeliconeLogger()

with IdemcoreHeliconeClient(
    api_key="...",  # or set IDEMCORE_API_KEY
    helicone_api_key="...",  # or set HELICONE_API_KEY
    mode="proxy",  # or use_proxy=True, or pass helicone_proxy_url=...
    properties={"team": "evals"},
    user_id="user-123",
    session_id="session-456",
    helicone_logger=logger,
    attach_receipts=True,
) as client:
    result = client.chat("Summarize the receipt format.")
    print(result.content, result.receipt_verified, result.helicone_id)
```

In proxy mode the request is sent to the Helicone gateway. The gateway forwards it to the Idemcore base URL given in `Helicone-Target-Url`. Custom properties are sent as sanitized `Helicone-Property-<key>` headers. Receipt properties are known after the response arrives, so they are written by a post-call `record_receipt_in_helicone` entry on the logging target. When the gateway returns a `Helicone-Id` response header, that id is stored on the entry as `helicone_id` to correlate the properties and score with the Helicone request.

## Quickstart: manual / async logging mode

```python
import asyncio
from idemcore_helicone import IdemcoreHeliconeClient


async def main() -> None:
    async with IdemcoreHeliconeClient(
        helicone_log_url="https://api.worker.helicone.ai/custom/v1/log",
        attach_receipts=True,
    ) as client:
        result = await client.achat("hello")
        print(result.content, result.properties, result.score_value)


asyncio.run(main())
```

In direct mode (the default) requests go straight to the Idemcore API. After each call the client logs an entry through `record_receipt_in_helicone`:

- to `helicone_logger` when one is passed,
- otherwise to the HTTP `HeliconeLogClient` when `helicone_log_url` is set or `HELICONE_API_KEY` is available,
- otherwise to the in-memory `FallbackHeliconeLogger`.

`HeliconeLogClient` sends the Helicone API key in the `Authorization` request header. The key is never placed in the log payload or in properties.

## Offline quickstart with `FallbackHeliconeLogger`

```python
from idemcore_helicone import FallbackHeliconeLogger, record_receipt_in_helicone

logger = FallbackHeliconeLogger()
outcome = record_receipt_in_helicone(logger, receipt, attach_receipt=True)
print(outcome.valid, outcome.properties, outcome.score_value)

for entry in logger.entries:
    print(entry["properties"], entry["scores"], entry.get("payloads"))
```

`FallbackHeliconeLogger` keeps entries, properties, scores, and payloads in memory, so tests run without network access.

## `record_receipt_in_helicone`

`record_receipt_in_helicone(target, receipt, ...)` verifies a receipt offline (or accepts a precomputed `verification`) and records it on a logging target:

- **Logger** (`FallbackHeliconeLogger` or any object with `log()`, `record()`, or `log_request()`): stores one entry with `properties`, `scores`, and optional `payloads`.
- **HTTP** (`HeliconeLogClient`): posts the entry to the Helicone manual logging endpoint.
- **Collector** (a `dict` or `list`): appends the entry.
- **Properties object** (an object exposing `properties` or `metadata` dictionaries): merges the receipt properties and score.
- Pass `strict_receipts=True` to raise `IdemcoreReceiptError` after the failed entry is recorded.

## Recorded fields

| Location | Key | Description |
| --- | --- | --- |
| Custom properties / metadata | `idemcore.receipt.present` | Boolean indicating whether a receipt was returned |
| Custom properties / metadata | `idemcore.receipt.sha256` | Canonical SHA-256 hex digest of the receipt payload |
| Custom properties / metadata | `idemcore.receipt.verified` | Boolean Ed25519 + SHA-256 verification status |
| Custom properties / metadata | `idemcore.receipt.key_id` | Signing key identifier from the receipt |
| Custom properties / metadata | `idemcore.receipt.reason` | Failure reason when verification fails |
| Scores (and properties) | `idemcore_receipt_verified` | `1.0` when verified; `0.0` when missing, malformed, or tampered |
| Payload (optional) | `receipts/<sha256>.json` | Canonical receipt JSON payload with secrets and raw signatures omitted |

The optional payload stores the canonical receipt payload with the raw signature, the embedded public key, API keys, authorization values, and internal compute fields removed. The name carries the canonical SHA-256 digest of the full receipt. The raw signature and embedded public key are kept in the in-memory `ReceiptLedger` and the optional JSONL receipt log (for example `receipts.jsonl`) for offline verification, and are never written to Helicone.

In proxy mode, property values are converted to header-safe strings (`true` / `false` for booleans), and property keys are restricted to letters, digits, `.`, `_`, and `-`.

## Supported hosted models

- `qwen3-30b-a3b-fp8` (default)
- `qwen3-coder-30b-a3b-fp8`
- `qwen3-vl-30b-a3b-fp8`

## Receipt verification keys

Receipt verification follows the Idemcore SDK. It accepts the `r1`, `r2` and `r6-draft` receipt formats and checks the Ed25519 signature over the `idemcore-receipt/r1` domain and the canonical receipt body. By default it trusts the bundled Idemcore production public keys. Pass `public_key` to trust your own key instead.

## License

Apache-2.0. See [LICENSE](LICENSE).
