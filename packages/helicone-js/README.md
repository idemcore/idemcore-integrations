# @idemcore/helicone

Helicone gateway and observability logging integration for [Idemcore](https://idemcore.net) deterministic inference with offline Ed25519 signed receipt verification, for TypeScript and Node.js. It pairs with the Python package `idemcore-helicone`.

## Features

- **Async client**: `IdemcoreHeliconeClient` / `createIdemcoreHeliconeClient` provide `chat()` over `fetch`, with `temperature: 0` enforced on every request.
- **Proxy header mode**: routes requests through the Helicone gateway (default `https://gateway.helicone.ai/v1`, configurable) with `Helicone-Auth`, `Helicone-Target-Url`, sanitized `Helicone-Property-*`, and optional `Helicone-User-Id` / `Helicone-Session-Id` headers. The `Helicone-Id` response header is captured for post-call correlation.
- **Manual / async logging mode**: sends requests directly to `https://api.idemcore.net/v1/chat/completions` and logs the receipt properties and score after the call through `recordReceiptInHelicone`.
- **Duck-typed logging targets**: a duck-typed Helicone logger, the HTTP `HeliconeLogClient` (Helicone manual logging endpoint), plain object or array collectors, objects exposing `properties` or `metadata`, and the built-in in-memory `FallbackHeliconeLogger`.
- **Receipt properties**: records `idemcore.receipt.present`, `idemcore.receipt.sha256`, `idemcore.receipt.verified`, and `idemcore.receipt.key_id` (plus `idemcore.receipt.reason` on failure) in Helicone custom properties and metadata.
- **Score**: records `idemcore_receipt_verified` with value `1.0` when verified and `0.0` when the receipt is missing, malformed, or tampered, with a short non-sensitive reason on failure.
- **Strict mode**: `strictReceipts: true` records the failed properties and the `0.0` score, then throws `IdemcoreReceiptError` (fail-closed).
- **Redacted payload**: optionally includes the redacted canonical receipt as `receipts/<sha256>.json`.
- **Offline verification**: in-memory `ReceiptLedger`, optional JSONL `receiptLogPath`, and `verifyReceipt()` (Ed25519 signature plus canonical SHA-256, Node `crypto`).
- **No secret leakage**: `IDEMCORE_API_KEY` and `HELICONE_API_KEY` are sent in request headers and never written to Helicone properties, logs, metadata, scores, or receipts. Raw signatures, embedded public keys, authorization values, and internal compute fields are stripped from logged data.
- **Zero runtime dependencies**: uses the built-in `fetch` (Node >= 18) and `node:crypto`. Ships dual ESM + CJS builds with type declarations.

## Installation

```bash
npm install @idemcore/helicone
```

## Quickstart: proxy header mode

```ts
import { FallbackHeliconeLogger, createIdemcoreHeliconeClient } from "@idemcore/helicone";

const logger = new FallbackHeliconeLogger();

const client = createIdemcoreHeliconeClient({
  // apiKey defaults to IDEMCORE_API_KEY, heliconeApiKey defaults to HELICONE_API_KEY
  mode: "proxy", // or useProxy: true, or pass heliconeProxyUrl
  properties: { team: "evals" },
  userId: "user-123",
  sessionId: "session-456",
  heliconeLogger: logger,
  attachReceipts: true,
});

const result = await client.chat("Summarize the receipt format.");
console.log(result.content, result.receiptVerified, result.heliconeId);
```

In proxy mode the request is sent to the Helicone gateway. The gateway forwards it to the Idemcore base URL given in `Helicone-Target-Url`. Custom properties are sent as sanitized `Helicone-Property-<key>` headers. Receipt properties are known after the response arrives, so they are written by a post-call `recordReceiptInHelicone` entry on the logging target. When the gateway returns a `Helicone-Id` response header, that id is stored on the entry as `helicone_id` to correlate the properties and score with the Helicone request. You can also record later with `client.recordReceipt(result.receipt, { heliconeId: result.heliconeId })`.

## Quickstart: manual / async logging mode

```ts
import { createIdemcoreHeliconeClient } from "@idemcore/helicone";

const client = createIdemcoreHeliconeClient({
  heliconeLogUrl: "https://api.worker.helicone.ai/custom/v1/log",
  attachReceipts: true,
});

const result = await client.chat("hello");
console.log(result.content, result.properties, result.scoreValue);
```

In direct mode (the default) requests go straight to the Idemcore API. After each call the client logs an entry through `recordReceiptInHelicone`:

- to `heliconeLogger` when one is passed,
- otherwise to the HTTP `HeliconeLogClient` when `heliconeLogUrl` is set or `HELICONE_API_KEY` is available,
- otherwise to the in-memory `FallbackHeliconeLogger`.

`HeliconeLogClient` sends the Helicone API key in the `Authorization` request header. The key is never placed in the log payload or in properties.

## Offline quickstart with `FallbackHeliconeLogger`

```ts
import { FallbackHeliconeLogger, recordReceiptInHelicone } from "@idemcore/helicone";

const logger = new FallbackHeliconeLogger();
const outcome = await recordReceiptInHelicone(logger, receipt, { attachReceipt: true });
console.log(outcome.valid, outcome.properties, outcome.scoreValue);

for (const entry of logger.entries) {
  console.log(entry.properties, entry.scores, entry.payloads);
}
```

`FallbackHeliconeLogger` keeps entries, properties, scores, and payloads in memory, so tests run without network access.

## `recordReceiptInHelicone`

`recordReceiptInHelicone(target, receipt, options)` verifies a receipt offline (or accepts a precomputed `verification`) and records it on a logging target:

- **Logger** (`FallbackHeliconeLogger` or any object with `log()`, `record()`, or `logRequest()`): stores one entry with `properties`, `scores`, and optional `payloads`.
- **HTTP** (`HeliconeLogClient`): posts the entry to the Helicone manual logging endpoint.
- **Collector** (a plain object or an array): appends the entry.
- **Properties object** (an object exposing `properties` or `metadata` objects): merges the receipt properties and score.
- **Function**: receives the entry.
- Pass `strictReceipts: true` to throw `IdemcoreReceiptError` after the failed entry is recorded.
- Pass `heliconeId` to correlate a post-call entry with a proxied request.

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

User-supplied custom properties are sanitized: keys that look like secrets (`token`, `secret`, `api_key`, `password`, `authorization`, and similar) are dropped, and any configured API key that appears inside a value is replaced with `[redacted]`. In proxy mode, property values are converted to header-safe strings (`true` / `false` for booleans), and property keys are restricted to letters, digits, `.`, `_`, and `-`.

## Supported hosted models

- `qwen3-30b-a3b-fp8` (default)
- `qwen3-coder-30b-a3b-fp8`
- `qwen3-vl-30b-a3b-fp8`

## Receipt verification keys

Receipt verification follows the Idemcore SDK. It accepts the `r1`, `r2` and `r6-draft` receipt formats and checks the Ed25519 signature over the `idemcore-receipt/r1` domain and the canonical receipt body. By default it trusts the bundled Idemcore production public keys. Pass `publicKey` to trust your own key instead.

## License

Apache-2.0. See [LICENSE](LICENSE).
