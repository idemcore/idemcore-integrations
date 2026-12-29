# @idemcore/portkey

Portkey AI Gateway and observability integration for [Idemcore](https://idemcore.net) deterministic inference with offline Ed25519 signed receipt verification, for TypeScript and Node.js. It pairs with the Python package `idemcore-portkey`.

## Features

- **Async client**: `IdemcorePortkeyClient` / `createIdemcorePortkeyClient` provide `chat()` over `fetch`, with `temperature: 0` enforced on every request.
- **Proxy header mode**: routes requests through the Portkey gateway (default `https://api.portkey.ai/v1`, configurable) with `x-portkey-api-key`, `x-portkey-provider: "custom"`, `x-portkey-custom-host` (the Idemcore base URL), `x-portkey-trace-id` (caller-provided, client default, or generated), a sanitized `x-portkey-metadata` JSON header, optional `x-portkey-config`, and `Authorization: Bearer <IDEMCORE_API_KEY>`. A response `x-portkey-trace-id` is captured for post-call correlation.
- **Direct + manual / async feedback mode**: sends requests directly to `https://api.idemcore.net/v1/chat/completions` and records the receipt metadata and weighted feedback after the call through `recordReceiptInPortkey`.
- **Duck-typed logging targets**: a duck-typed Portkey logger, the HTTP `PortkeyFeedbackClient` (POST to Portkey `/v1/feedback`), plain object or array collectors, objects exposing `metadata` or `properties`, and the built-in in-memory `FallbackPortkeyLogger`.
- **Receipt metadata**: records `idemcore.receipt.present`, `idemcore.receipt.sha256`, `idemcore.receipt.verified`, and `idemcore.receipt.key_id` (plus `idemcore.receipt.reason` on failure) in Portkey metadata and feedback metadata.
- **Weighted feedback**: records `idemcore_receipt_verified` with `value` `1` when verified and `0` when the receipt is missing, malformed, or tampered, with `weight` `1.0`, `trace_id`, and `metadata`, compatible with Portkey `/v1/feedback`. A short non-sensitive reason is kept on failure.
- **Strict mode**: `strictReceipts: true` records the failed metadata and the `0` feedback value, then throws `IdemcoreReceiptError` (fail-closed).
- **Redacted payload**: optionally includes the redacted canonical receipt as `receipts/<sha256>.json`.
- **Offline verification**: in-memory `ReceiptLedger`, optional JSONL `receiptLogPath`, and `verifyReceipt()` (Ed25519 signature plus canonical SHA-256, Node `crypto`).
- **No secret leakage**: `IDEMCORE_API_KEY` and `PORTKEY_API_KEY` are sent in request headers and never written to Portkey metadata, feedback payloads, logs, or receipts. Raw signatures, embedded public keys, authorization values, and internal compute fields are stripped from recorded data.
- **Zero runtime dependencies**: uses the built-in `fetch` (Node >= 18) and `node:crypto`. Ships dual ESM + CJS builds with type declarations.

## Installation

```bash
npm install @idemcore/portkey
```

## Quickstart: proxy header mode

```ts
import { FallbackPortkeyLogger, createIdemcorePortkeyClient } from "@idemcore/portkey";

const logger = new FallbackPortkeyLogger();

const client = createIdemcorePortkeyClient({
  // apiKey defaults to IDEMCORE_API_KEY, portkeyApiKey defaults to PORTKEY_API_KEY
  mode: "proxy", // or useProxy: true, or pass portkeyGatewayUrl
  metadata: { team: "evals" },
  portkeyLogger: logger,
  attachReceipts: true,
});

const result = await client.chat("Summarize the receipt format.");
console.log(result.content, result.receiptVerified, result.traceId);
```

In proxy mode the request is sent to the Portkey gateway. The gateway forwards it to the Idemcore base URL given in `x-portkey-custom-host`. Default and per-call metadata are merged and sent as the sanitized `x-portkey-metadata` JSON header, together with `idemcore.temperature: 0`. The trace id is taken from `options.traceId` on the call, then the client `traceId`, then a generated random id. Receipt metadata is known after the response arrives, so it is written by a post-call record on the logging target, correlated by the trace id: the response `x-portkey-trace-id` when the gateway returns one, otherwise the trace id that was sent. You can also record later with `client.recordReceipt(result.receipt, { traceId: result.traceId })`.

## Quickstart: direct / manual / async feedback mode

```ts
import { createIdemcorePortkeyClient } from "@idemcore/portkey";

// With PORTKEY_API_KEY set, feedback is posted to https://api.portkey.ai/v1/feedback
// through the HTTP PortkeyFeedbackClient. Without it, the in-memory
// FallbackPortkeyLogger is used.
const client = createIdemcorePortkeyClient({
  metadata: { team: "evals" },
});

const result = await client.chat("Hello", { model: "qwen3-vl-30b-a3b-fp8" });
console.log(result.content, result.feedback);
```

Each call is recorded on one logging target, chosen as follows:

- the target passed as `portkeyLogger` when one is given (use `null` to disable recording),
- otherwise the HTTP `PortkeyFeedbackClient` when `portkeyFeedbackUrl` is set, or when the client is in direct mode and a Portkey API key is available,
- otherwise the in-memory `FallbackPortkeyLogger`.

`PortkeyFeedbackClient` sends the Portkey API key in the `x-portkey-api-key` request header. The key is never placed in the feedback payload or in metadata.

## Offline quickstart with `FallbackPortkeyLogger`

```ts
import { FallbackPortkeyLogger, recordReceiptInPortkey } from "@idemcore/portkey";

const logger = new FallbackPortkeyLogger();
const outcome = await recordReceiptInPortkey(logger, receipt, { attachReceipt: true, traceId: "trace-123" });
console.log(outcome.valid, outcome.feedback, logger.entries);
```

`FallbackPortkeyLogger` keeps entries, metadata, feedback records, and payloads in memory, so tests run without network access.

## `recordReceiptInPortkey`

`recordReceiptInPortkey(target, receipt, options)` verifies a receipt offline (or accepts a precomputed `verification`) and records it on a logging target:

- **Logger** (`FallbackPortkeyLogger` or any object with `log()`, `record()`, `addFeedback()`, or `feedback()`): stores one entry with `metadata`, `feedback`, optional `trace_id`, and optional `payloads`.
- **HTTP** (`PortkeyFeedbackClient`): posts the feedback record (`trace_id`, `value`, `weight`, `metadata`) to Portkey `/v1/feedback`.
- **Collectors**: a plain object (stored under `logs`, metadata merged into `metadata`) or an array.
- **Metadata objects**: an object exposing a `metadata` or `properties` object, which receives the Portkey metadata.
- **Function**: called with the entry.

Options include `receiptSha256`, `publicKey`, `verify`, `inputs`, `outputs`, `model`, `responseId`, `traceId`, `attachReceipt`, `extraMetadata`, `secrets`, and `strictReceipts`. Pass `traceId` to correlate a post-call record with a proxied request.

## Recorded fields

| Location | Key | Description |
| --- | --- | --- |
| Metadata / feedback metadata | `idemcore.receipt.present` | Boolean indicating whether a receipt was returned |
| Metadata / feedback metadata | `idemcore.receipt.sha256` | Canonical SHA-256 hex digest of the receipt payload |
| Metadata / feedback metadata | `idemcore.receipt.verified` | Boolean Ed25519 + SHA-256 verification status |
| Metadata / feedback metadata | `idemcore.receipt.key_id` | Signing key identifier from the receipt |
| Metadata / feedback metadata | `idemcore.receipt.reason` | Failure reason when verification fails |
| Metadata / feedback metadata | `idemcore_receipt_verified` | `1` when verified; `0` when missing, malformed, or tampered |
| Feedback | `value`, `weight`, `trace_id`, `metadata` | Weighted feedback for Portkey `/v1/feedback` (`weight` is `1.0`) |
| Payload (optional) | `receipts/<sha256>.json` | Canonical receipt JSON payload with secrets and raw signatures omitted |

The optional payload stores the canonical receipt payload with the raw signature, the embedded public key, API keys, authorization values, and internal compute fields removed. The name carries the canonical SHA-256 digest of the full receipt. The raw signature and embedded public key are kept in the in-memory `ReceiptLedger` and the optional JSONL receipt log (for example `receipts.jsonl`) for offline verification, and are never written to Portkey. The HTTP `PortkeyFeedbackClient` posts the feedback record and does not upload payload files.

User-supplied metadata is sanitized: keys whose names look secret (`token`, `secret`, `api_key`, `password`, `authorization`, and similar) are dropped, and any configured API key value found inside metadata is replaced with `[redacted]`.

## Supported hosted models

- `qwen3-30b-a3b-fp8` (default)
- `qwen3-coder-30b-a3b-fp8`
- `qwen3-vl-30b-a3b-fp8`

## Receipt verification keys

Receipt verification follows the Idemcore SDK. It accepts the `r1`, `r2` and `r6-draft` receipt formats and checks the Ed25519 signature over the `idemcore-receipt/r1` domain and the canonical receipt body. By default it trusts the bundled Idemcore production public keys. Pass `publicKey` to trust your own key instead.

## License

Apache-2.0. See [LICENSE](LICENSE).
