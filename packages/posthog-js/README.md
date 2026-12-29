# @idemcore/posthog

PostHog LLM Analytics integration for [Idemcore](https://idemcore.net) deterministic inference with offline Ed25519 signed receipt verification, for TypeScript and Node.js. It pairs with the Python package `idemcore-posthog`.

## Features

- **Async client**: `IdemcorePostHogClient` / `createIdemcorePostHogClient` provide `chat()` over `fetch`, with `temperature: 0` enforced on every request.
- **Supported models**: `qwen3-30b-a3b-fp8` (default), `qwen3-coder-30b-a3b-fp8`, and `qwen3-vl-30b-a3b-fp8`.
- **$ai_generation events**: each call emits a PostHog LLM Analytics `$ai_generation` event with `$ai_trace_id`, `$ai_span_id`, `$ai_model`, `$ai_provider: "idemcore"`, `$ai_input`, `$ai_output_choices`, and `$ai_http_status` (plus optional `$ai_parent_id`, `distinctId`, and sanitized custom properties).
- **PostHog targets**: a duck-typed `posthog.capture(...)` client (both the object form `capture({ distinctId, event, properties })` and the positional form `capture(distinctId, event, properties)`), the HTTP `PostHogCaptureClient` (POST to PostHog `/capture/`, default host `https://us.i.posthog.com`, configurable), array or object collectors, and the in-memory `FallbackPostHogRecorder` for offline and unit tests.
- **Receipt properties**: `idemcore.receipt.present`, `idemcore.receipt.sha256`, `idemcore.receipt.verified`, and `idemcore.receipt.key_id` (plus `idemcore.receipt.reason` on failure), and the numeric score `idemcore_receipt_verified` (`1.0` when verified, `0.0` when the receipt is missing, malformed, or tampered).
- **Privacy mode**: `privacyMode: true` omits `$ai_input` and `$ai_output_choices` while keeping receipt hashes, verification proofs, `$ai_trace_id`, `$ai_span_id`, `$ai_model`, `$ai_provider`, `$ai_http_status`, `idemcore.receipt.*`, and `idemcore_receipt_verified`.
- **Strict mode**: `strictReceipts: true` emits the failed `$ai_generation` event with `idemcore.receipt.verified: false` and `idemcore_receipt_verified: 0.0`, then throws `IdemcoreReceiptError` (fail-closed).
- **Redacted payload**: optionally attaches the redacted canonical receipt as the property `receipts/<sha256>.json`.
- **Offline verification**: in-memory `ReceiptLedger`, optional JSONL `receiptLogPath`, and `verifyReceipt()` (Ed25519 signature plus canonical SHA-256, Node `crypto`).
- **No secret leakage**: `IDEMCORE_API_KEY` and `POSTHOG_API_KEY` are never written to event properties, recorders, the ledger, JSONL logs, or redacted receipts, and are kept non-enumerable on client instances. In `PostHogCaptureClient`, the PostHog project key is sent as the top-level `api_key` auth field of the `/capture/` body. Custom properties drop secret-named keys and redact configured API key values; raw signatures, embedded public keys, authorization values, and internal compute fields are stripped from recorded payloads.
- **Zero runtime dependencies**: uses the built-in `fetch` (Node >= 18) and `node:crypto`. Ships dual ESM + CJS builds with type declarations.

## Installation

```bash
npm install @idemcore/posthog
```

## Quickstart

```ts
import { FallbackPostHogRecorder, createIdemcorePostHogClient } from "@idemcore/posthog";

const recorder = new FallbackPostHogRecorder();

const client = createIdemcorePostHogClient({
  // apiKey defaults to IDEMCORE_API_KEY, posthogApiKey defaults to POSTHOG_API_KEY
  model: "qwen3-30b-a3b-fp8",
  posthogClient: recorder, // or a posthog-js / posthog-node client, or omit to use PostHogCaptureClient
  distinctId: "user-123",
  attachReceipts: true,
});

const result = await client.chat("Summarize the receipt format.");
console.log(result.content, result.receiptVerified, result.properties.idemcore_receipt_verified);
```

When `posthogApiKey` (or `POSTHOG_API_KEY`) is set and no `posthogClient` is passed, events are posted to PostHog `/capture/` through `PostHogCaptureClient`. Otherwise events are kept in a `FallbackPostHogRecorder`.

## Using the PostHog SDK client

```ts
import { PostHog } from "posthog-node";
import { createIdemcorePostHogClient } from "@idemcore/posthog";

const posthog = new PostHog(process.env.POSTHOG_API_KEY!);
const client = createIdemcorePostHogClient({ posthogClient: posthog });
await client.chat("Hello", { distinctId: "user-123", traceId: "trace-1" });
await posthog.shutdown();
```

## HTTP capture client

```ts
import { PostHogCaptureClient, recordReceiptInPostHog } from "@idemcore/posthog";

const capture = new PostHogCaptureClient(process.env.POSTHOG_API_KEY, {
  host: "https://eu.i.posthog.com",
});
await recordReceiptInPostHog(capture, receipt, { model: "qwen3-vl-30b-a3b-fp8", httpStatus: 200 });
```

## Privacy and strict modes

```ts
const client = createIdemcorePostHogClient({ privacyMode: true, strictReceipts: true });
```

## Offline receipt verification

```ts
import { readReceiptLog, verifyReceipt } from "@idemcore/posthog";

for (const line of readReceiptLog("receipts.jsonl")) {
  console.log(verifyReceipt(line.receipt, { expectedSha256: line.receiptSha256 ?? undefined }).valid);
}
```

## Development

```bash
npm install
npm test
npm run typecheck
npm run build
npm pack --dry-run
```

## Receipt verification keys

Receipt verification follows the Idemcore SDK. It accepts the `r1`, `r2` and `r6-draft` receipt formats and checks the Ed25519 signature over the `idemcore-receipt/r1` domain and the canonical receipt body. By default it trusts the bundled Idemcore production public keys. Pass `publicKey` to trust your own key instead.

## License

Apache-2.0
