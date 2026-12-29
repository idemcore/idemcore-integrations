# @idemcore/braintrust

Braintrust eval logging and tracing integration for Idemcore inference. `@idemcore/braintrust` logs Idemcore chat completions to Braintrust as spans or eval rows, attaches Idemcore signed-receipt metadata, and records a numeric receipt verification score.

- Calls `https://api.idemcore.net/v1/chat/completions` with the built-in `fetch` (Node >= 18), with zero runtime dependencies.
- `temperature: 0` is enforced on every request.
- Hosted models: `qwen3-30b-a3b-fp8` (default), `qwen3-coder-30b-a3b-fp8`, `qwen3-vl-30b-a3b-fp8`.
- `ReceiptLedger`, optional JSONL `receiptLogPath`, offline Ed25519 + canonical SHA-256 `verifyReceipt()`.
- Works with any duck-typed Braintrust JS logger, experiment, or span (`log()`, and optionally `startSpan()`); without one, a small built-in in-memory `FallbackBraintrustLogger` keeps the same API.
- Pairs with the Python package `idemcore-braintrust` and uses the same metadata keys, score name, and attachment format.

## Install

```bash
npm install @idemcore/braintrust
npm install braintrust   # optional: the Braintrust JS SDK
```

Set your API key in `IDEMCORE_API_KEY` (or pass `apiKey`).

## Quickstart with the Braintrust JS SDK

```ts
import { initLogger } from "braintrust";
import { IdemcoreBraintrustClient } from "@idemcore/braintrust";

const logger = initLogger({ projectName: "idemcore-evals" }); // reads BRAINTRUST_API_KEY
const client = new IdemcoreBraintrustClient({ braintrust: logger }); // reads IDEMCORE_API_KEY

const result = await client.chat("Explain idempotency in one sentence.");
console.log(result.content, result.receiptVerified);

await client.flush();
await logger.flush();
```

An experiment created with `init({ project, experiment })` works the same way: pass it as `braintrust`, `experiment`, or `logger`. To record on an existing span, pass it as `span`.

## Quickstart with the built-in fallback logger

```ts
import { FallbackBraintrustLogger, IdemcoreBraintrustClient } from "@idemcore/braintrust";

const braintrust = new FallbackBraintrustLogger();
const client = new IdemcoreBraintrustClient({ braintrust });

const result = await client.chat("Hello");
for (const span of braintrust.spans) {
  console.log(span.row.metadata, span.row.scores);
}
console.log(braintrust.summarize());
```

## Record a receipt by hand

```ts
import { recordReceiptInBraintrust } from "@idemcore/braintrust";

const check = recordReceiptInBraintrust(logger, receipt, { output: answer });
console.log(check.valid, check.reason, check.scoreValue);

const attached = recordReceiptInBraintrust(logger, receipt, { attachReceipt: true });
console.log(attached.attachmentPath); // receipts/<sha256>.json
```

`recordReceiptInBraintrust` accepts a duck-typed Braintrust logger, experiment, span, a `FallbackBraintrustLogger`, a plain object, or `null`. When the target has `startSpan()` and `startSpan` is not disabled, a child span named `idemcore.chat` is opened, logged, and ended; otherwise the event is logged on the target itself. With `{ strictReceipts: true }` it records the failed metadata and the `0.0` score, then throws `IdemcoreReceiptRecordError`.

## Receipt verification

Each response receipt is verified offline with Ed25519 over the canonical JSON payload (sorted keys, compact separators, signature fields excluded) and its SHA-256 digest.

```ts
import { verifyReceipt } from "@idemcore/braintrust";

const check = verifyReceipt(result.receipt, { expectedSha256: result.receiptSha256 ?? undefined });
console.log(check.valid, check.reason, check.keyId);
```

- `verifyReceipts: true` (default): records the metadata and the `idemcore_receipt_verified` score.
- `strictReceipts: true`: still records the failed metadata and the `0.0` score, then throws `IdemcoreReceiptError` (the error carries the call result).
- `publicKey`: use your own Ed25519 public key instead of the bundled Idemcore production keys.
- `receiptLogPath: "receipts.jsonl"`: append one JSON line per call with the receipt and its verification outcome.

```ts
const client = new IdemcoreBraintrustClient({
  braintrust: logger,
  strictReceipts: true,
  attachReceipts: true,
  receiptLogPath: "receipts.jsonl",
});
```

## Span and eval metadata, scores, and attachments

| Metadata key | Meaning |
| --- | --- |
| `idemcore.receipt.present` | Whether the response carried a receipt |
| `idemcore.receipt.sha256` | Canonical SHA-256 digest of the receipt |
| `idemcore.receipt.verified` | Offline verification result |
| `idemcore.receipt.key_id` | Receipt signing key id, when present |
| `idemcore.receipt.reason` | Failure reason, recorded when verification fails (for example `missing_receipt`, `invalid_signature`, `sha256_mismatch`) |
| `idemcore.model` | Model that produced the response |
| `idemcore.response_id` | Response id |
| `idemcore.temperature` | Temperature sent with the request (always `0`) |

| Score | Value |
| --- | --- |
| `idemcore_receipt_verified` | `1.0` when the receipt verifies; `0.0` when it is missing, malformed, or tampered |

| Attachment | Content |
| --- | --- |
| `output.idemcore_receipt` as `receipts/<sha256>.json` | Optional (`attachReceipts: true` or `attachReceipt: true`): the redacted canonical receipt payload |

The optional attachment stores the canonical signed payload fields with the raw signature, the embedded public key, API keys, authorization values, and internal compute fields removed. The file name `receipts/<sha256>.json` carries the canonical SHA-256 digest of the receipt. The raw signature stays in the in-memory `ReceiptLedger` and the optional JSONL receipt log, which are used for offline verification. When the target exposes the Braintrust `Attachment` class, the attachment is built with it from a `Blob`; otherwise an in-memory `FallbackAttachment` with the same `filename`, `content_type`, and `data` fields is used.

API keys, authorization headers, receipt signatures, public keys, and internal compute fields are never written to Braintrust logs, spans, metadata, scores, or attachments. Request messages and response text are logged as `input` and `output` after the same redaction; set `logInputs: false` or `logOutputs: false` to leave them out.

## Supported models

| Model | Notes |
| --- | --- |
| `qwen3-30b-a3b-fp8` | Default model |
| `qwen3-coder-30b-a3b-fp8` | Supported |
| `qwen3-vl-30b-a3b-fp8` | Supported |

## Development

```bash
npm install
npm test
npm run typecheck
npm run build
```

## Receipt verification keys

Receipt verification follows the Idemcore SDK. It accepts the `r1`, `r2` and `r6-draft` receipt formats and checks the Ed25519 signature over the `idemcore-receipt/r1` domain and the canonical receipt body. By default it trusts the bundled Idemcore production public keys. Pass `publicKey` to trust your own key instead.

## License

Apache-2.0
