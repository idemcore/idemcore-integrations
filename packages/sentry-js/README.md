# @idemcore/sentry

Sentry AI monitoring integration for [Idemcore](https://idemcore.net) hosted models with signed receipt verification.

`@idemcore/sentry` wraps Idemcore chat completions and attaches signed receipt metadata
(`receipt_id`, `chain_digest`, `model`, `verified`, and related proof fields) to Sentry GenAI
spans, breadcrumbs, and contexts. Receipts are verified offline with Ed25519 and canonical SHA-256 using
Node's built-in `node:crypto`. The package has zero runtime dependencies; `@sentry/node` and
`@sentry/core` are optional peer dependencies and are never imported by this package.

## Install

```bash
npm install @idemcore/sentry
# optional, when you use Sentry in your app
npm install @sentry/node
```

Requires Node.js 18 or later.

## Quickstart: Sentry AI monitoring with `IdemcoreSentryClient`

```ts
import * as Sentry from "@sentry/node";
import { createIdemcoreSentryClient } from "@idemcore/sentry";

Sentry.init({ tracesSampleRate: 1.0 }); // configure the DSN through your Sentry setup

const client = createIdemcoreSentryClient({
  apiKey: process.env.IDEMCORE_API_KEY,
  sentry: Sentry, // duck-typed @sentry/node / @sentry/core
  strictReceipts: true,
  attachReceipts: true,
});

const result = await client.chat("Explain signed inference receipts.");
console.log(result.content);
console.log(result.metadata["idemcore.receipt.sha256"], result.metadata["idemcore.receipt.verified"]);
```

The client sends requests to `https://api.idemcore.net/v1/chat/completions` with `temperature: 0`.
The API key is read from the `apiKey` option or `IDEMCORE_API_KEY`, is kept non-enumerable, and is
never included in `JSON.stringify(client)`, logs, or Sentry data.

When no `sentry` target is passed, records are kept in memory by a `FallbackSentryHub`, so unit
tests run without `@sentry/node` and without a Sentry DSN:

```ts
import { FallbackSentryHub, createIdemcoreSentryClient } from "@idemcore/sentry";

const hub = new FallbackSentryHub();
const client = createIdemcoreSentryClient({ sentry: hub });
const result = await client.chat("Hello");

const span = hub.spans[0];
console.log(span.op, span.status);
console.log(span.attributes["gen_ai.system"], span.attributes["idemcore.receipt.sha256"]);
console.log(hub.breadcrumbs[0].category, hub.contexts["idemcore_receipt"]);
```

## Recording receipts with `recordReceiptInSentry()`

```ts
import * as Sentry from "@sentry/node";
import { createIdemcoreSentryClient, recordReceiptInSentry } from "@idemcore/sentry";

const client = createIdemcoreSentryClient();
const result = await client.chat("Hello", { record: false });

const record = await recordReceiptInSentry(
  Sentry, // or a scope, a plain Sentry-style span, or a FallbackSentryHub
  result.receipt,
  {
    expectedSha256: result.receiptSha256 ?? undefined,
    model: result.model,
    usage: result.usage,
    attachReceipt: true,
  },
);
console.log(record.status, record.written);
```

## Duck-typed Sentry targets

- `@sentry/node` / `@sentry/core` v8+ modules or scopes: `startSpan({ op: "gen_ai.chat", name, attributes }, (span) => ...)`,
  `span.setAttribute` / `span.setAttributes`, `span.setStatus`, `addBreadcrumb({ category: "gen_ai.idemcore", message, level, data })`,
  `setContext("idemcore_receipt", {...})`, `setTag`, and optionally `captureException` / `captureMessage`.
- Older Sentry-style modules: `startSpan(options)` returning a span, `startInactiveSpan`, or `startTransaction`.
- Plain Sentry-style spans with `setAttribute` / `setAttributes` / `setData`, `setTag`, and `setStatus`.
- `FallbackSentryHub` (in-memory, with `FallbackSentrySpan`) and `NoOpSentryHub`.

A failing Sentry target never breaks inference.

## Span data, breadcrumbs, and contexts

| Field | Description |
| --- | --- |
| `gen_ai.system` | `"idemcore"` |
| `gen_ai.operation.name` | `"chat"` |
| `gen_ai.request.model` | Model requested in the call |
| `gen_ai.response.model` | Model returned by Idemcore |
| `gen_ai.usage.input_tokens` / `gen_ai.usage.output_tokens` / `gen_ai.usage.total_tokens` | Token usage from the response |
| `idemcore.receipt.present` | Whether a receipt was returned |
| `idemcore.receipt.sha256` | Canonical SHA-256 hex digest of the receipt payload |
| `idemcore.receipt.verified` | Ed25519 + SHA-256 verification status |
| `idemcore.receipt.key_id` | Signing key identifier from the receipt |
| `idemcore.receipt.id` / `receipt_id` | Receipt identifier from the receipt |
| `chain_digest` | Chain digest, when present in the receipt |
| `model` | Model that produced the completion |
| `verified` | Same status as `idemcore.receipt.verified` |
| `idemcore.receipt.reason` | Failure reason when verification fails |
| `receipts/<sha256>.json` | Optional redacted canonical receipt payload (`attachReceipts: true`) |

Span status is `ok` when the receipt is verified, `data_loss` when a present receipt fails
verification, and `internal_error` when the receipt is missing. Breadcrumbs use category
`gen_ai.idemcore` with level `info` when verified and `warning` when the receipt is missing or
fails verification. The structured context is written as `idemcore_receipt`.

The optional payload stores the canonical receipt payload with the raw signature, the embedded
public key, API keys, authorization values, DSNs, and internal compute fields removed. The raw signature
and embedded public key are kept in the in-memory `ReceiptLedger` and the optional JSONL receipt
log (`receiptLogPath`) for offline verification.

## Disabled (no-op) mode

```ts
const client = createIdemcoreSentryClient({ enabled: false });
const result = await client.chat("Hello"); // inference and receipt verification still run
console.log(result.verified);
```

With `enabled: false`, the client runs Idemcore inference and receipt verification without writing
Sentry spans, breadcrumbs, or contexts and without requiring `@sentry/node` or `@sentry/core`.

## Privacy and strict modes

```ts
const client = createIdemcoreSentryClient({ privacyMode: true, strictReceipts: true });
```

- `privacyMode: true` replaces prompt and output content in span attributes with `[redacted]`
  while keeping receipt hashes, proofs, and the verification status.
- `strictReceipts: true` fails closed: the failure span data, a warning breadcrumb, and the
  `idemcore_receipt` context are recorded, then `IdemcoreReceiptError` is thrown.

## Offline receipt verification

```ts
import { readReceiptLog, verifyReceipt } from "@idemcore/sentry";

for (const line of readReceiptLog("receipts.jsonl")) {
  console.log(verifyReceipt(line.receipt, { expectedSha256: line.receiptSha256 ?? undefined }).valid);
}
```

## Deterministic decoding

Every request is sent with `temperature: 0`. A non-zero temperature is rejected.

## Supported hosted models

- `qwen3-30b-a3b-fp8` (default)
- `qwen3-coder-30b-a3b-fp8`
- `qwen3-vl-30b-a3b-fp8`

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

Apache-2.0. See [LICENSE](LICENSE).
