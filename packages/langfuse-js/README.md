# @idemcore/langfuse

Langfuse observability integration for Idemcore inference. `@idemcore/langfuse` logs Idemcore chat completions as Langfuse generations, attaches Idemcore signed-receipt metadata to each generation, and records a numeric receipt verification score.

- Calls `https://api.idemcore.net/v1/chat/completions` with the built-in `fetch` (Node >= 18), with zero runtime dependencies.
- `temperature: 0` is enforced on every request.
- Hosted models: `qwen3-30b-a3b-fp8` (default), `qwen3-coder-30b-a3b-fp8`, `qwen3-vl-30b-a3b-fp8`.
- `ReceiptLedger`, optional JSONL `receiptLogPath`, offline Ed25519 + canonical SHA-256 `verifyReceipt()`.
- Works with any duck-typed Langfuse JS client (`trace()` returning an object with `generation()`, plus `score()`); without one, a small built-in in-memory `FallbackLangfuseClient` keeps the same API.

## Install

```bash
npm install @idemcore/langfuse
npm install langfuse   # optional: the Langfuse JS SDK
```

Set your API key in `IDEMCORE_API_KEY` (or pass `apiKey`).

## Quickstart with the Langfuse JS SDK

```ts
import { Langfuse } from "langfuse";
import { IdemcoreLangfuseClient } from "@idemcore/langfuse";

const langfuse = new Langfuse(); // reads LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY
const client = new IdemcoreLangfuseClient({ langfuse }); // reads IDEMCORE_API_KEY

const result = await client.chat("Explain idempotency in one sentence.");
console.log(result.content, result.receiptVerified);

await client.flush();
await langfuse.flushAsync();
```

## Quickstart with the built-in fallback client

```ts
import { FallbackLangfuseClient, IdemcoreLangfuseClient } from "@idemcore/langfuse";

const langfuse = new FallbackLangfuseClient();
const client = new IdemcoreLangfuseClient({ langfuse });

const result = await client.chat("Hello");
for (const generation of langfuse.generations) {
  console.log(generation.metadata, generation.scores);
}
```

Attach a generation to an existing trace, or record on an existing generation:

```ts
const trace = langfuse.trace({ name: "rag-pipeline" });
const result = await client.chat("Summarize the context.", { trace });
```

## Record a receipt by hand

```ts
import { recordReceiptOnGeneration } from "@idemcore/langfuse";

const generation = langfuse.trace({ name: "evaluation" }).generation({ name: "answer" });
const check = recordReceiptOnGeneration(generation, receipt);
console.log(check.valid, check.reason);
```

`recordReceiptOnGeneration` accepts a duck-typed generation, trace, span, or plain object. When the target has no `score()` method, the score is written to the given `trace` or `langfuse` client instead. With `{ strictReceipts: true }` it records the failed metadata and the `0` score, then throws `IdemcoreReceiptError`.

## Receipt verification

Each response receipt is verified offline with Ed25519 over the canonical JSON payload (sorted keys, compact separators, signature fields excluded) and its SHA-256 digest.

```ts
import { verifyReceipt } from "@idemcore/langfuse";

const check = verifyReceipt(result.receipt, { expectedSha256: result.receiptSha256 ?? undefined });
console.log(check.valid, check.reason, check.keyId);
```

- `verifyReceipts: true` (default): records the metadata and the `idemcore_receipt_verified` score.
- `strictReceipts: true`: still records the failed metadata and the `0` score, marks the generation with level `ERROR`, then throws `IdemcoreReceiptError` (the error carries the call result).
- `publicKey`: use your own Ed25519 public key instead of the bundled Idemcore production keys.
- `receiptLogPath: "receipts.jsonl"`: append one JSON line per call with the receipt and its verification outcome.

```ts
const client = new IdemcoreLangfuseClient({
  langfuse,
  strictReceipts: true,
  receiptLogPath: "receipts.jsonl",
});
```

## Generation metadata and scores

| Key | Meaning |
| --- | --- |
| `idemcore_receipt_present` | Whether the response carried a receipt |
| `idemcore_receipt_sha256` | Canonical SHA-256 digest of the receipt |
| `idemcore_receipt_verified` | Offline verification result |
| `idemcore_receipt_key_id` | Receipt signing key id, when present |
| `idemcore_receipt_reason` | Failure reason, recorded when verification fails (for example `missing_receipt`, `invalid_signature`, `sha256_mismatch`) |

| Score | Value |
| --- | --- |
| `idemcore_receipt_verified` | `1` when the receipt verifies; `0` when it is missing, malformed, or tampered (with a short failure reason as the comment) |

API keys, authorization headers, receipt signatures, public keys, and internal compute fields are never written to Langfuse traces, generations, metadata, or scores.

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
