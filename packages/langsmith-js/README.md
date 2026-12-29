# @idemcore/langsmith

LangSmith tracing, run metadata, and feedback evaluation integration for Idemcore inference. `@idemcore/langsmith` logs Idemcore chat completions to LangSmith as runs, writes Idemcore signed-receipt metadata to run `extra.metadata`, and records a numeric receipt verification feedback score.

- Calls `https://api.idemcore.net/v1/chat/completions` with the built-in `fetch` (Node >= 18), with zero runtime dependencies.
- `temperature: 0` is enforced on every request.
- Hosted models: `qwen3-30b-a3b-fp8` (default), `qwen3-coder-30b-a3b-fp8`, `qwen3-vl-30b-a3b-fp8`.
- `ReceiptLedger`, optional JSONL `receiptLogPath`, offline Ed25519 + canonical SHA-256 `verifyReceipt()`.
- Works with any duck-typed LangSmith JS `Client` (`createRun`, `updateRun`, `createFeedback`) or `RunTree` (`extra.metadata`, `attachments`); without one, a small built-in in-memory `FallbackLangsmithClient` keeps the same API.
- Pairs with the Python package `idemcore-langsmith` and uses the same metadata keys, feedback key, and attachment format.

## Install

```bash
npm install @idemcore/langsmith
npm install langsmith   # optional: the LangSmith JS SDK
```

Set your API key in `IDEMCORE_API_KEY` (or pass `apiKey`).

## Quickstart with the LangSmith JS SDK

```ts
import { Client } from "langsmith";
import { IdemcoreLangsmithClient } from "@idemcore/langsmith";

const langsmith = new Client(); // reads LANGSMITH_API_KEY
const client = new IdemcoreLangsmithClient({ langsmith, projectName: "idemcore-evals" }); // reads IDEMCORE_API_KEY

const result = await client.chat("Explain idempotency in one sentence.");
console.log(result.content, result.receiptVerified, result.runId);

await client.flush();
```

To record on an existing `RunTree`, pass it as `runTree`. The receipt fields are merged into the run tree metadata; the run tree is left open unless `endRun: true` is set.

```ts
import { RunTree } from "langsmith";
import { IdemcoreLangsmithClient } from "@idemcore/langsmith";

const runTree = new RunTree({ name: "my-pipeline", run_type: "chain", inputs: {} });
await runTree.postRun();

const client = new IdemcoreLangsmithClient({ runTree });
await client.chat("Hello");
console.log(runTree.metadata);
```

## Quickstart with the built-in fallback client

```ts
import { FallbackLangsmithClient, FallbackRunTree, IdemcoreLangsmithClient } from "@idemcore/langsmith";

const langsmith = new FallbackLangsmithClient("idemcore-evals");
const client = new IdemcoreLangsmithClient({ langsmith });

const result = await client.chat("Hello");
for (const run of langsmith.runs) {
  console.log(run.extra.metadata);
}
console.log(langsmith.feedback);

const tree = new FallbackRunTree();
await new IdemcoreLangsmithClient({ runTree: tree }).chat("Hello");
console.log(tree.metadata, tree.feedback);
```

## Record a receipt by hand

```ts
import { recordReceiptInLangsmith } from "@idemcore/langsmith";

const check = recordReceiptInLangsmith(langsmith, receipt, { outputs: answer });
console.log(check.valid, check.reason, check.scoreValue, check.runId);

const attached = recordReceiptInLangsmith(langsmith, receipt, { attachReceipt: true });
console.log(attached.attachmentPath); // receipts/<sha256>.json
```

`recordReceiptInLangsmith` accepts a duck-typed LangSmith `Client`, a `RunTree`, a `FallbackLangsmithClient`, a `FallbackRunTree`, a plain object, or `null`. With a client, a new run named `idemcore.chat` is created (or the run given as `runId` is updated) with the receipt fields in `extra.metadata`. With a run tree, the fields are merged into the run metadata. With `{ strictReceipts: true }` it records the failed metadata and the `0.0` feedback score, then throws `IdemcoreReceiptRecordError`.

## Receipt verification

Each response receipt is verified offline with Ed25519 over the canonical JSON payload (sorted keys, compact separators, signature fields excluded) and its SHA-256 digest.

```ts
import { verifyReceipt } from "@idemcore/langsmith";

const check = verifyReceipt(result.receipt, { expectedSha256: result.receiptSha256 ?? undefined });
console.log(check.valid, check.reason, check.keyId);
```

- `verifyReceipts: true` (default): records the metadata and the `idemcore_receipt_verified` feedback score.
- `strictReceipts: true`: still records the failed run metadata and the `0.0` feedback score, then throws `IdemcoreReceiptError` (the error carries the call result).
- `publicKey`: use your own Ed25519 public key instead of the bundled Idemcore production keys.
- `receiptLogPath: "receipts.jsonl"`: append one JSON line per call with the receipt and its verification outcome.

```ts
const client = new IdemcoreLangsmithClient({
  langsmith,
  strictReceipts: true,
  attachReceipts: true,
  receiptLogPath: "receipts.jsonl",
});
```

## Run metadata, feedback, and attachments

| `extra.metadata` key | Meaning |
| --- | --- |
| `idemcore.receipt.present` | Whether the response carried a receipt |
| `idemcore.receipt.sha256` | Canonical SHA-256 digest of the receipt |
| `idemcore.receipt.verified` | Offline verification result |
| `idemcore.receipt.key_id` | Receipt signing key id, when present |
| `idemcore.receipt.reason` | Failure reason, recorded when verification fails (for example `missing_receipt`, `invalid_signature`, `sha256_mismatch`) |
| `idemcore.model` | Model that produced the response |
| `idemcore.response_id` | Response id |
| `idemcore.temperature` | Temperature sent with the request (always `0`) |

| Feedback key | Score |
| --- | --- |
| `idemcore_receipt_verified` | `1.0` when the receipt verifies; `0.0` when it is missing, malformed, or tampered (with a short non-sensitive comment) |

| Attachment | Content |
| --- | --- |
| `receipts/<sha256>.json` | Optional (`attachReceipts: true` or `attachReceipt: true`): the redacted canonical receipt payload |

The optional attachment stores the canonical signed payload fields with the raw signature, the embedded public key, API keys, authorization values, and internal compute fields removed. It is written as a LangSmith attachment tuple `["application/json", bytes]`. The file name `receipts/<sha256>.json` carries the canonical SHA-256 digest of the receipt. The raw signature stays in the in-memory `ReceiptLedger` and the optional JSONL receipt log, which are used for offline verification.

API keys, authorization headers, receipt signatures, public keys, and internal compute fields are never written to LangSmith runs, `extra.metadata`, outputs, feedback, or attachments. Request messages and response text are logged as run `inputs` and `outputs` after the same redaction; set `logInputs: false` or `logOutputs: false` to leave them out.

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
