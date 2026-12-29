# @idemcore/datadog

Datadog LLM Observability integration for Idemcore hosted models with signed receipt verification.

`@idemcore/datadog` wraps Idemcore chat completions and attaches signed receipt metadata
(`receipt_id`, `chain_digest`, `model`, `verified`, and related proof fields) to Datadog LLM
spans and annotations. Receipts are verified offline with Ed25519 and canonical SHA-256 through
Node's built-in `node:crypto`. The package has zero runtime dependencies; `dd-trace` is an
optional peer dependency and is never imported directly.

## Install

```bash
npm install @idemcore/datadog
# optional, when you use Datadog tracing in your app
npm install dd-trace
```

Requires Node.js 18 or newer.

## Quickstart

```ts
import tracer from "dd-trace";
import { createIdemcoreDatadogClient } from "@idemcore/datadog";

tracer.init({ llmobs: { mlApp: "my-app" } });

const client = createIdemcoreDatadogClient({
  // apiKey defaults to IDEMCORE_API_KEY
  model: "qwen3-30b-a3b-fp8",
  llmobs: tracer.llmobs, // duck-typed dd-trace LLM Observability
  mlApp: "my-app",
});

const result = await client.chat("Summarize the receipt format.");
console.log(result.content, result.receiptVerified, result.metadata["idemcore.receipt.sha256"]);
```

When no `llmobs` target is passed, spans are kept in memory by a `FallbackDatadogLLMObs`:

```ts
import { FallbackDatadogLLMObs, createIdemcoreDatadogClient } from "@idemcore/datadog";

const obs = new FallbackDatadogLLMObs();
const client = createIdemcoreDatadogClient({ llmobs: obs });
await client.chat("Hello");
console.log(obs.spans[0]?.metadata, obs.evaluations);
```

## Recording receipts with `recordReceiptInDatadog()`

```ts
import { recordReceiptInDatadog } from "@idemcore/datadog";

const client = createIdemcoreDatadogClient();
await client.chat("Hello", { record: false });

const record = await recordReceiptInDatadog(
  tracer.llmobs, // or a plain dd-trace span, or a FallbackDatadogLLMObs
  client.lastReceipt,
  { attachReceipt: true },
);
console.log(record.evaluation.value);
```

Supported targets:

- Duck-typed `dd-trace` LLM Observability: `trace({ kind: "llm", name, modelName, modelProvider: "idemcore", mlApp }, fn)`,
  `annotate(span, { inputData, outputData, metadata, tags, metrics })`,
  `submitEvaluation(spanContext, { label: "idemcore_receipt_verified", metricType: "score", value, tags })`,
  and `exportSpan(span)`.
- Plain `dd-trace`-style spans with `setTag` / `addTags`.
- `FallbackDatadogLLMObs` (in-memory, with `FallbackLLMSpan`) and `NoOpDatadogLLMObs`.

## Disabled mode

```ts
const client = createIdemcoreDatadogClient({ enabled: false });
const result = await client.chat("Hello"); // inference and receipt verification still run; no span is written
console.log(result.verified);
```

## Privacy and strict modes

```ts
const client = createIdemcoreDatadogClient({ privacyMode: true, strictReceipts: true });
```

- `privacyMode: true` replaces prompt and output content in span `inputData` / `outputData`
  with `[redacted]` while keeping receipt hashes, proofs, and evaluations.
- `strictReceipts: true` fails closed: the span is annotated with failure metadata and the
  evaluation `0` is submitted, then `IdemcoreReceiptError` is thrown.

## Span metadata

| Field | Description |
| --- | --- |
| `idemcore.receipt.present` | Whether a receipt was returned |
| `idemcore.receipt.sha256` | Canonical SHA-256 hex digest of the receipt payload |
| `idemcore.receipt.verified` | Ed25519 + SHA-256 verification status |
| `idemcore.receipt.key_id` | Signing key identifier from the receipt |
| `idemcore.receipt.id` / `receipt_id` | Receipt identifier from the receipt |
| `chain_digest` | Chain digest, when present in the receipt |
| `model` | Model that produced the completion |
| `verified` | Same status as `idemcore.receipt.verified` |
| `idemcore.receipt.reason` | Failure reason when verification fails |
| `idemcore_receipt_verified` | Evaluation score: `1` when verified, `0` when missing, malformed, or tampered |
| `receipts/<sha256>.json` | Optional redacted canonical receipt payload (`attachReceipts: true`) |

The optional payload stores the canonical receipt payload with the raw signature, the embedded
public key, API keys, authorization values, and internal compute fields removed. The raw signature
and embedded public key are kept in the in-memory `ReceiptLedger` and the optional JSONL receipt
log (`receiptLogPath`) for offline verification.

## Offline receipt verification

```ts
import { readReceiptLog, verifyReceipt } from "@idemcore/datadog";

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
