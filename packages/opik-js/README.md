# @idemcore/opik

Comet Opik tracing, span metadata, and feedback-score integration for [Idemcore](https://idemcore.net) inference. `@idemcore/opik` logs Idemcore chat completions to Comet Opik as traces and spans, writes Idemcore signed-receipt metadata to trace or span `metadata`, and records a numeric receipt verification feedback score.

- Calls `https://api.idemcore.net/v1/chat/completions` with the built-in `fetch` (Node >= 18), with zero runtime dependencies.
- `temperature: 0` is enforced on every request.
- Hosted models: `qwen3-30b-a3b-fp8` (default), `qwen3-coder-30b-a3b-fp8`, `qwen3-vl-30b-a3b-fp8`.
- `ReceiptLedger`, optional JSONL `receiptLogPath`, offline Ed25519 + canonical SHA-256 `verifyReceipt()`.
- Works with any duck-typed Comet Opik JS client (`trace()`), trace (`span()`), or span (`traceId`, `update()`, `score()`, `end()`); without one, the built-in in-memory `FallbackOpikClient`, `FallbackOpikTrace`, and `FallbackOpikSpan` keep the same API.
- Pairs with the Python package `idemcore-opik` and uses the same metadata keys, feedback score name, and attachment format.

## Install

```bash
npm install @idemcore/opik
npm install opik   # optional: the Comet Opik JS SDK
```

Set your API key in `IDEMCORE_API_KEY` (or pass `apiKey`).

## Quickstart with the Comet Opik JS SDK

```ts
import { Opik } from "opik";
import { IdemcoreOpikClient } from "@idemcore/opik";

const opik = new Opik({ projectName: "idemcore-evals" }); // reads OPIK_API_KEY
const client = new IdemcoreOpikClient({ opik, attachReceipts: true }); // reads IDEMCORE_API_KEY

const result = await client.chat("Explain idempotency in one sentence.");
console.log(result.content, result.receiptVerified, result.traceId, result.spanId);

await opik.flush();
```

Each call creates an Opik trace named `idemcore.chat` with an `llm` span underneath. The receipt metadata, output, and feedback score are recorded on the span. Pass `createSpan: false` to record them on the trace instead.

## Quickstart with an existing trace or span

```ts
import { Opik } from "opik";
import { IdemcoreOpikClient } from "@idemcore/opik";

const opik = new Opik();
const trace = opik.trace({ name: "my-pipeline", input: { q: "hello" } });
const span = trace.span({ name: "idemcore.chat", type: "llm" });

// Receipt metadata is added to this span.
const client = new IdemcoreOpikClient({ span, endObservation: false });
const result = await client.chat("hello");

// Or pass { trace } to create a child span under your trace.
span.end();
trace.end();
```

Pass `endObservation: false` to add metadata without ending the trace or span.

## Offline quickstart with `FallbackOpikClient`

```ts
import { FallbackOpikClient, recordReceiptInOpik } from "@idemcore/opik";

const opik = new FallbackOpikClient("offline-check");
const outcome = recordReceiptInOpik(opik, receipt, { attachReceipt: true });
console.log(outcome.valid, outcome.metadata, outcome.scoreValue);

for (const span of opik.spans) console.log(span.metadata, span.attachments);
console.log(opik.feedback);
console.log(opik.attachments());
```

`FallbackOpikClient` keeps traces, spans, feedback scores, and attachments in memory, so tests run without the Opik SDK and without network access.

## `recordReceiptInOpik`

`recordReceiptInOpik(target, receipt, options)` verifies a receipt offline (or accepts a precomputed `verification`) and records it on any duck-typed Opik target:

- **Client** (Comet Opik JS `Opik`, `FallbackOpikClient`, or any object with `trace()`): creates a trace, and by default an `llm` span under it, with the receipt fields in metadata, then logs the feedback score with `span.score({ name, value, reason })`, falling back to `logFeedbackScore` / `log_feedback_score` or to the client batch methods `logSpansFeedbackScores` / `logTracesFeedbackScores`.
- **Trace** (object with `span()`): creates a child span by default, or updates the trace metadata with `trace.update({ metadata })` when `createSpan: false`.
- **Span** (object with `traceId`): updates the span metadata with `span.update({ metadata })` and logs the feedback score on the span.

Created or updated traces and spans are ended with `end()` unless `endObservation: false`. With `strictReceipts: true`, a missing, malformed, or tampered receipt is still recorded (failed metadata and a `0.0` score), and then `IdemcoreReceiptRecordError` is thrown (fail-closed). `IdemcoreOpikClient` throws `IdemcoreReceiptError` in the same case.

## Recorded fields

| Location | Key | Description |
| --- | --- | --- |
| Trace or span `metadata` | `idemcore.receipt.present` | Boolean indicating whether a receipt was returned |
| Trace or span `metadata` | `idemcore.receipt.sha256` | Canonical SHA-256 hex digest of the receipt payload |
| Trace or span `metadata` | `idemcore.receipt.verified` | Boolean Ed25519 + SHA-256 verification status |
| Trace or span `metadata` | `idemcore.receipt.key_id` | Signing key identifier from the receipt |
| Trace or span `metadata` | `idemcore.receipt.reason` | Failure reason when verification fails |
| Feedback score | `idemcore_receipt_verified` | `1.0` when verified; `0.0` when missing, malformed, or tampered |
| Attachment (optional) | `receipts/<sha256>.json` | Canonical receipt JSON payload with secrets and raw signatures omitted |

The optional attachment stores the canonical receipt payload with the raw signature, the embedded public key, API keys, authorization values, and internal compute fields removed. The file name carries the canonical SHA-256 digest of the full receipt. The raw signature and embedded public key are kept in the in-memory `ReceiptLedger` and the optional JSONL receipt log (for example `receipts.jsonl`) for offline verification, and are never written to Opik.

Attachments are stored on the in-memory fallback objects and on duck-typed objects that expose an `attachments` container. The Comet Opik JS SDK has no attachment parameter on traces or spans, so with that SDK the redacted attachment text is returned on the record result (`attachmentText`, `attachmentPath`) and is not uploaded.

## Supported hosted models

- `qwen3-30b-a3b-fp8` (default)
- `qwen3-coder-30b-a3b-fp8`
- `qwen3-vl-30b-a3b-fp8`

## Receipt verification keys

Receipt verification follows the Idemcore SDK. It accepts the `r1`, `r2` and `r6-draft` receipt formats and checks the Ed25519 signature over the `idemcore-receipt/r1` domain and the canonical receipt body. By default it trusts the bundled Idemcore production public keys. Pass `publicKey` to trust your own key instead.

## License

Apache-2.0. See [LICENSE](LICENSE).
