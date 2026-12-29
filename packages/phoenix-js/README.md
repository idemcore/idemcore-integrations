# @idemcore/phoenix

Arize Phoenix / OpenInference tracing and evaluation integration for [Idemcore](https://idemcore.net) hosted models with signed receipt verification. `@idemcore/phoenix` is the TypeScript/Node.js counterpart of the Python package `idemcore-phoenix`: it wraps Idemcore chat completions in OpenInference LLM spans that carry the receipt verification result, and records an evaluation score for each receipt.

- Calls `https://api.idemcore.net/v1/chat/completions` (OpenAI-compatible) through the built-in `fetch`.
- Sends `temperature: 0` on every request; a different `temperature` passed in options is overridden.
- Supports `qwen3-30b-a3b-fp8` (default), `qwen3-coder-30b-a3b-fp8` and `qwen3-vl-30b-a3b-fp8`.
- `IdemcorePhoenixClient` / `createIdemcorePhoenixClient` open one OpenInference LLM span per call through any duck-typed OpenTelemetry `Tracer` (for example from `@opentelemetry/sdk-trace-node` or an Arize Phoenix setup).
- `recordReceiptOnPhoenixSpan` helper for existing spans.
- Built-in in-memory `FallbackPhoenixTracer`, `FallbackPhoenixSpan`, and `InMemoryAnnotationStore`, so the package and its tests run offline.
- `ReceiptLedger`, optional JSONL `receiptLogPath`, and offline Ed25519 + canonical SHA-256 `verifyReceipt()` built on `node:crypto`.
- ESM + CJS + TypeScript declarations (`.d.ts` / `.d.cts`), no runtime dependencies, Node.js 18 or newer.

## Install

```bash
npm install @idemcore/phoenix
```

`@opentelemetry/api` and `@arizeai/openinference-semantic-conventions` are optional peer dependencies. Install an OpenTelemetry SDK when you export spans:

```bash
npm install @opentelemetry/api @opentelemetry/sdk-trace-node @opentelemetry/exporter-trace-otlp-http
```

Set `IDEMCORE_API_KEY` in the environment, or pass `apiKey` in the options.

## Quickstart with Arize Phoenix / OpenTelemetry

```ts
import { NodeTracerProvider } from "@opentelemetry/sdk-trace-node";
import { OTLPTraceExporter } from "@opentelemetry/exporter-trace-otlp-http";
import { BatchSpanProcessor } from "@opentelemetry/sdk-trace-base";
import { IdemcorePhoenixClient } from "@idemcore/phoenix";

// Point the exporter at your Phoenix collector (default Phoenix OTLP endpoint: http://localhost:6006/v1/traces).
const provider = new NodeTracerProvider({
  spanProcessors: [new BatchSpanProcessor(new OTLPTraceExporter({ url: "http://localhost:6006/v1/traces" }))],
});
provider.register();

const client = new IdemcorePhoenixClient({
  tracer: provider.getTracer("@idemcore/phoenix"), // reads IDEMCORE_API_KEY
});
const result = await client.chat("Explain receipt verification in one sentence.");
console.log(result.content, result.receiptVerified, result.scoreValue);
await provider.shutdown();
```

A tracer provider also works directly:

```ts
const client = new IdemcorePhoenixClient({ tracerProvider: provider });
```

## Offline quickstart with `FallbackPhoenixTracer`

```ts
import { FallbackPhoenixTracer, IdemcorePhoenixClient } from "@idemcore/phoenix";

const tracer = new FallbackPhoenixTracer();
const client = new IdemcorePhoenixClient({ tracer });

const result = await client.chat("Hello");
const span = tracer.spans[0]!;
console.log(span.attributes["openinference.span.kind"]); // LLM
console.log(span.attributes["idemcore.receipt.verified"]);
console.log(tracer.annotations); // evaluation records
```

## `recordReceiptOnPhoenixSpan`

```ts
import { InMemoryAnnotationStore, recordReceiptOnPhoenixSpan } from "@idemcore/phoenix";

const annotations = new InMemoryAnnotationStore();
const span = tracer.startSpan("verify");
const record = recordReceiptOnPhoenixSpan(span, receipt, {
  annotationSink: annotations,
  emitReceiptPayload: true,
});
span.end();
console.log(record.valid, record.score);
```

`annotationSink` may be an `InMemoryAnnotationStore`, a list, a callback, or an object with `recordAnnotation`, `logAnnotation`, `logEvaluation`, `append`, or `add`. When the client uses a `FallbackPhoenixTracer` and no sink is given, annotations are stored in `tracer.annotations`.

## Span attributes

| Attribute | Description |
| --- | --- |
| `openinference.span.kind` | `LLM` |
| `llm.provider` / `llm.system` | `idemcore` |
| `llm.model_name` | Model used for the call |
| `llm.invocation_parameters` | JSON with `temperature: 0` (plus `max_tokens` / `stop` when set) |
| `llm.token_count.prompt` / `.completion` / `.total` | Token usage from the response |
| `input.value` / `output.value` | Request messages and response text (`recordContent: false` disables them) |
| `llm.input_messages.*` / `llm.output_messages.*` | Flattened OpenInference messages |
| `idemcore.receipt.present` | Whether the response carried a receipt |
| `idemcore.receipt.sha256` | Canonical SHA-256 digest of the receipt |
| `idemcore.receipt.verified` | Result of offline Ed25519 verification |
| `idemcore.receipt.key_id` | Signing key id |
| `idemcore.receipt.reason` | Failure reason (missing, malformed, or tampered receipt) |
| `idemcore_receipt_verified` | Evaluation score, `1.0` or `0.0`, also recorded as an annotation |

Span events:

- `idemcore.receipt.verification_failed` when the receipt is missing, malformed, or tampered.
- `idemcore.receipt.payload` (optional, `emitReceiptPayload: true`) with the redacted canonical receipt JSON, named `receipts/<sha256>.json`.

## Redacted receipt payload

The optional receipt payload keeps the canonical signed fields but omits the raw signature, the embedded public key, API keys, authorization values, and internal compute fields. The full signed receipt stays in the `ReceiptLedger` and the optional JSONL receipt log (for example `receipts.jsonl`) for offline verification.

## Strict mode

With `strictReceipts: true`, a missing, malformed, or tampered receipt is still recorded (failed attributes, failure event, and `0.0` score), the span is marked with an error status, and `IdemcoreReceiptError` is raised.

## Secrets

API keys and authorization headers are sent in the HTTP request and are never written to spans, span events, or annotation records.

## Supported hosted models

- `qwen3-30b-a3b-fp8` (default)
- `qwen3-coder-30b-a3b-fp8`
- `qwen3-vl-30b-a3b-fp8`

## Receipt verification keys

Receipt verification follows the Idemcore SDK. It accepts the `r1`, `r2` and `r6-draft` receipt formats and checks the Ed25519 signature over the `idemcore-receipt/r1` domain and the canonical receipt body. By default it trusts the bundled Idemcore production public keys. Pass `publicKey` to trust your own key instead.

## License

Apache-2.0
