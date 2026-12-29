# @idemcore/opentelemetry

OpenTelemetry instrumentation for [Idemcore](https://idemcore.net) hosted models. `@idemcore/opentelemetry` wraps Idemcore chat completions in trace spans that carry the OpenTelemetry GenAI semantic convention attributes together with Idemcore signed-receipt attributes, and adds a span event whenever a receipt is missing, malformed, or fails offline verification.

- Calls `https://api.idemcore.net/v1/chat/completions` (OpenAI-compatible) through the built-in `fetch`.
- Sends `temperature: 0` on every request; a different `temperature` passed in options is overridden.
- Supports `qwen3-30b-a3b-fp8` (default), `qwen3-coder-30b-a3b-fp8` and `qwen3-vl-30b-a3b-fp8`.
- `ReceiptLedger`, optional JSONL `receiptLogPath`, and offline Ed25519 + canonical SHA-256 `verifyReceipt()` built on `node:crypto`.
- Works with any `@opentelemetry/api` `Tracer` (duck-typed). Without one, a small built-in in-memory `FallbackTracer` keeps the same span API.
- ESM + CJS + TypeScript declarations, no runtime dependencies, Node.js 18 or newer.

## Install

```bash
npm install @idemcore/opentelemetry
```

`@opentelemetry/api` is an optional peer dependency; install it together with an OpenTelemetry SDK when you export spans:

```bash
npm install @opentelemetry/api @opentelemetry/sdk-trace-base
```

Set `IDEMCORE_API_KEY` in the environment, or pass `apiKey` in the options.

## Quickstart with the OpenTelemetry JS SDK

```ts
import {
  BasicTracerProvider,
  InMemorySpanExporter,
  SimpleSpanProcessor,
} from "@opentelemetry/sdk-trace-base";
import { instrumentIdemcore } from "@idemcore/opentelemetry";

const exporter = new InMemorySpanExporter();
const provider = new BasicTracerProvider({
  spanProcessors: [new SimpleSpanProcessor(exporter)],
});

const client = instrumentIdemcore({ tracerProvider: provider }); // reads IDEMCORE_API_KEY
const result = await client.chat("Explain idempotency in one sentence.");
console.log(result.content, result.receiptVerified);

for (const span of exporter.getFinishedSpans()) {
  console.log(span.name, span.attributes);
}
```

With `@opentelemetry/sdk-node`, start the SDK before creating the client and pass a tracer from the API:

```ts
import { NodeSDK } from "@opentelemetry/sdk-node";
import { OTLPTraceExporter } from "@opentelemetry/exporter-trace-otlp-http";
import { trace } from "@opentelemetry/api";
import { IdemcoreTracedClient } from "@idemcore/opentelemetry";

const sdk = new NodeSDK({ traceExporter: new OTLPTraceExporter() });
sdk.start();

const client = new IdemcoreTracedClient({ tracer: trace.getTracer("@idemcore/opentelemetry") });
await client.chat([{ role: "user", content: "Hello" }]);
await sdk.shutdown();
```

Without an OpenTelemetry tracer, `new IdemcoreTracedClient()` uses the built-in `FallbackTracer`; its spans are available as `(client.tracer as FallbackTracer).spans`.

## instrumentIdemcore

```ts
import { instrumentIdemcore, IdemcoreTracedClient } from "@idemcore/opentelemetry";

// Create a traced client.
const client = instrumentIdemcore({ model: "qwen3-vl-30b-a3b-fp8", strictReceipts: true });

// Rebind an existing client to a tracer.
const existing = new IdemcoreTracedClient();
instrumentIdemcore(existing, { tracer: provider.getTracer("app") });

// Wrap any chat caller; the wrapper returns the receipt and its verification result.
const traced = instrumentIdemcore(async (messages) => myOwnCall(messages), { tracer });
const out = await traced("Hello");
console.log(out.content, out.receiptVerified);
```

## recordReceiptOnSpan

Attach receipt attributes to a span you manage yourself:

```ts
import { recordReceiptOnSpan } from "@idemcore/opentelemetry";

tracer.startActiveSpan("evaluate", (span) => {
  const check = recordReceiptOnSpan(span, receipt);
  if (!check.valid) console.warn("receipt rejected:", check.reason);
  span.end();
});
```

## Receipt verification

Each response receipt is verified offline with Ed25519 over the canonical JSON payload (sorted keys, compact separators, signature fields excluded) and its SHA-256 digest.

```ts
import { verifyReceipt } from "@idemcore/opentelemetry";

const check = verifyReceipt(result.receipt, { expectedSha256: result.receiptSha256 ?? undefined });
console.log(check.valid, check.reason, check.keyId);
```

- `verifyReceipts: true` (default): records `idemcore.receipt.verified` and adds an `idemcore.receipt.verification_failed` span event when the receipt is missing, malformed, or tampered.
- `strictReceipts: true`: additionally sets the span status to error and throws `IdemcoreReceiptError`.
- `publicKey`: use your own Ed25519 public key instead of the bundled Idemcore production keys.
- `receiptLogPath: "receipts.jsonl"`: append one JSON line per call with the receipt and its verification outcome.

```ts
import { IdemcoreTracedClient } from "@idemcore/opentelemetry";

const client = new IdemcoreTracedClient({
  strictReceipts: true,
  receiptLogPath: "receipts.jsonl",
});
```

## Span attributes

| Attribute | Meaning |
| --- | --- |
| `gen_ai.system` | Always `idemcore` |
| `gen_ai.operation.name` | `chat` |
| `gen_ai.request.model` | Requested model |
| `gen_ai.request.temperature` | Always `0` |
| `gen_ai.request.max_tokens` | Max tokens, when set |
| `gen_ai.response.id` | Response id |
| `gen_ai.response.model` | Model reported by the response |
| `gen_ai.response.finish_reasons` | Finish reasons of the choices |
| `gen_ai.usage.input_tokens` | Prompt tokens |
| `gen_ai.usage.output_tokens` | Completion tokens |
| `server.address` | API host name |
| `error.type` | HTTP status or exception type on failure |
| `idemcore.receipt.present` | Whether the response carried a receipt |
| `idemcore.receipt.sha256` | Canonical SHA-256 digest of the receipt |
| `idemcore.receipt.verified` | Offline verification result |
| `idemcore.receipt.key_id` | Receipt signing key id, when present |

The span event `idemcore.receipt.verification_failed` carries `idemcore.receipt.reason` (for example `missing_receipt`, `invalid_signature`, `sha256_mismatch`).

API keys, authorization headers, receipt signatures, public keys, and internal compute fields are never written to spans or events.

## Options

| Option | Default | Description |
| --- | --- | --- |
| `apiKey` | `IDEMCORE_API_KEY` | API key sent as a bearer token. |
| `baseUrl` | `https://api.idemcore.net/v1` | API base URL; `/chat/completions` is appended. |
| `model` | `qwen3-30b-a3b-fp8` | Default model; can be overridden per call. |
| `fetch` | `globalThis.fetch` | Custom fetch implementation, for example in tests. |
| `tracer` / `tracerProvider` | `FallbackTracer` | Duck-typed OpenTelemetry tracer or provider. |
| `verifyReceipts` | `true` | Verify receipts offline. |
| `strictReceipts` | `false` | Fail closed on a missing or invalid receipt. |
| `receiptLogPath` | unset | JSONL file that receives one line per call. |
| `receiptLedger` | new ledger | Shared `ReceiptLedger` instance. |
| `maxRetries` | `2` | Retries for transient HTTP errors. |

## Supported models

- `qwen3-30b-a3b-fp8` (default)
- `qwen3-coder-30b-a3b-fp8`
- `qwen3-vl-30b-a3b-fp8`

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
