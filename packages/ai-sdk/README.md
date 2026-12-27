# @idemcore/ai-sdk

Vercel AI SDK `LanguageModelV1` provider for [Idemcore](https://idemcore.net).

Calls Idemcore's OpenAI-compatible `/v1/chat/completions` endpoint, preserves the signed Idemcore receipt on every completion and stream in `providerMetadata.idemcore`, and includes an offline Ed25519 `verifyReceipt()` helper backed by `@idemcore/sdk`.

## Installation

```bash
npm install @idemcore/ai-sdk ai
```

Requires Node.js 18 or newer (WebCrypto Ed25519).

## Quick Start

Set `IDEMCORE_API_KEY` in your environment or pass `apiKey` to `createIdemcore()`:

```ts
import { generateText } from "ai";
import { idemcore, verifyReceipt } from "@idemcore/ai-sdk";

const result = await generateText({
  model: idemcore("qwen3-vl-30b-a3b-fp8"),
  prompt: "Summarize what a signed inference receipt proves in two sentences.",
});

console.log(result.text);

const receiptMeta = result.providerMetadata?.idemcore;
console.log("receipt_sha256:", receiptMeta?.receipt_sha256);

if (receiptMeta) {
  const check = await verifyReceipt(receiptMeta);
  console.log("verified:", check.ok);
}
```

## Supported Models

- `qwen3-vl-30b-a3b-fp8`
- `qwen3-coder-30b-a3b-fp8`
- `qwen3-30b-a3b-fp8`

Any custom model string accepted by your Idemcore endpoint can also be passed to `idemcore(modelId)`.

## Configuration

Use `createIdemcore` to customize credentials, endpoint URL, default headers, privacy mode, or `fetch`:

```ts
import { createIdemcore } from "@idemcore/ai-sdk";

const provider = createIdemcore({
  apiKey: process.env.IDEMCORE_API_KEY,
  baseURL: "https://api.idemcore.net/v1",
  privacy: "hash_only", // or "full"
  headers: {
    "x-app-name": "my-service",
  },
});

const model = provider("qwen3-30b-a3b-fp8");
```

## Streaming

`doStream` streams Server-Sent Events from `/v1/chat/completions` and attaches `providerMetadata.idemcore.receipt` and `providerMetadata.idemcore.receipt_sha256` on the final `finish` part:

```ts
import { streamText } from "ai";
import { idemcore, verifyReceipt } from "@idemcore/ai-sdk";

const stream = streamText({
  model: idemcore("qwen3-coder-30b-a3b-fp8"),
  prompt: "List three properties of deterministic APIs.",
});

for await (const delta of stream.textStream) {
  process.stdout.write(delta);
}

const metadata = await stream.providerMetadata;
if (metadata?.idemcore) {
  const check = await verifyReceipt(metadata);
  console.log("\nReceipt verified:", check.ok);
}
```

## Receipt Metadata & Verification

Every response carrying an Idemcore receipt populates `providerMetadata.idemcore`:

| Field | Description |
| --- | --- |
| `receipt` | The signed Idemcore receipt JSON object returned by the API. |
| `receipt_sha256` | Lowercase hex SHA-256 digest of the canonical receipt JSON (or the value from `X-Idemcore-Receipt-Sha256` if sent). |
| `receiptId` | Receipt identifier (`receipt.receipt_id`), when present. |
| `privacy` | Receipt privacy mode (`hash_only` or `full`), when present. |
| `salt` | Disclosure salt, when returned by the API. |

`verifyReceipt(input, options?)` accepts either:
- a raw receipt object,
- `providerMetadata.idemcore`, or
- the full `providerMetadata` object from `generateText` / `streamText`.

It delegates to `@idemcore/sdk`'s offline Ed25519 verifier (using the bundled Idemcore public key by default, or custom `keys` via `options`).

## Development

```bash
npm install
npm run typecheck
npm run build
npm test
```

## License

Apache-2.0
