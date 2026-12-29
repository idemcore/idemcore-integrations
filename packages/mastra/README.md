# @idemcore/mastra

Mastra-compatible model adapter for [Idemcore](https://idemcore.net) hosted models. Mastra agents and
workflows call Idemcore through the Vercel AI SDK `LanguageModelV1` contract, and every response
carries a signed receipt that can be verified offline.

- Calls `https://api.idemcore.net/v1/chat/completions` (OpenAI-compatible).
- Sends `temperature: 0` on every request, whatever temperature the caller asks for.
- Supports `qwen3-30b-a3b-fp8` (default), `qwen3-coder-30b-a3b-fp8` and `qwen3-vl-30b-a3b-fp8`.
- Supports non-streaming (`doGenerate`), streaming (`doStream`), tool calls and JSON object modes.
- Attaches the signed receipt and its canonical SHA-256 digest to
  `providerMetadata.idemcore.idemcore_receipt` (generate results and stream `finish` parts).
- Records receipts in a `ReceiptLedger`, optionally appends them to a JSONL log, and exports an
  offline Ed25519 + canonical SHA-256 `verifyReceipt()` built on `node:crypto`.
- ESM + CJS + TypeScript declarations, no runtime dependencies.

## Install

```bash
npm install @idemcore/mastra @mastra/core
```

Set `IDEMCORE_API_KEY` in the environment, or pass `apiKey` in the options.

## Quickstart with a Mastra `Agent`

```ts
import { Agent } from "@mastra/core/agent";
import { idemcoreModel, verifyReceipt } from "@idemcore/mastra";

const agent = new Agent({
  name: "support-assistant",
  instructions: "Answer briefly and politely.",
  model: idemcoreModel("qwen3-30b-a3b-fp8", {
    receiptLogPath: "./receipts.jsonl",
  }),
});

const result = await agent.generate("What is a signed inference receipt?");
console.log(result.text);

const receipt = result.providerMetadata?.idemcore?.idemcore_receipt;
console.log(verifyReceipt(receipt));
```

## Provider factory

```ts
import { Agent } from "@mastra/core/agent";
import { createIdemcoreMastraProvider } from "@idemcore/mastra";

const idemcore = createIdemcoreMastraProvider({
  // apiKey: process.env.IDEMCORE_API_KEY (default)
  // baseUrl: process.env.IDEMCORE_BASE_URL ?? "https://api.idemcore.net/v1"
  receiptLogPath: "./receipts.jsonl",
});

const agent = new Agent({
  name: "analyst",
  instructions: "Use the tools when helpful.",
  model: idemcore("qwen3-coder-30b-a3b-fp8"),
});

const stream = await agent.stream("Summarise the Apache-2.0 license in one sentence.");
for await (const chunk of stream.textStream) process.stdout.write(chunk);

// Models created by one provider share its ledger.
console.log(idemcore.receipts.length);
```

`idemcore(modelId)`, `idemcore.languageModel(modelId)` and `idemcore.chat(modelId)` return the
same kind of model. Omit `modelId` to use `qwen3-30b-a3b-fp8`.

## Receipts

Each signed receipt is recorded in the ledger and exposed on the model and on the provider:

| Member | Description |
| --- | --- |
| `ledger` | The `ReceiptLedger` instance. |
| `lastReceipt` | Copy of the latest receipt, or `null`. |
| `lastReceiptEntry` | Latest entry (`receipt`, `receiptSha256`, `responseId`, `model`, `recordedAt`). |
| `receipts` | Copies of all recorded receipts. |
| `receiptEntries` | Copies of all recorded entries. |
| `clearReceipts()` | Empties the ledger. |

When `receiptLogPath` is set, each response with a receipt appends one JSON line with
`recordedAt`, `provider`, `model`, `responseId`, `streamed`, `receipt` and `receiptSha256`.

### Verify a receipt offline

```ts
import { verifyReceipt } from "@idemcore/mastra";

// Accepts a raw receipt, { receipt, receiptSha256 }, a generate result,
// a stream finish part, or a ledger entry.
const check = verifyReceipt(idemcore.lastReceiptEntry, {
  // publicKey: optional pinned Ed25519 public key; defaults to the bundled Idemcore production keys
});
if (!check.valid) throw new Error("Receipt check failed: " + check.reason);
```

`verifyReceipt()` recomputes the canonical SHA-256 digest of the receipt payload and checks the
Ed25519 signature. It needs no network access.

## Options

| Option | Default | Description |
| --- | --- | --- |
| `apiKey` | `IDEMCORE_API_KEY` | Bearer token for the Idemcore API. |
| `baseUrl` | `IDEMCORE_BASE_URL` or `https://api.idemcore.net/v1` | API base URL. |
| `headers` | none | Extra headers sent with every request. |
| `fetch` | global `fetch` | Custom fetch implementation. |
| `receiptLogPath` | none | JSONL file that receives one line per receipt. |
| `receiptLedger` | new ledger | Share an existing `ReceiptLedger`. |
| `maxTokens`, `stopSequences`, `seed` | none | Defaults used when a call does not set them. |
| `extraBody` | none | Extra request body fields; `temperature` and `stream` are always set by the adapter. |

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
