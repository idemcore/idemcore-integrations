# @idemcore/llamaindex

LlamaIndex.TS `ToolCallLLM` provider for [Idemcore](https://idemcore.net) hosted models, with signed receipts that can be verified offline.

## Install

```bash
npm install @idemcore/llamaindex @llamaindex/core
```

## Quick start

```ts
import { IdemcoreLLM } from "@idemcore/llamaindex";

const llm = new IdemcoreLLM({
  apiKey: process.env.IDEMCORE_API_KEY,
  model: "qwen3-30b-a3b-fp8", // default
});

const response = await llm.chat({
  messages: [{ role: "user", content: "Summarise the benefits of signed inference receipts." }],
});
console.log(response.message.content);
```

The API key can also come from the `IDEMCORE_API_KEY` environment variable. The base URL defaults to
`https://api.idemcore.net/v1` and can be changed with the `baseUrl` option or `IDEMCORE_BASE_URL`.
A custom `fetch` implementation can be injected, which is convenient for tests.

### Models

- `qwen3-30b-a3b-fp8` (default)
- `qwen3-coder-30b-a3b-fp8`
- `qwen3-vl-30b-a3b-fp8`

Every request is sent with `temperature: 0`. A `temperature` value passed to the constructor or through
`additionalChatOptions` is ignored, and `llm.metadata.temperature` returns `0`.

## Streaming chat

```ts
const stream = await llm.chat({
  messages: [{ role: "user", content: "Write a haiku about receipts." }],
  stream: true,
});
for await (const chunk of stream) {
  process.stdout.write(chunk.delta);
}
```

## Completion

```ts
const completion = await llm.complete({ prompt: "Name three colours." });
console.log(completion.text);

const completionStream = await llm.complete({ prompt: "Name three colours.", stream: true });
for await (const chunk of completionStream) {
  process.stdout.write(chunk.text);
}
```

## Tool calling

```ts
const weather = {
  metadata: {
    name: "get_weather",
    description: "Get the weather for a city",
    parameters: { type: "object", properties: { city: { type: "string" } }, required: ["city"] },
  },
  call: ({ city }: { city: string }) => "sunny in " + city,
};

const result = await llm.exec({
  messages: [{ role: "user", content: "What is the weather in Hanoi?" }],
  tools: [weather as any],
});
console.log(result.toolCalls);
```

Tools are sent as OpenAI-style function tools. Tool calls come back on `message.options.toolCall`, and
tool results are read from `message.options.toolResult` (the shape LlamaIndex.TS uses after `exec`).
When streaming, tool-call deltas are reassembled and exposed on chunk `options.toolCall`; the final
chunk carries the complete tool calls with parsed arguments.

## Receipts

When the API returns a signed Idemcore receipt, it is attached to the response:

```ts
const res = await llm.chat({ messages: [{ role: "user", content: "Hello" }] });
console.log((res.raw as any).idemcore_receipt);
console.log((res.message.options as any).idemcore_receipt);
// { receipt: {...}, receiptSha256: "..." }
```

For streaming chat, the receipt is attached to the final chunk (`raw.idemcore_receipt` and
`options.idemcore_receipt`). Each receipt is also recorded in the model's `ReceiptLedger`:

```ts
llm.lastReceipt;
llm.lastReceiptEntry;
llm.receipts;
llm.receiptEntries;
llm.clearReceipts();
```

Verify a receipt offline with Node's built-in `node:crypto` (no native dependencies). Verification
checks the Ed25519 signature over the canonical JSON payload and, when an expected digest is
available, the canonical SHA-256 digest:

```ts
import { verifyReceipt } from "@idemcore/llamaindex";

const result = verifyReceipt(res);
console.log(result.valid, result.reason);
```

`verifyReceipt` accepts a raw receipt, the `idemcore_receipt` metadata object, a `ChatResponse` or a
`ChatResponseChunk`. Pass `{ publicKey, expectedSha256 }` to supply a public key or an expected digest
explicitly.

## Token usage

Token counts are kept on the raw response (`raw.usage`) and on `message.options.usage` (or
`options.usage` on the final streaming chunk).

## Development

```bash
npm install
npm run typecheck
npm test
npm run build
npm pack --dry-run
```

## Receipt verification keys

Receipt verification follows the Idemcore SDK. It accepts the `r1`, `r2` and `r6-draft` receipt formats and checks the Ed25519 signature over the `idemcore-receipt/r1` domain and the canonical receipt body. By default it trusts the bundled Idemcore production public keys. Pass `publicKey` to trust your own key instead.

## License

Apache-2.0
