# @idemcore/ai-sdk-provider

Vercel AI SDK provider for the [Idemcore](https://idemcore.net) API. Every
answer comes with a signed, independently verifiable, bit-exact receipt,
exposed on `providerMetadata.idemcore`.

This package implements the current `LanguageModelV4` / `ProviderV4`
specification used by the `ai` package v7 (`@ai-sdk/provider` v4).

Install guide: https://idemcore.net/integrations/ai-sdk

## Install

```bash
npm i ai @idemcore/ai-sdk-provider
export IDEMCORE_API_KEY=ick_...
```

Peer: `ai` >= 7. Depends on `@idemcore/sdk` 0.3.1 (r2 receipts) and
`@ai-sdk/provider` ^4.

## Quickstart

```ts
import { generateText, streamText } from "ai";
import { createIdemcore } from "@idemcore/ai-sdk-provider";

const idemcore = createIdemcore(); // reads IDEMCORE_API_KEY
const { text, providerMetadata } = await generateText({
  model: idemcore("your-model-id"),
  prompt: "Name the three primary colours.",
  maxOutputTokens: 64,
});

console.log(text);
console.log(providerMetadata?.idemcore?.receiptId); // rcpt_...
console.log(providerMetadata?.idemcore?.receipt);   // full signed receipt
```

Optional privacy (passed through as `providerOptions`):

```ts
await generateText({
  model: idemcore("your-model-id"),
  prompt: "Hello",
  providerOptions: { idemcore: { privacy: "hash_only" } },
});
```

Streaming yields text deltas. The receipt arrives on the final `finish` part
via `providerMetadata.idemcore`, once the answer is complete.

You can re-check a receipt locally with `verifyReceipt` (re-exported from
`@idemcore/sdk`).

## Tool calling

Since 0.1.3, `tools` and `toolChoice` are sent to every hosted model in the
OpenAI format, in both `generateText` and `streamText`. Tool calls come back as
`tool-call` content (streamed as `tool-input-*` parts), and every step,
including one that calls a tool, still carries a signed receipt.

```ts
import { generateText, jsonSchema, stepCountIs, tool } from "ai";
import { createIdemcore, verifyReceipt } from "@idemcore/ai-sdk-provider";

const idemcore = createIdemcore();
const result = await generateText({
  model: idemcore("qwen3.6-35b-a3b-idna"),
  prompt: "What is the weather in Hanoi right now?",
  tools: {
    get_weather: tool({
      description: "Get the current weather for a city.",
      inputSchema: jsonSchema<{ city: string }>({
        type: "object",
        properties: { city: { type: "string" } },
        required: ["city"],
      }),
      execute: async ({ city }) => ({ city, temp_c: 24, condition: "light rain" }),
    }),
  },
  stopWhen: stepCountIs(3), // call the tool, then answer
  maxOutputTokens: 128,
});

console.log(result.text);
const meta = result.providerMetadata?.idemcore as any;
const check = await verifyReceipt(meta.receipt, {
  messages: meta.promptMessages, // exact prompt the model saw, with the tools
  salt: meta.salt,
  outputTokenIds: meta.outputTokenIds,
});
console.log(check.ok); // true
```

- `toolChoice` supports `auto`, `none`, `required` and `{ type: "tool", toolName }`.
- For calls sent with tools, `providerMetadata.idemcore` also has
  `promptMessages` and `outputTokenIds` for offline verification.
- In `auto` mode a model may occasionally answer a live-data question itself
  instead of calling your tool. Use `toolChoice: "required"` (or name the tool)
  when a call must happen.
- Only function tools are sent; provider-defined tools produce an
  `unsupported` warning.

## Sampling

Idemcore decoding is greedy: **temperature is fixed at 0**. A non-zero
temperature throws before a request is made. Other sampling settings
(`topP`, `topK`, penalties, `seed`, `stopSequences`) produce `unsupported`
warnings.
`maxOutputTokens` is forwarded as the SDK's `maxTokens` (1–2048).

Auth is `IDEMCORE_API_KEY` (or `createIdemcore({ apiKey })`). Billing is
measured server-side in tokens.

Embeddings, image, and speech models are not available; those provider
methods throw `NoSuchModelError`.


## Models and timeouts

Hosted model ids include `qwen2.5-7b-instruct-q4`, `qwen3.8-27b-idna`,
`qwen3.6-35b-a3b-idna`, and `gpt-oss-120b`.

`gpt-oss-120b` scales to zero when idle, so the first request after a quiet
period can take about 36–90 seconds. The provider default timeout is 120000 ms,
which can be tight for that cold start. Pass `createIdemcore({ timeout: 180000 })`
(or higher) when you call `gpt-oss-120b`. Package defaults are unchanged; this is
a documentation recommendation only.

## Tests

```bash
npm test
npm run build
```

Unit tests mock the SDK and the API (recorded tool-calling responses). A live smoke test runs only when `IDEMCORE_API_KEY`
is set in the environment.
