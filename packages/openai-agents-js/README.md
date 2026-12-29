# @idemcore/openai-agents

OpenAI Agents SDK (`@openai/agents`) `Model` and `ModelProvider` for [Idemcore](https://idemcore.net) hosted models, with signed receipts that can be verified offline.

## Install

```bash
npm install @idemcore/openai-agents @openai/agents
```

## Quick start

```ts
import { Agent, run } from "@openai/agents";
import { IdemcoreModel } from "@idemcore/openai-agents";

const model = new IdemcoreModel({
  apiKey: process.env.IDEMCORE_API_KEY,
  model: "qwen3-30b-a3b-fp8", // default
});

const agent = new Agent({ name: "assistant", instructions: "Be concise.", model });
const result = await run(agent, "Summarise the benefits of signed inference receipts.");
console.log(result.finalOutput);
```

The API key can also come from the `IDEMCORE_API_KEY` environment variable. The base URL defaults to
`https://api.idemcore.net/v1` and can be changed with the `baseUrl` option or `IDEMCORE_BASE_URL`.
A custom `fetch` implementation can be injected, which is convenient for tests.

### Models

- `qwen3-30b-a3b-fp8` (default)
- `qwen3-coder-30b-a3b-fp8`
- `qwen3-vl-30b-a3b-fp8`

Every request is sent with `temperature: 0`. A `temperature` value passed to the constructor or through
`modelSettings` is ignored, and `model.temperature` returns `0`.

## Model provider

`IdemcoreModelProvider` resolves model names, including the `idemcore/` prefix, and shares one
`ReceiptLedger` across the models it creates:

```ts
import { Agent, Runner } from "@openai/agents";
import { IdemcoreModelProvider } from "@idemcore/openai-agents";

const provider = new IdemcoreModelProvider({ apiKey: process.env.IDEMCORE_API_KEY });
const runner = new Runner({ modelProvider: provider });

const agent = new Agent({ name: "assistant", model: "idemcore/qwen3-vl-30b-a3b-fp8" });
const result = await runner.run(agent, "Hello");
console.log(result.finalOutput);
console.log(provider.receipts.length);
```

## Streaming

```ts
const stream = await run(agent, "Write a haiku about receipts.", { stream: true });
for await (const event of stream) {
  if (event.type === "raw_model_stream_event" && event.data.type === "output_text_delta") {
    process.stdout.write(event.data.delta);
  }
}
await stream.completed;
```

`getStreamedResponse` emits `response_started`, `output_text_delta` events and a final `response_done`
event whose response carries the assembled output and token usage.

## Tool calling

```ts
import { Agent, run, tool } from "@openai/agents";
import { z } from "zod";
import { IdemcoreModel } from "@idemcore/openai-agents";

const weather = tool({
  name: "get_weather",
  description: "Get the weather for a city",
  parameters: z.object({ city: z.string() }),
  execute: async ({ city }) => "sunny in " + city,
});

const agent = new Agent({ name: "weather", model: new IdemcoreModel(), tools: [weather] });
console.log((await run(agent, "What is the weather in Hanoi?")).finalOutput);
```

Function tools and handoffs are sent as OpenAI-style function tools. `modelSettings.toolChoice` and
`modelSettings.parallelToolCalls` are forwarded when tools are present. Streamed tool-call deltas are
reassembled into `function_call` output items.

## Structured output

When an agent declares a JSON schema `outputType`, it is sent as `response_format` with type
`json_schema`, and the Agents SDK parses the final output.

## Model settings

`maxTokens`, `topP`, `frequencyPenalty`, `presencePenalty`, `toolChoice` and `parallelToolCalls` are
mapped to the chat completions request. `modelSettings.providerData` may carry `seed`, `stop` and an
`extraBody` object merged into the request body; `temperature` stays `0` regardless.

## Receipts

When the API returns a signed Idemcore receipt, it is attached as `{ receipt, receiptSha256 }` to
`providerData.idemcore_receipt` on the `ModelResponse` and on each output item. For streaming, it is
attached to the `response_done` event and its response. Each receipt is also recorded in the model's
`ReceiptLedger`, and in the provider's shared ledger when the model was created by an
`IdemcoreModelProvider`:

```ts
model.lastReceipt;
model.lastReceiptEntry;
model.receipts;
model.receiptEntries;
model.clearReceipts();
```

The same properties are available on `IdemcoreModelProvider`.

Verify a receipt offline with Node's built-in `node:crypto` (no native dependencies). Verification
checks the Ed25519 signature over the canonical JSON payload and, when an expected digest is
available, the canonical SHA-256 digest:

```ts
import { verifyReceipt } from "@idemcore/openai-agents";

const last = result.rawResponses[result.rawResponses.length - 1];
const check = verifyReceipt(last);
console.log(check.valid, check.reason);
```

`verifyReceipt` accepts a raw receipt, the `idemcore_receipt` metadata object, a `ModelResponse`, a
`response_done` stream event or a ledger entry. Pass `{ publicKey, expectedSha256 }` to supply a public
key or an expected digest explicitly.

## Token usage

Token counts are mapped to the Agents SDK `Usage` object (`requests`, `inputTokens`, `outputTokens`,
`totalTokens`) on `ModelResponse.usage` and on the `response_done` response.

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
