# @idemcore/langchain

LangChain.js chat model for [Idemcore](https://idemcore.net) hosted models, with signed receipts that can be verified offline.

## Install

~~~bash
npm install @idemcore/langchain @langchain/core
~~~

`zod` is an optional peer dependency, needed when you pass Zod schemas to `withStructuredOutput` or define tools with Zod.

## Quick start

~~~ts
import { ChatIdemcore } from "@idemcore/langchain";

const llm = new ChatIdemcore({
  apiKey: process.env.IDEMCORE_API_KEY,
  model: "qwen3-30b-a3b-fp8", // default
});

const answer = await llm.invoke("Summarise the benefits of signed inference receipts.");
console.log(answer.content);
~~~

The API key can also come from the `IDEMCORE_API_KEY` environment variable. The base URL defaults to
`https://api.idemcore.net/v1` and can be changed with the `baseUrl` option or `IDEMCORE_BASE_URL`.

### Models

- `qwen3-30b-a3b-fp8` (default)
- `qwen3-coder-30b-a3b-fp8`
- `qwen3-vl-30b-a3b-fp8`

Every request is sent with `temperature: 0`. A `temperature` value passed to the constructor or to a call is ignored.

## Streaming

~~~ts
for await (const chunk of await llm.stream("Write a haiku about receipts.")) {
  process.stdout.write(String(chunk.content));
}
~~~

## Tool calling

~~~ts
import { tool } from "@langchain/core/tools";
import { z } from "zod";

const weather = tool(async ({ city }) => "sunny in " + city, {
  name: "get_weather",
  description: "Get the weather for a city",
  schema: z.object({ city: z.string() }),
});

const withTools = llm.bindTools([weather], { tool_choice: "auto" });
const msg = await withTools.invoke("What is the weather in Hanoi?");
console.log(msg.tool_calls);
~~~

`bindTools` accepts LangChain structured tools, OpenAI-style tool definitions and Zod schemas.
`tool_choice` accepts `auto`, `none`, `any` (sent as `required`) or a tool name.

## Structured output

~~~ts
const Person = z.object({ name: z.string(), age: z.number() });

const structured = llm.withStructuredOutput(Person);
console.log(await structured.invoke("Lan is 30 years old."));

const withRaw = llm.withStructuredOutput(Person, { includeRaw: true });
const { raw, parsed } = await withRaw.invoke("Lan is 30 years old.");
~~~

A plain JSON schema object is accepted as well. The default method is function calling with the
schema bound as a forced tool; `{ method: "jsonMode" }` parses JSON from the message content instead.

## Receipts

When the API returns a signed Idemcore receipt, it is attached to the response message:

~~~ts
const msg = await llm.invoke("Hello");
console.log(msg.response_metadata.idemcore_receipt);
// { receipt: {...}, receiptSha256: "..." }
~~~

Each receipt is also recorded in the model's `ReceiptLedger`:

~~~ts
llm.lastReceipt;
llm.lastReceiptEntry;
llm.receipts;
llm.receiptEntries;
llm.clearReceipts();
~~~

Verify a receipt offline with Node's built-in `node:crypto` (no native dependencies). Verification
checks the Ed25519 signature over the canonical JSON payload and, when an expected digest is
available, the canonical SHA-256 digest:

~~~ts
import { verifyReceipt } from "@idemcore/langchain";

const result = verifyReceipt(msg);
console.log(result.valid, result.reason);
~~~

`verifyReceipt` accepts a raw receipt, the `idemcore_receipt` metadata object, a
`response_metadata` object or an `AIMessage`. Pass `{ publicKey, expectedSha256 }` to supply a
public key or an expected digest explicitly.

## Token usage

Token counts are mapped to `AIMessage.usage_metadata` (`input_tokens`, `output_tokens`,
`total_tokens`).

## Development

~~~bash
npm install
npm run typecheck
npm test
npm run build
npm pack --dry-run
~~~

## Receipt verification keys

Receipt verification follows the Idemcore SDK. It accepts the `r1`, `r2` and `r6-draft` receipt formats and checks the Ed25519 signature over the `idemcore-receipt/r1` domain and the canonical receipt body. By default it trusts the bundled Idemcore production public keys. Pass `publicKey` to trust your own key instead.

## License

Apache-2.0
