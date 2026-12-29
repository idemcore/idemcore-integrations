# @idemcore/instructor

TypeScript structured-output client for [Idemcore](https://idemcore.net) hosted models. It asks the
model for JSON, validates the answer against a Zod-compatible schema or a JSON Schema, retries with
validation error feedback when needed, and returns the signed receipt of the response.

- Calls `https://api.idemcore.net/v1/chat/completions` (OpenAI-compatible).
- Sends `temperature: 0` on every request; a non-zero `temperature` passed in options or `extraBody` is overridden.
- Supports `qwen3-30b-a3b-fp8` (default), `qwen3-coder-30b-a3b-fp8` and `qwen3-vl-30b-a3b-fp8`.
- Accepts Zod-compatible schemas through `safeParse` / `parse` duck typing, or plain JSON Schema objects
  validated by a small built-in validator (types, `required`, `properties`, nested objects, arrays,
  `enum`, `const`, string lengths and patterns, numeric bounds, `anyOf` / `oneOf` / `allOf`, local `$ref`).
- Reads JSON from plain responses, markdown code fences and surrounding prose.
- Returns `{ data, receipt, receiptSha256, attempts, raw }`.
- Records receipts in a `ReceiptLedger`, optionally appends them to a JSONL log, and exports an
  offline Ed25519 + canonical SHA-256 `verifyReceipt()` built on `node:crypto`.
- ESM + CJS + TypeScript declarations, no runtime dependencies, Node.js 18 or newer.

## Install

```bash
npm install @idemcore/instructor
```

For Zod schemas, install `zod` as well. Zod is optional; any object with a `safeParse` or `parse` method works.

Set `IDEMCORE_API_KEY` in the environment, or pass `apiKey` in the options.

## Quickstart with Zod

```ts
import { z } from "zod";
import { createIdemcoreInstructor, verifyReceipt } from "@idemcore/instructor";

const Person = z.object({
  name: z.string(),
  age: z.number(),
});

const client = createIdemcoreInstructor({
  // apiKey: process.env.IDEMCORE_API_KEY (default)
  receiptLogPath: "./receipts.jsonl",
});

const result = await client.create({
  schema: Person,
  prompt: "Extract the person: An Nguyen is 30 years old.",
  maxRetries: 2,
});

console.log(result.data); // { name: "An Nguyen", age: 30 }
console.log(result.attempts);
console.log(verifyReceipt(result.receipt));
```

When the schema exposes `toJSONSchema()`, the generated JSON Schema is added to the prompt. You can also
pass `jsonSchema` explicitly next to a Zod schema.

## Quickstart with JSON Schema

```ts
import { createIdemcoreInstructor } from "@idemcore/instructor";

const client = createIdemcoreInstructor({ model: "qwen3-vl-30b-a3b-fp8" });

const result = await client.create({
  schema: {
    type: "object",
    properties: {
      title: { type: "string" },
      tags: { type: "array", items: { type: "string" }, maxItems: 5 },
      status: { type: "string", enum: ["draft", "published"] },
    },
    required: ["title", "status"],
    additionalProperties: false,
  },
  prompt: "Summarize: Idemcore returns signed receipts for hosted model responses.",
});

console.log(result.data);
```

## Retries and error feedback

`maxRetries` (default `2`) is the number of extra requests after the initial one. When the response is not
valid JSON or fails schema validation, the invalid answer and the list of problems (JSON paths and
messages) are sent back to the model so it can correct the output. If validation still fails after
the last retry, `create` throws `IdemcoreValidationError` with the details of every attempt.
HTTP errors throw `IdemcoreAPIError` and are not retried.

## Receipts

Every response that carries a signed receipt is recorded in `client.ledger`. With `receiptLogPath`, each
receipt is also appended as one JSON line that can be read back with `readReceiptLog(path)`.

```ts
import { readReceiptLog, verifyReceipt } from "@idemcore/instructor";

for (const entry of readReceiptLog("./receipts.jsonl")) {
  const check = verifyReceipt(entry);
  if (!check.valid) {
    console.error("receipt rejected:", check.reason);
  }
}
```

`verifyReceipt` works offline. It recomputes the canonical SHA-256 digest of the receipt payload and checks
the Ed25519 signature. Pass `{ publicKey }` to use your own key instead of the bundled Idemcore production
keys. Missing, malformed or tampered receipts return `{ valid: false, reason }`.

## Options

| Option | Default | Description |
| --- | --- | --- |
| `apiKey` | `IDEMCORE_API_KEY` | API key sent as a bearer token. |
| `baseUrl` | `https://api.idemcore.net/v1` | API base URL; `/chat/completions` is appended. |
| `model` | `qwen3-30b-a3b-fp8` | Default model; can be overridden per call. |
| `maxRetries` | `2` | Validation retries after the initial request. |
| `fetch` | `globalThis.fetch` | Custom fetch implementation, for example in tests. |
| `receiptLogPath` | unset | JSONL file that receives one line per receipt. |
| `receiptLedger` | new ledger | Shared `ReceiptLedger` instance. |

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
