# @idemcore/promptfoo

Promptfoo custom \`ApiProvider\` for [Idemcore](https://idemcore.net) hosted models, with signed,
offline-verifiable receipts attached to every eval result.

- Calls \`https://api.idemcore.net/v1/chat/completions\` (OpenAI-compatible).
- Sends \`temperature: 0\` on every request.
- Supports \`qwen3-30b-a3b-fp8\` (default), \`qwen3-coder-30b-a3b-fp8\` and \`qwen3-vl-30b-a3b-fp8\`.
- Attaches the signed receipt and its canonical SHA-256 digest to
  \`metadata.idemcore_receipt\` of the Promptfoo provider response.
- Records receipts in a \`ReceiptLedger\`, optionally appends them to a JSONL log, and ships a
  Promptfoo JavaScript assertion (\`assertValidReceipt\`) that verifies receipts per test case.
- ESM + CJS + TypeScript declarations, no runtime dependencies.

## Install

\`\`\`bash
npm install @idemcore/promptfoo
\`\`\`

Set \`IDEMCORE_API_KEY\` in the environment (or pass \`config.apiKey\`).

## promptfooconfig.yaml

\`\`\`yaml
description: Deterministic evals against Idemcore with signed receipts

prompts:

- "{{question}}"
- |
  [{"role": "system", "content": "Answer briefly."}, {"role": "user", "content": "{{question}}"}]

providers:

- id: '@idemcore/promptfoo'
  config:
  model: qwen3-30b-a3b-fp8
  maxTokens: 512
  receiptLogPath: ./receipts/receipts.jsonl

defaultTest:
assert: # Fails the test case when the response has no valid signed Idemcore receipt. - type: javascript
value: file://node_modules/@idemcore/promptfoo/dist/index.js:assertValidReceipt

tests:

- vars:
  question: What is a signed inference receipt?
- vars:
  question: Summarise the Apache-2.0 license in one sentence.
  \`\`\`

To load the provider from a local build instead of the installed package, use a \`file://\` id:

\`\`\`yaml
providers:

- id: file://./dist/index.js
  config:
  model: qwen3-vl-30b-a3b-fp8
  \`\`\`

Run with \`npx promptfoo eval\`.

## Provider configuration

| Option             | Description                                                                              |
| ------------------ | ---------------------------------------------------------------------------------------- |
| \`model\`          | Model identifier. Defaults to \`qwen3-30b-a3b-fp8\`. An \`idemcore/\` prefix is accepted. |
| \`apiKey\`         | API key. Defaults to \`IDEMCORE_API_KEY\`.                                               |
| \`baseUrl\`        | API base URL. Defaults to \`IDEMCORE_BASE_URL\` or \`https://api.idemcore.net/v1\`.      |
| \`systemPrompt\`   | System message prepended to every prompt.                                                |
| \`maxTokens\`      | Mapped to \`max_tokens\`.                                                                |
| \`stop\`           | Stop sequence or sequences, mapped to \`stop\`.                                          |
| \`receiptLogPath\` | JSONL file that receives one line per call that returned a receipt.                      |
| \`timeoutMs\`      | Request timeout in milliseconds.                                                         |
| \`extraBody\`      | Extra fields merged into the request body. \`temperature\` stays \`0\`.                  |
| \`headers\`        | Extra headers sent with every request.                                                   |

The provider \`id()\` returns the configured \`id\`, or \`idemcore:<model>\`.

### Prompts

A plain string prompt is sent as a single user message. Promptfoo passes chat prompts as a
JSON-encoded array of \`{ role, content }\` messages; the provider detects that form and sends the
messages as they are.

### Response

\`callApi\` returns a Promptfoo \`ProviderResponse\`:

\`\`\`ts
{
output: "…",
tokenUsage: { total, prompt, completion, numRequests: 1 },
metadata: {
model,
responseId,
idemcore_receipt: { receipt, receiptSha256 },
},
}
\`\`\`

On HTTP, network or configuration errors, \`callApi\` returns \`{ error }\` so the Promptfoo eval
continues with the remaining test cases.

## Receipts

\`metadata.idemcore_receipt\` is present when the API returns a signed receipt (in the body or in
response headers). Every receipt is also recorded in the provider's \`ReceiptLedger\`:

\`\`\`ts
import { IdemcoreProvider } from "@idemcore/promptfoo";

const provider = new IdemcoreProvider({ config: { model: "qwen3-30b-a3b-fp8" } });
await provider.callApi("Hello");
provider.lastReceipt;
provider.lastReceiptEntry;
provider.receipts;
provider.receiptEntries;
provider.clearReceipts();
\`\`\`

When \`receiptLogPath\` is set, each call that returned a receipt appends one JSON line with
\`recordedAt\`, \`providerId\`, \`model\`, \`responseId\`, \`receipt\`, \`receiptSha256\`, \`prompt\` and the
test context (\`evaluationId\`, \`testIdx\`, \`promptIdx\`, \`vars\`, …) supplied by Promptfoo.

### Assertion helper

\`assertValidReceipt(output, context)\` reads \`context.providerResponse.metadata.idemcore_receipt\`,
verifies the receipt offline and returns a Promptfoo \`GradingResult\` (\`{ pass, score, reason }\`).
\`createReceiptAssertion({ publicKey, requireReceipt })\` builds the same assertion with a pinned
public key or with \`requireReceipt: false\` so responses without a receipt pass.

### Offline verification

\`\`\`ts
import { verifyReceipt } from "@idemcore/promptfoo";

const check = verifyReceipt(provider.lastReceiptEntry);
console.log(check.valid, check.reason);
\`\`\`

\`verifyReceipt\` checks the Ed25519 signature over the canonical JSON payload and, when an expected
digest is available, the canonical SHA-256 digest. It uses Node's built-in \`node:crypto\` with no
native dependencies. It accepts a raw receipt, an \`idemcore_receipt\` metadata object, a Promptfoo
provider response or a ledger entry. Pass \`{ publicKey, expectedSha256 }\` to supply a public key or
an expected digest explicitly.

## Development

\`\`\`bash
npm install
npm run typecheck
npm test
npm run build
npm pack --dry-run
\`\`\`

## Receipt verification keys

Receipt verification follows the Idemcore SDK. It accepts the `r1`, `r2` and `r6-draft` receipt formats and checks the Ed25519 signature over the `idemcore-receipt/r1` domain and the canonical receipt body. By default it trusts the bundled Idemcore production public keys. Pass `publicKey` to trust your own key instead.

## License

Apache-2.0
