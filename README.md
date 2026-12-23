# Idemcore framework integrations

Local monorepo of thin wrappers around the public Idemcore SDKs.
Every chat answer from [Idemcore](https://idemcore.net) comes with a signed,
independently verifiable, bit-exact receipt. These packages attach that receipt
to the response metadata of LangChain, LlamaIndex, and the Vercel AI SDK.

Licenses: Apache-2.0 for every package except the WordPress plugin (`GPL-2.0-or-later`). Publishing to npm, PyPI, or a store is a separate, approved step and is not done from this tree by default.

## Packages

| Package | Path | Role |
|---|---|---|
| `langchain-idemcore` | `packages/langchain-idemcore` | LangChain chat model, receipt callback, local verify helper |
| `llama-index-llms-idemcore` | `packages/llama-index-llms-idemcore` | LlamaIndex LLM with receipts in response metadata |
| `@idemcore/ai-sdk-provider` | `packages/ai-sdk-provider` | Vercel AI SDK provider (`LanguageModelV4` / `ProviderV4`) |
| `@idemcore/verify-lib` | `packages/verify-lib` | Shared offline checks for receipts, token logs, and audit exports |
| `@idemcore/verify-action` | `packages/verify-action` | GitHub Action (composite) that runs those checks in CI |
| `@idemcore/chrome-extension` | `packages/chrome-extension` | Manifest V3 popup to check a pasted receipt offline |
| `@idemcore/n8n-nodes-idemcore` | `packages/n8n-nodes-idemcore` | n8n community node: chat with receipt, offline verify |
| `zapier-idemcore` | `packages/zapier-idemcore` | Zapier Platform CLI app (chat + verify; publish is a separate step) |
| `make-idemcore` | `packages/make-idemcore` | Make custom app definition (JSON; install is a separate step) |
| `gdocs-addon` | `packages/gdocs-addon` | Google Docs clasp add-on that stamps a receipt badge (deploy is a separate step) |
| `notion-integration` | `packages/notion-integration` | Notion API script that stamps a page (no real token) |
| `wordpress-plugin` | `packages/wordpress-plugin` | WordPress shortcode + block for a receipt badge |

The MCP server is **already published** as [`@idemcore/mcp` 0.1.0](https://www.npmjs.com/package/@idemcore/mcp).
This monorepo does not rebuild it. Tools it exposes (from the 0.1.0 README):

- `idemcore_chat` — chat through the Idemcore API and return the answer plus a signed receipt
- `idemcore_verify_receipt` — check a receipt locally (signature, public token log, and optional prompt/answer disclosure)
- `idemcore_get_receipt` — fetch a stored receipt (optionally with its token log) and check it
- `idemcore_export_audit` — export receipts and audit events for a time range
- `idemcore_verify_audit` — check a saved audit bundle offline
- `idemcore_trusted_keys` — list the public keys used for signature checks

## Upstream integration kit

Guides for connecting evaluation harnesses and applications to the
OpenAI-compatible Idemcore API, checking signed receipts offline, running
integration tests without secrets, and preparing upstream pull requests:
[`docs/upstream-integration-kit/`](docs/upstream-integration-kit/README.md).

## Public SDKs this repo builds on

Inspected from the published packages (not from any private engine source):

- PyPI [`idemcore` 0.3.0](https://pypi.org/project/idemcore/) and npm [`@idemcore/sdk` 0.3.0](https://www.npmjs.com/package/@idemcore/sdk)
- PyPI [`idemcore-verify` 0.3.6](https://pypi.org/project/idemcore-verify/) (open verifier for public token logs)
- Auth: `IDEMCORE_API_KEY` (optional `IDEMCORE_BASE_URL`, default `https://api.idemcore.net`)
- SDK `>= 0.3` returns **r2** receipts. These integrations target r2.

### SDK methods used

Python `idemcore.Idemcore` / `AsyncIdemcore`:

- `chat(messages, *, model, max_tokens, privacy, temperature)`
- `chat_stream(...)` (receipt arrives with the last chunk; `stream.result` / `until_done()`)
- `models()`, `verify_local(result)` (optional, for live checks)

Offline receipt checks: `idemcore.verify_receipt(...)`.
Public token-log checks: `idemcore_verify.parse_log` + `idemcore_verify.check_log`.

JavaScript `@idemcore/sdk`:

- `new Idemcore({ apiKey, baseURL, timeout, headers, fetch })`
- `chat(messages, { model, maxTokens, privacy, temperature, signal })`
- `chatStream(...)` then `stream.finalResult()`
- `verifyReceipt(receipt, opts)` (re-exported by the AI SDK provider)

### Decoding and request limits (from the public SDK)

Idemcore decoding is greedy: **temperature is fixed at 0**. Any other value raises
`InvalidRequestError` before a request is made. These wrappers do the same and
reject or warn on other sampling settings (`top_p`, `top_k`, penalties, seed,
stop sequences) because the SDK does not accept them.

Other SDK limits this repo follows:

- `messages` must be 1–64 items, each `{ role: "system" | "user" | "assistant", content: string }`
- `max_tokens` must be a whole number from 1 to 2048
- `privacy` is `"hash_only"` (default) or `"full"`
- Billing is measured server-side in tokens (not per request in this wrapper)

## Tool calling and what is not supported

Since package versions 0.1.3, the public chat API accepts OpenAI-format
function tools. The LangChain, LlamaIndex, and AI SDK wrappers send `tools` /
`tool_choice` and attach a signed receipt on every step, including a tool call.
See each package README for the exact API.

The API still has no multimodal inputs and no embeddings, image, or speech
models. The wrappers surface those as errors or `unsupported` warnings rather
than pretending the API accepted them.

Streaming **is** supported: the SDK streams text and attaches the signed receipt
once the answer is complete.

Hosted model ids include `qwen2.5-7b-instruct-q4`, `qwen3.8-27b-idna`,
`qwen3.6-35b-a3b-idna`, and `gpt-oss-120b`. If you omit `model`, the API default
is used. `gpt-oss-120b` scales to zero when idle, so the first request after a
quiet period can take about 36–90 seconds. The wrappers default to a 120s
timeout, which can be tight for that cold start; use a timeout of at least 180
seconds when calling `gpt-oss-120b` (for example `ChatIdemcore(..., timeout=180)`
or `createIdemcore({ timeout: 180_000 })`). This is a documentation
recommendation only; package defaults are unchanged and there is no new release
for this note.

Billing is measured server-side in tokens. `gpt-oss-120b` is billed at $0.75 /
$3.00 per 1M input / output tokens; the other hosted models are $0.40 / $0.80.

## Setup (local, no publish)

Python (3.9+):

```bash
# from the repository root
python3 -m venv .venv
source .venv/bin/activate
pip install -e "./packages/langchain-idemcore[dev]" -e "./packages/llama-index-llms-idemcore[dev]"
pytest packages/langchain-idemcore packages/llama-index-llms-idemcore
```

TypeScript (Node 18+):

```bash
cd packages/ai-sdk-provider
npm install
npm test
npm run build
```

Live smoke tests run only when `IDEMCORE_API_KEY` is set in the environment.
They are skipped otherwise. Do not put a real key in the repo.

Banned-term check (docs and source must describe outcomes only):

```bash
./scripts/check-banned-words.sh
```

## Wave 2: Action and extension

Both tools check receipts **offline**. They never call the closed engine and
never need an API key.

- The Action scans a path glob for receipt JSON, JSONL/NDJSON, public token
  logs, and audit exports. It prints a job-summary table and exits non-zero
  on failure. Example workflow: `packages/verify-action/examples/verify-receipts.yml`.
- The Chrome extension (Manifest V3) bundles `verifyReceipt`. You can paste
  receipt JSON, or a link such as `https://api.idemcore.net/v1/receipts/{id}`
  (documented by the public SDK). Fetching that API URL requires a key the
  extension will not send; if the fetch is rejected, paste the JSON instead.

Official public SDK test vectors used by the tests live in
`fixtures/public-idemcore-python/` (copied from the public `idemcore-python`
repository; ephemeral signing key).

```bash
# Action / shared library
cd packages/verify-lib && npm install && npm test
cd ../verify-action && npm install && npm test

# Extension (local zip via `npm run zip`; store submit is a separate, approved step)
cd ../chrome-extension && npm install && npm test && npm run zip
```

## Layout

```
./
  README.md
  LICENSE
  scripts/check-banned-words.sh
  fixtures/public-idemcore-python/   # official public SDK test vectors
  packages/
    langchain-idemcore/
    llama-index-llms-idemcore/
    ai-sdk-provider/          # npm name: @idemcore/ai-sdk-provider
    verify-lib/
    verify-action/
    chrome-extension/
    n8n-nodes-idemcore/
    zapier-idemcore/
    make-idemcore/
    gdocs-addon/
    notion-integration/
    wordpress-plugin/
```

## Wave 3: automation and document stamps

Wave 3 packages are prepared for a later, approved publish/submit step. Nothing in this tree publishes, pushes, or submits to n8n,
Zapier, Make, Google Workspace, Notion, or WordPress.org.

- n8n, Zapier: Chat (API key) returns the signed receipt; Verify Receipt is
  offline via the public SDK and needs no key.
- Make: a custom-app JSON definition (chat, server-side verify, public share
  lookup). Make cannot run the SDK offline.
- Docs / Notion / WordPress: stamp 'AI content with verifiable receipt' with
  the receipt id and a verify link (public share URL when provided).

```
cd packages/n8n-nodes-idemcore && npm test
cd ../zapier-idemcore && npm test
cd ../make-idemcore && npm test
cd ../gdocs-addon && npm test
cd ../notion-integration && npm test
cd ../wordpress-plugin && npm test
```
