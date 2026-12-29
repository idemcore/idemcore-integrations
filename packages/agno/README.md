# idemcore-agno

Agno (\`agno\`) \`Model\` provider for [Idemcore](https://idemcore.net) deterministic inference with signed verifiable receipts.

## Features

- Implements the Agno \`Model\` interface as \`IdemcoreModel(agno.models.base.Model)\`, usable as \`Agent(model=IdemcoreModel(...))\`.
- Provides synchronous and asynchronous calls: \`invoke()\`, \`ainvoke()\`, \`invoke_stream()\`, \`ainvoke_stream()\`, plus \`_parse_provider_response()\` and \`_parse_provider_response_delta()\`.
- Calls the Idemcore OpenAI-compatible \`/v1/chat/completions\` endpoint with \`temperature=0.0\` enforced (greedy decoding), whatever temperature is configured on the model or passed in \`request_params\` / \`extra_body\`.
- Supports Idemcore hosted models:
  - \`qwen3-30b-a3b-fp8\` (default)
  - \`qwen3-coder-30b-a3b-fp8\`
  - \`qwen3-vl-30b-a3b-fp8\`
- Maps Agno system, user, assistant and tool messages, assistant tool calls, tool result messages, tool definitions, \`tool_choice\` and token usage (\`MessageMetrics\`). Streamed tool-call deltas are merged by index.
- Supports streaming responses (\`Agent.run(..., stream=True)\` and \`Agent.arun(..., stream=True)\`) over Server-Sent Events.
- Records signed receipts in a thread-safe \`ReceiptLedger\` (\`model.last_receipt\`, \`model.last_receipt_entry\`, \`model.receipts\`, \`model.receipt_entries\`, \`model.clear_receipts()\`) and attaches each receipt to \`ModelResponse.provider_data["idemcore_receipt"]\`.
- Includes an offline Ed25519 + canonical SHA-256 \`verify_receipt()\` helper.

## Installation

\`\`\`bash
pip install idemcore-agno
\`\`\`

## Quick start

Set your Idemcore API key:

\`\`\`bash
export IDEMCORE_API_KEY=...
\`\`\`

Run an Agno agent:

\`\`\`python
from agno.agent import Agent

from idemcore_agno import IdemcoreModel, verify_receipt


def get_weather(city: str) -> str:
    """Return a short weather summary for a city."""
    return f"{city}: sunny"


model = IdemcoreModel(id="qwen3-30b-a3b-fp8")
agent = Agent(model=model, tools=[get_weather])
result = agent.run("What is the weather in Da Nang?")
print(result.content)

entry = model.last_receipt_entry
if entry is not None:
    check = verify_receipt(entry.receipt, expected_sha256=entry.receipt_sha256)
    print("Receipt valid:", check.valid)
\`\`\`

The base URL defaults to \`https://api.idemcore.net/v1\`. Override it with \`base_url=...\` or with the \`IDEMCORE_BASE_URL\` environment variable.

## Receipts

Each successful response that carries a signed Idemcore receipt is appended to the model ledger:

\`\`\`python
print(len(model.receipts))
entry = model.last_receipt_entry
if entry is not None:
    result = verify_receipt(
        entry.receipt,
        expected_sha256=entry.receipt_sha256,
    )
    print(result.valid, result.reason)
model.clear_receipts()
\`\`\`

Verification runs offline. It recomputes the canonical SHA-256 digest of the receipt payload (signature fields excluded) and checks the Ed25519 signature against the supplied public key.

## Development

\`\`\`bash
pip install -e ".[dev]"
pytest -v
ruff check .
ruff format --check .
python -m build
\`\`\`

## Receipt verification keys

Receipt verification follows the Idemcore SDK. It accepts the `r1`, `r2` and `r6-draft` receipt formats and checks the Ed25519 signature over the `idemcore-receipt/r1` domain and the canonical receipt body. By default it trusts the bundled Idemcore production public keys. Pass `public_key` to trust your own key instead.

## License

Apache-2.0
