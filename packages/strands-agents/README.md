# idemcore-strands

AWS Strands Agents SDK (`strands-agents`) `Model` provider for [Idemcore](https://idemcore.net) deterministic inference with signed verifiable receipts.

## Features

- Implements the Strands `Model` interface: async `stream()` (server-sent events by default, or a single non-streaming response with `stream=False`), `structured_output()`, `update_config()` and `get_config()`.
- Calls the Idemcore OpenAI-compatible `/v1/chat/completions` endpoint with `temperature=0.0` enforced (greedy decoding).
- Supports Idemcore hosted models:
  - `qwen3-30b-a3b-fp8` (default)
  - `qwen3-coder-30b-a3b-fp8`
  - `qwen3-vl-30b-a3b-fp8`
- Works with `strands.Agent`, including `@tool` functions and structured output. Tool calls and tool results are passed through as OpenAI `tool_calls` and `role="tool"` messages.
- Streaming yields Strands `StreamEvent` dictionaries: `messageStart`, text and `toolUse` content blocks, `messageStop` with the mapped stop reason, and `metadata` with token usage.
- `structured_output()` asks the model to call a tool whose parameters are the JSON schema of the Pydantic output model, and also accepts a JSON text answer.
- Captures signed Idemcore receipts in a thread-safe `ReceiptLedger` (`model.last_receipt`, `model.last_receipt_entry`, `model.receipts`, `model.receipt_entries`, `model.clear_receipts()`).
- Includes an offline Ed25519 + canonical SHA-256 `verify_receipt()` helper.

## Installation

```bash
pip install idemcore-strands
```

## Quick Start

```python
from strands import Agent, tool

from idemcore_strands import IdemcoreModel, verify_receipt


@tool
def multiply(a: int, b: int) -> int:
    """Multiply two whole numbers."""
    return a * b


model = IdemcoreModel(
    model_id="qwen3-30b-a3b-fp8",
    api_key="ic_live_...",  # or set IDEMCORE_API_KEY
)

agent = Agent(model=model, tools=[multiply])
print(agent("What is 19 times 23?"))

receipt = model.last_receipt
if receipt is not None:
    check = verify_receipt(receipt)
    print("Receipt valid:", check.valid, check.receipt_sha256)
```

## Direct model calls

```python
import asyncio

messages = [{"role": "user", "content": [{"text": "Say hello."}]}]


async def main() -> None:
    async for event in model.stream(messages):
        delta = event.get("contentBlockDelta", {}).get("delta", {})
        if "text" in delta:
            print(delta["text"], end="", flush=True)
    await model.aclose()


asyncio.run(main())
```

## Structured output

```python
from pydantic import BaseModel


class City(BaseModel):
    name: str
    country: str


async def structured() -> City:
    events = [event async for event in model.structured_output(City, messages)]
    return events[-1]["output"]
```

`Agent(model=model, structured_output_model=City)("Which city?")` also works through the Strands agent loop.

## Receipts

Each successful response that carries a signed Idemcore receipt is appended to the model's ledger:

```python
print(len(model.receipts))
entry = model.last_receipt_entry
if entry is not None:
    result = verify_receipt(
        entry.receipt,
        expected_sha256=entry.receipt_sha256,
    )
    print(result.valid, result.reason)
model.clear_receipts()
```

Verification runs offline. It recomputes the canonical SHA-256 digest of the receipt payload (signature fields excluded) and checks the Ed25519 signature against the supplied public key.

## Development

```bash
pip install -e ".[dev]"
pytest -v
ruff check .
ruff format --check .
python -m build
```

## Receipt verification keys

Receipt verification follows the Idemcore SDK. It accepts the `r1`, `r2` and `r6-draft` receipt formats and checks the Ed25519 signature over the `idemcore-receipt/r1` domain and the canonical receipt body. By default it trusts the bundled Idemcore production public keys. Pass `public_key` to trust your own key instead.

## License

Apache-2.0
