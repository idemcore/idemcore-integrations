# idemcore-pydantic-ai

PydanticAI `Model` provider for [Idemcore](https://idemcore.net) deterministic inference with signed verifiable receipts.

## Features

- Implements PydanticAI's `Model` interface (`request()` and `request_stream()`).
- Calls Idemcore's OpenAI-compatible `/v1/chat/completions` endpoint with `temperature=0.0` enforced.
- Supports Idemcore hosted models:
  - `qwen3-30b-a3b-fp8` (default)
  - `qwen3-coder-30b-a3b-fp8`
  - `qwen3-vl-30b-a3b-fp8`
- Supports PydanticAI `Agent` workflows: text generation, SSE streaming, `@agent.tool` function calling, and Pydantic `BaseModel` structured outputs.
- Captures signed Idemcore receipts automatically in a thread-safe `ReceiptLedger` (`model.last_receipt`, `model.receipts`) and attaches them to `ModelResponse.provider_details`.
- Includes an offline Ed25519 + canonical SHA-256 `verify_receipt()` helper.

## Installation

```bash
pip install idemcore-pydantic-ai
```

## Quick Start

```python
import asyncio
from pydantic import BaseModel
from pydantic_ai import Agent
from idemcore_pydantic_ai import IdemcoreModel, verify_receipt


class Summary(BaseModel):
    topic: str
    bullet_points: list[str]


async def main() -> None:
    model = IdemcoreModel(
        model_name="qwen3-30b-a3b-fp8",
        api_key="ic_live_...",  # or set IDEMCORE_API_KEY
    )

    agent = Agent(model, output_type=Summary)
    result = await agent.run("Summarize deterministic inference in 2 bullets.")
    print(result.output)

    receipt = model.last_receipt
    if receipt is not None:
        check = verify_receipt(receipt)
        print("Receipt valid:", check.valid, check.receipt_sha256)

    await model.aclose()


asyncio.run(main())
```

## Streaming

```python
async with agent.run_stream("Write a short haiku about reproducibility.") as stream:
    async for text in stream.stream_text(delta=True):
        print(text, end="", flush=True)
```

## Tools

```python
agent = Agent(model)


@agent.tool_plain
def add(a: int, b: int) -> int:
    return a + b


result = await agent.run("What is 19 + 23?")
print(result.output)
```

## Receipt Ledger & Offline Verification

Every completed `request()` or `request_stream()` turn that returns an Idemcore receipt (in the JSON response body or `X-Idemcore-Receipt` header) is recorded in `model.ledger`:

- `model.last_receipt` - copy of the latest receipt dictionary
- `model.last_receipt_entry` - `ReceiptEntry` with `receipt`, `receipt_sha256`, `response_id`, `model`, `recorded_at`
- `model.receipts` - chronological list of all captured receipts
- `model.clear_receipts()` - reset the ledger

Use `verify_receipt(receipt, public_key=..., expected_sha256=...)` to verify the canonical SHA-256 digest and Ed25519 signature completely offline.

## Receipt verification keys

Receipt verification follows the Idemcore SDK. It accepts the `r1`, `r2` and `r6-draft` receipt formats and checks the Ed25519 signature over the `idemcore-receipt/r1` domain and the canonical receipt body. By default it trusts the bundled Idemcore production public keys. Pass `public_key` to trust your own key instead.

## License

Apache-2.0. See [LICENSE](LICENSE).
