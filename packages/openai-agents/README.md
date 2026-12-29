# idemcore-openai-agents

OpenAI Agents SDK (`openai-agents`) `ModelProvider` and `Model` wrapper for the [Idemcore](https://idemcore.net) OpenAI-compatible API (`https://api.idemcore.net/v1`), with per-turn signed receipt capture and offline Ed25519 verification.

## Features

- Implements `agents.models.interface.ModelProvider` (`IdemcoreModelProvider`) and `Model` (`IdemcoreModel`) calling `/v1/chat/completions`.
- Works with `Runner.run`, `Runner.run_streamed`, `RunConfig(model_provider=...)`, function tools, and agent handoffs.
- Captures signed Idemcore receipts on every turn (non-streaming and SSE streaming) into a thread-safe `ReceiptLedger` (`last_receipt`, `receipts`, `receipt_entries`, `clear_receipts()`).
- Includes an offline Ed25519 `verify_receipt()` helper with SHA-256 integrity checking.
- Supports Idemcore's live models: `qwen3-30b-a3b-fp8`, `qwen3-coder-30b-a3b-fp8`, and `qwen3-vl-30b-a3b-fp8`.

## Installation

```bash
pip install idemcore-openai-agents
```

Set your API key in the environment (or pass `api_key=` directly):

```bash
export IDEMCORE_API_KEY="ic_live_..."
```

## Quickstart

```python
import asyncio
from agents import Agent, RunConfig, Runner, function_tool
from idemcore_openai_agents import IdemcoreModelProvider, verify_receipt


@function_tool
def add_numbers(a: int, b: int) -> int:
    """Return the sum of two numbers."""
    return a + b


async def main() -> None:
    provider = IdemcoreModelProvider(default_model="qwen3-30b-a3b-fp8")
    agent = Agent(
        name="assistant",
        instructions="Use tools when helpful and answer concisely.",
        tools=[add_numbers],
    )

    result = await Runner.run(
        agent,
        "What is 19 + 23?",
        run_config=RunConfig(model_provider=provider, tracing_disabled=True),
    )
    print(result.final_output)

    # Every model turn's receipt is recorded in chronological order
    print("Captured turns:", len(provider.receipts))
    last = provider.last_receipt
    if last is not None:
        check = verify_receipt(last, public_key="<ed25519-public-key-pem-or-hex>")
        print("Verified:", check.ok, check.receipt_sha256)


asyncio.run(main())
```

## Streaming

```python
import asyncio
from agents import Agent, RunConfig, Runner
from idemcore_openai_agents import IdemcoreModelProvider


async def main() -> None:
    provider = IdemcoreModelProvider(default_model="qwen3-coder-30b-a3b-fp8")
    agent = Agent(name="streamer", instructions="Answer concisely.")

    streamed = Runner.run_streamed(
        agent,
        "Summarize deterministic AI receipts in two sentences.",
        run_config=RunConfig(model_provider=provider, tracing_disabled=True),
    )
    async for event in streamed.stream_events():
        if event.type == "raw_response_event" and event.data.type == "response.output_text.delta":
            print(event.data.delta, end="", flush=True)
    print()
    print("Last receipt id:", (provider.last_receipt or {}).get("receipt_id"))


asyncio.run(main())
```

## Models and Decoding

Idemcore serves greedy decoding (`temperature=0`). Non-zero `temperature`, `top_p != 1`, `frequency_penalty != 0`, and `presence_penalty != 0` raise `ValueError`.

Live model IDs:
- `qwen3-30b-a3b-fp8` (default)
- `qwen3-coder-30b-a3b-fp8`
- `qwen3-vl-30b-a3b-fp8`

## Offline Receipt Verification

`verify_receipt(source, public_key=...)` accepts a receipt dict, a `ReceiptEntry`, a `ReceiptLedger`, an `IdemcoreModel`, or an `IdemcoreModelProvider`. Public keys may be provided as PEM, raw bytes, hex, base64/base64url, JWK (`{"x": "..."}`), or an `Ed25519PublicKey` instance.

## Development

```bash
pip install -e ".[dev]"
pytest -v
ruff check .
ruff format --check .
```

## Receipt verification keys

Receipt verification follows the Idemcore SDK. It accepts the `r1`, `r2` and `r6-draft` receipt formats and checks the Ed25519 signature over the `idemcore-receipt/r1` domain and the canonical receipt body. By default it trusts the bundled Idemcore production public keys. Pass `public_key` to trust your own key instead.

## License

Apache-2.0
