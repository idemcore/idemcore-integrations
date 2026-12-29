# idemcore-adk

Google Agent Development Kit (`google-adk`) `BaseLlm` provider for [Idemcore](https://idemcore.net) deterministic inference with signed verifiable receipts.

## Features

- Implements the ADK `BaseLlm` interface: async `generate_content_async(llm_request, stream=False)` for non-streaming calls and server-sent event (SSE) streaming.
- Calls the Idemcore OpenAI-compatible `/v1/chat/completions` endpoint with `temperature=0.0` enforced (greedy decoding).
- Supports Idemcore hosted models:
  - `qwen3-30b-a3b-fp8` (default)
  - `qwen3-coder-30b-a3b-fp8`
  - `qwen3-vl-30b-a3b-fp8`
- Works with ADK `LlmAgent` and `InMemoryRunner`, including ADK tool and function calling (function declarations, `FunctionCall` and `FunctionResponse` parts), system instructions, stop sequences and output token limits.
- In streaming mode, yields partial `LlmResponse(partial=True)` text chunks followed by the aggregated final `LlmResponse(partial=False)`.
- Captures signed Idemcore receipts in a thread-safe `ReceiptLedger` (`llm.last_receipt`, `llm.last_receipt_entry`, `llm.receipts`, `llm.receipt_entries`, `llm.clear_receipts()`) and attaches them to the final `LlmResponse.custom_metadata["idemcore"]`.
- Includes an offline Ed25519 + canonical SHA-256 `verify_receipt()` helper.

## Installation

```bash
pip install idemcore-adk
```

## Quick Start

```python
import asyncio

from google.adk.agents import LlmAgent
from google.adk.runners import InMemoryRunner
from google.genai import types

from idemcore_adk import IdemcoreLlm, verify_receipt


def multiply(a: int, b: int) -> int:
    """Multiply two whole numbers."""
    return a * b


llm = IdemcoreLlm(
    model="qwen3-30b-a3b-fp8",
    api_key="ic_live_...",  # or set IDEMCORE_API_KEY
)

agent = LlmAgent(name="calc_agent", model=llm, tools=[multiply])


async def main() -> None:
    runner = InMemoryRunner(agent=agent, app_name="idemcore_adk_demo")
    session = await runner.session_service.create_session(
        app_name="idemcore_adk_demo", user_id="user"
    )
    async for event in runner.run_async(
        user_id="user",
        session_id=session.id,
        new_message=types.Content(role="user", parts=[types.Part(text="What is 19 times 23?")]),
    ):
        if event.is_final_response() and event.content and event.content.parts:
            print("".join(part.text or "" for part in event.content.parts))
    await runner.close()

    receipt = llm.last_receipt
    if receipt is not None:
        check = verify_receipt(receipt)
        print("Receipt valid:", check.valid, check.receipt_sha256)


asyncio.run(main())
```

## Direct model calls

```python
from google.adk.models import LlmRequest
from google.genai import types

request = LlmRequest(contents=[types.Content(role="user", parts=[types.Part(text="Say hello.")])])

# Non-streaming: yields one final LlmResponse.
async for response in llm.generate_content_async(request):
    print(response.content.parts[0].text)

# Streaming: yields partial chunks, then the aggregated final response.
async for response in llm.generate_content_async(request, stream=True):
    if response.partial:
        print(response.content.parts[0].text, end="", flush=True)
```

## Receipts

Each successful response that carries a signed Idemcore receipt is appended to the model's ledger:

```python
print(len(llm.receipts))
entry = llm.last_receipt_entry
if entry is not None:
    result = verify_receipt(
        entry.receipt,
        expected_sha256=entry.receipt_sha256,
    )
    print(result.valid, result.reason)
llm.clear_receipts()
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
