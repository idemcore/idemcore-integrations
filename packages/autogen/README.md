# idemcore-autogen

Microsoft AutoGen (`autogen_core.models.ChatCompletionClient`) wrapper for the [Idemcore](https://idemcore.net) OpenAI-compatible API, with a thread-safe receipt ledger and offline Ed25519 receipt verification.

## Features

- Implements `autogen_core.models.ChatCompletionClient` (`create`, `create_stream`, `close`, `actual_usage`, `total_usage`, `count_tokens`, `remaining_tokens`, `model_info`, `capabilities`).
- Calls Idemcore's OpenAI-compatible `POST /v1/chat/completions` endpoint with greedy decoding (`temperature=0.0`).
- Supports Idemcore's live models:
  - `qwen3-30b-a3b-fp8` (default)
  - `qwen3-coder-30b-a3b-fp8`
  - `qwen3-vl-30b-a3b-fp8`
- Full tool-calling support (`Tool`, `ToolSchema`, `FunctionCall`, `FunctionExecutionResultMessage`) for both `create()` and `create_stream()`, plus JSON mode and Pydantic structured outputs.
- Thread-safe `ReceiptLedger` recording every turn's signed Idemcore receipt (`last_receipt`, `receipts`, `receipt_entries`).
- Offline Ed25519 signature and canonical SHA-256 verification via `verify_receipt()`.

## Installation

```bash
pip install idemcore-autogen
```

## Quick Start

```python
import asyncio
import os

from autogen_core.models import SystemMessage, UserMessage
from idemcore_autogen import IdemcoreChatCompletionClient, verify_receipt


async def main() -> None:
    async with IdemcoreChatCompletionClient(
        model="qwen3-30b-a3b-fp8",
        api_key=os.environ["IDEMCORE_API_KEY"],
    ) as client:
        result = await client.create(
            [
                SystemMessage(content="You are a concise assistant."),
                UserMessage(
                    content="Summarize reproducible inference in one sentence.", source="user"
                ),
            ]
        )
        print(result.content)
        print("Usage:", client.total_usage())

        # Inspect the signed receipt captured for this turn
        receipt = client.last_receipt
        if receipt is not None:
            check = verify_receipt(receipt, public_key=os.environ["IDEMCORE_PUBLIC_KEY"])
            print("Receipt verified:", check.ok, check.receipt_sha256)


asyncio.run(main())
```

## Streaming

```python
from autogen_core.models import CreateResult, UserMessage

async for item in client.create_stream([UserMessage(content="Hello!", source="user")]):
    if isinstance(item, CreateResult):
        print("\nFinal finish_reason:", item.finish_reason)
    else:
        print(item, end="", flush=True)
```

## Tool Calling

Pass AutoGen `Tool` instances or `ToolSchema` dictionaries to `create()` or `create_stream()`. When the model requests tool calls, `CreateResult.content` is a `list[FunctionCall]` and `CreateResult.finish_reason` is `"function_calls"`. Send execution outputs back via `FunctionExecutionResultMessage`.

## Offline Receipt Verification

`verify_receipt()` accepts a receipt dict, a `ReceiptEntry`, a `ReceiptLedger`, or an `IdemcoreChatCompletionClient` instance:

```python
from idemcore_autogen import verify_receipt

check = verify_receipt(
    client,
    public_key=ed25519_public_key_pem_or_jwk_or_hex,
    expected_sha256=client.last_receipt_entry.receipt_sha256,
)
assert check.ok
```

## Development

```bash
pytest -v
ruff check .
ruff format --check .
python -m build
```

## Receipt verification keys

Receipt verification follows the Idemcore SDK. It accepts the `r1`, `r2` and `r6-draft` receipt formats and checks the Ed25519 signature over the `idemcore-receipt/r1` domain and the canonical receipt body. By default it trusts the bundled Idemcore production public keys. Pass `public_key` to trust your own key instead.

## License

Apache-2.0. See [LICENSE](LICENSE).
