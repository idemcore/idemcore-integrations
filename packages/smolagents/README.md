# idemcore-smolagents

smolagents `Model` provider for [Idemcore](https://idemcore.net) deterministic inference with signed verifiable receipts.

## Features

- Implements the smolagents `Model` interface: `generate()`, `__call__()`, and `generate_stream()` (server-sent events).
- Calls the Idemcore OpenAI-compatible `/v1/chat/completions` endpoint with `temperature=0.0` enforced (greedy decoding).
- Supports Idemcore hosted models:
  - `qwen3-30b-a3b-fp8` (default)
  - `qwen3-coder-30b-a3b-fp8`
  - `qwen3-vl-30b-a3b-fp8`
- Works with smolagents `ToolCallingAgent` (native tool calls) and `CodeAgent`, including stop sequences and `stream_outputs=True`.
- Captures signed Idemcore receipts in a thread-safe `ReceiptLedger` (`model.last_receipt`, `model.last_receipt_entry`, `model.receipts`, `model.receipt_entries`, `model.clear_receipts()`).
- Includes an offline Ed25519 + canonical SHA-256 `verify_receipt()` helper.

## Installation

```bash
pip install idemcore-smolagents
```

## Quick Start

```python
from smolagents import CodeAgent, tool
from idemcore_smolagents import IdemcoreModel, verify_receipt


@tool
def multiply(a: int, b: int) -> int:
    """Multiply two whole numbers.

    Args:
        a: The left operand.
        b: The right operand.
    """
    return a * b


model = IdemcoreModel(
    model_id="qwen3-30b-a3b-fp8",
    api_key="ic_live_...",  # or set IDEMCORE_API_KEY
)

agent = CodeAgent(tools=[multiply], model=model)
print(agent.run("What is 19 times 23?"))

receipt = model.last_receipt
if receipt is not None:
    check = verify_receipt(receipt)
    print("Receipt valid:", check.valid, check.receipt_sha256)
```

## Tool calling

```python
from smolagents import ToolCallingAgent

agent = ToolCallingAgent(tools=[multiply], model=model)
print(agent.run("What is 7 times 6?"))
```

## Streaming

```python
agent = CodeAgent(tools=[multiply], model=model, stream_outputs=True)
print(agent.run("Compute 12 times 12."))

for delta in model.generate_stream([{"role": "user", "content": "Say hello."}]):
    if delta.content:
        print(delta.content, end="", flush=True)
```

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

## Receipt verification keys

Receipt verification follows the Idemcore SDK. It accepts the `r1`, `r2` and `r6-draft` receipt formats and checks the Ed25519 signature over the `idemcore-receipt/r1` domain and the canonical receipt body. By default it trusts the bundled Idemcore production public keys. Pass `public_key` to trust your own key instead.

## License

Apache-2.0
