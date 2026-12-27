# idemcore-llamaindex

LlamaIndex `CustomLLM` wrapper for the Idemcore OpenAI-compatible API (`https://api.idemcore.net/v1/chat/completions`), capturing signed Idemcore receipts on every response and providing an offline Ed25519 receipt verification helper.

## Installation

```bash
pip install idemcore-llamaindex
```

For optional delegation to the `idemcore` Python SDK verifier:

```bash
pip install "idemcore-llamaindex[sdk]"
```

## Quickstart

Set `IDEMCORE_API_KEY` in your environment (or pass `api_key="..."` to `IdemcoreLLM`).

### Completion

```python
from idemcore_llamaindex import IdemcoreLLM, verify_receipt

llm = IdemcoreLLM(model="qwen3-30b-a3b-fp8")
response = llm.complete("Summarize the purpose of a cryptographic receipt.")

print(response.text)
receipt = response.additional_kwargs["idemcore_receipt"]
print("Receipt ID:", receipt.get("receipt_id"))
print("Last receipt:", llm.last_receipt)
```

### Chat

```python
from llama_index.core.llms import ChatMessage, MessageRole
from idemcore_llamaindex import IdemcoreLLM

llm = IdemcoreLLM(model="qwen3-vl-30b-a3b-fp8")
reply = llm.chat(
    [
        ChatMessage(role=MessageRole.SYSTEM, content="Answer concisely."),
        ChatMessage(role=MessageRole.USER, content="What is 2 + 2?"),
    ]
)

print(reply.message.content)
print(reply.additional_kwargs["idemcore_receipt"])
```

### Streaming

```python
from idemcore_llamaindex import IdemcoreLLM

llm = IdemcoreLLM(model="qwen3-coder-30b-a3b-fp8")
for chunk in llm.stream_complete("Count from 1 to 3."):
    print(chunk.delta, end="", flush=True)

print("\nCaptured receipt:", llm.last_receipt)
```

`stream_chat` works the same way and attaches `additional_kwargs["idemcore_receipt"]` as soon as the receipt arrives in the SSE stream.

## Offline Receipt Verification

`verify_receipt()` verifies a signed receipt offline without making any network calls. It accepts a LlamaIndex `CompletionResponse`, `ChatResponse`, `ChatMessage`, an `IdemcoreLLM` instance (via `last_receipt`), or a raw receipt dict.

```python
from idemcore_llamaindex import verify_receipt

result = verify_receipt(response, public_key=ED25519_PUBLIC_KEY)
assert result.ok
print("Verified receipt SHA-256:", result.receipt_sha256)
```

You can also pass a `keys` mapping (`{key_id: public_key}` or a JWKS-style dict with a `"keys"` list) or set `raise_on_failure=True` to raise `IdemcoreReceiptError` on verification failure.

## Supported Models

- `qwen3-30b-a3b-fp8` (default)
- `qwen3-coder-30b-a3b-fp8`
- `qwen3-vl-30b-a3b-fp8`

Idemcore uses greedy decoding; `temperature` must be `0` or omitted, and sampling parameters such as `top_p != 1`, `top_k`, `presence_penalty`, `frequency_penalty`, and `n != 1` are rejected client-side.

## License

Apache-2.0
