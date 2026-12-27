# langchain-idemcore

LangChain chat model for the [Idemcore](https://idemcore.net) API
(`https://api.idemcore.net/v1`). Every answer carries a signed, independently
verifiable receipt stored on `AIMessage.response_metadata["idemcore_receipt"]`
(and `response_metadata["receipt"]`).

Documentation: https://idemcore.net/integrations/langchain

## Live model IDs

All three live hosted models are supported:

- `qwen3-30b-a3b-fp8`
- `qwen3-coder-30b-a3b-fp8`
- `qwen3-vl-30b-a3b-fp8`

## Install

```bash
pip install langchain-idemcore
export IDEMCORE_API_KEY=idc_live_...
```

Requires `idemcore>=0.5.0,<0.6`. Optional: `pip install "langchain-idemcore[verify]"`
adds the open verifier `idemcore-verify>=0.5.0` to check format v2 token logs.

## Quickstart

```python
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_idemcore import ChatIdemcore, IdemcoreReceiptHandler, verify_langchain_receipt

llm = ChatIdemcore(
    model="qwen3-30b-a3b-fp8",
    base_url="https://api.idemcore.net/v1",
    max_tokens=128,
)
handler = IdemcoreReceiptHandler()

msg = llm.invoke(
    [
        SystemMessage(content="Answer concisely."),
        HumanMessage(content="Name the three primary colours."),
    ],
    config={"callbacks": [handler]},
)
print(msg.content)
print(msg.response_metadata["receipt_id"])         # rcpt_...
print(msg.response_metadata["idemcore_receipt"])   # signed receipt payload
print(handler.to_jsonl())

# Offline verification of the signed receipt:
bundle = verify_langchain_receipt(msg)
print(bundle.ok, bundle.verification.levels)
```

To automatically verify receipts on every `invoke` / `ainvoke` call, pass
`verify_receipts=True`:

```python
llm = ChatIdemcore(model="qwen3-vl-30b-a3b-fp8", verify_receipts=True)
```

## Streaming

Streaming yields `AIMessageChunk`s and attaches the receipt on the final chunk:

```python
for chunk in llm.stream([HumanMessage(content="Write one short sentence.")]):
    print(chunk.content, end="")
```

## Tool calling

`bind_tools` sends OpenAI-format tools to hosted models. Tool calls are returned
on `AIMessage.tool_calls`, and every answer still carries a signed receipt:

```python
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import tool
from langchain_idemcore import ChatIdemcore, verify_langchain_receipt

@tool
def get_weather(city: str) -> str:
    """Get the current weather for a city."""
    return '{"city": "Hanoi", "temp_c": 24, "condition": "light rain"}'

llm = ChatIdemcore(model="qwen3-coder-30b-a3b-fp8", max_tokens=128).bind_tools([get_weather])
history = [HumanMessage(content="What is the weather in Hanoi right now?")]
ai = llm.invoke(history)
history += [
    ai,
    ToolMessage(
        content=get_weather.invoke(ai.tool_calls[0]["args"]),
        tool_call_id=ai.tool_calls[0]["id"],
    ),
]
final = llm.invoke(history)
print(final.content)
print(verify_langchain_receipt(final).ok)
```

## Sampling parameters

Idemcore uses greedy decoding (`temperature=0`). Non-zero `temperature`,
stochastic sampling parameters (`top_p != 1`, `top_k`, penalties, `n != 1`), and
`stop` sequences raise `InvalidRequestError`.

## Testing

```bash
pytest
ruff check .
```

Unit tests mock `https://api.idemcore.net/v1` locally without network access.

## License

Apache-2.0. See [LICENSE](./LICENSE).
