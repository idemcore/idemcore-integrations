# idemcore-haystack

Haystack chat generator for the [Idemcore](https://idemcore.net) API
(`https://api.idemcore.net/v1`). Each reply carries a signed, offline-verifiable
receipt in `ChatMessage.meta["idemcore_receipt"]`.

## Live model IDs

All three live hosted models are supported:

- `qwen3-30b-a3b-fp8` (default)
- `qwen3-coder-30b-a3b-fp8`
- `qwen3-vl-30b-a3b-fp8`

## Install

```bash
pip install idemcore-haystack
export IDEMCORE_API_KEY=idc_live_...
```

Optional open verifier for format v2 token logs:

```bash
pip install "idemcore-haystack[verify]"
```

## Quickstart

```python
from haystack.dataclasses import ChatMessage
from idemcore_haystack import IdemcoreChatGenerator, verify_haystack_receipt

generator = IdemcoreChatGenerator(
    model="qwen3-30b-a3b-fp8",
    api_base_url="https://api.idemcore.net/v1",
    generation_kwargs={"max_tokens": 128},
)

result = generator.run(
    messages=[
        ChatMessage.from_system("Answer concisely."),
        ChatMessage.from_user("Name the three primary colours."),
    ]
)

reply = result["replies"][0]
print(reply.text)
print(reply.meta["receipt_id"])         # rcpt_...
print(reply.meta["idemcore_receipt"])   # signed receipt payload

# Offline verification of the signed receipt:
check = verify_haystack_receipt(reply)
print(check.ok, check.receipt_id)
```

To automatically verify receipts on every `run()` call and raise
`IdemcoreReceiptError` on a missing or invalid receipt, pass
`verify_receipts=True`:

```python
generator = IdemcoreChatGenerator(
    model="qwen3-vl-30b-a3b-fp8",
    verify_receipts=True,
)
```

## Haystack Pipeline

`IdemcoreChatGenerator` implements Haystack component serialization
(`to_dict` / `from_dict`) with `Secret.from_env_var("IDEMCORE_API_KEY")` so it
works in standard Haystack pipelines.

## Sampling parameters

Idemcore uses greedy decoding (`temperature=0`). Non-zero `temperature` or
stochastic sampling parameters (`top_p != 1`, `top_k`, penalties, `n != 1`) raise
`ValueError`.

## Testing

```bash
pytest
ruff check .
```

All unit tests mock `https://api.idemcore.net/v1` locally and make no network
calls.

## License

Apache-2.0. See [LICENSE](./LICENSE).
