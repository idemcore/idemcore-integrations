# idemcore-langfuse

Langfuse observability integration for Idemcore inference. `idemcore-langfuse` logs Idemcore chat completions as Langfuse generations, attaches Idemcore signed-receipt metadata to each generation, and records a numeric receipt verification score.

- Sync and async calls through `httpx` to `https://api.idemcore.net/v1/chat/completions`.
- `temperature=0.0` is enforced on every request.
- Hosted models: `qwen3-30b-a3b-fp8` (default), `qwen3-coder-30b-a3b-fp8`, `qwen3-vl-30b-a3b-fp8`.
- Thread-safe `ReceiptLedger`, optional JSONL `receipt_log_path`, offline Ed25519 + canonical SHA-256 `verify_receipt()`.
- Works with any duck-typed Langfuse client (`trace()` returning an object with `generation()`); without one, a small built-in in-memory `FallbackLangfuseClient` keeps the same API.

## Install

```bash
pip install idemcore-langfuse
pip install "idemcore-langfuse[langfuse]"   # with the Langfuse SDK (langfuse>=2.0)
```

Set your API key in `IDEMCORE_API_KEY` (or pass `api_key=`).

## Quickstart with the Langfuse SDK

```python
from langfuse import Langfuse

from idemcore_langfuse import IdemcoreLangfuseClient

langfuse = Langfuse()  # reads LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY
client = IdemcoreLangfuseClient(langfuse=langfuse)  # reads IDEMCORE_API_KEY

result = client.chat("Explain idempotency in one sentence.")
print(result.content, result.receipt_verified)

client.flush()
langfuse.flush()
```

## Quickstart with the built-in fallback client

```python
from idemcore_langfuse import FallbackLangfuseClient, IdemcoreLangfuseClient

langfuse = FallbackLangfuseClient()
client = IdemcoreLangfuseClient(langfuse=langfuse)

result = client.chat("Hello")
for generation in langfuse.generations:
    print(generation.metadata, generation.scores)
```

Async usage:

```python
result = await client.achat([{"role": "user", "content": "Hello"}])
```

Attach a generation to an existing trace, or record on an existing generation:

```python
trace = langfuse.trace(name="rag-pipeline")
result = client.chat("Summarize the context.", trace=trace)
```

## Record a receipt by hand

```python
from idemcore_langfuse import record_receipt_on_generation

generation = langfuse.trace(name="evaluation").generation(name="answer")
check = record_receipt_on_generation(generation, receipt)
print(check.valid, check.reason)
```

`record_receipt_on_generation` accepts a duck-typed generation, trace, span, or plain `dict`. When the target has no `score()` method, the score is written to the given `trace` or `langfuse` client instead.

## Receipt verification

Each response receipt is verified offline with Ed25519 over the canonical JSON payload (sorted keys, compact separators, signature fields excluded) and its SHA-256 digest.

```python
from idemcore_langfuse import verify_receipt

check = verify_receipt(result.receipt, expected_sha256=result.receipt_sha256)
print(check.valid, check.reason, check.key_id)
```

- `verify_receipts=True` (default): records the metadata and the `idemcore_receipt_verified` score.
- `strict_receipts=True`: still records the failed metadata and the `0.0` score, marks the generation with level `ERROR`, then raises `IdemcoreReceiptError`.
- `public_key=`: use your own Ed25519 public key instead of the bundled Idemcore production keys.
- `receipt_log_path="receipts.jsonl"`: append one JSON line per call with the receipt and its verification outcome.

```python
client = IdemcoreLangfuseClient(
    langfuse=langfuse, strict_receipts=True, receipt_log_path="receipts.jsonl"
)
```

## Generation metadata and scores

| Key | Meaning |
| --- | --- |
| `idemcore_receipt_present` | Whether the response carried a receipt |
| `idemcore_receipt_sha256` | Canonical SHA-256 digest of the receipt |
| `idemcore_receipt_verified` | Offline verification result |
| `idemcore_receipt_key_id` | Receipt signing key id, when present |
| `idemcore_receipt_reason` | Failure reason, recorded when verification fails (for example `missing_receipt`, `invalid_signature`, `sha256_mismatch`) |

| Score | Value |
| --- | --- |
| `idemcore_receipt_verified` | `1.0` when the receipt verifies; `0.0` when it is missing, malformed, or tampered (with a short failure reason as the comment) |

API keys, authorization headers, receipt signatures, public keys, and internal compute fields are never written to Langfuse traces, generations, metadata, or scores.

## Supported models

| Model | Notes |
| --- | --- |
| `qwen3-30b-a3b-fp8` | Default model |
| `qwen3-coder-30b-a3b-fp8` | Supported |
| `qwen3-vl-30b-a3b-fp8` | Supported |

## Development

```bash
pip install -e ".[dev]"
pytest
ruff check .
ruff format --check .
python -m build
```

## Receipt verification keys

Receipt verification follows the Idemcore SDK. It accepts the `r1`, `r2` and `r6-draft` receipt formats and checks the Ed25519 signature over the `idemcore-receipt/r1` domain and the canonical receipt body. By default it trusts the bundled Idemcore production public keys. Pass `public_key` to trust your own key instead.

## License

Apache-2.0
