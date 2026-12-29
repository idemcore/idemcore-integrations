# idemcore-ragas

Ragas LLM for [Idemcore](https://idemcore.net) deterministic inference with signed verifiable receipts.

## Features

- `IdemcoreRagasLLM` subclasses `ragas.llms.BaseRagasLLM` when `ragas` is installed. When `ragas` is not installed, a small local base class is used, so the package imports and runs without the optional dependency. Results use `langchain_core.outputs.LLMResult` / `Generation` when available, with local equivalents otherwise.
- Implements `generate_text(prompt, n=1, temperature=0.0, stop=None, callbacks=None)`, `agenerate_text(...)`, and `is_finished(response)` over synchronous and asynchronous `httpx` clients.
- Accepts a Ragas `PromptValue` (via `to_messages()` or `to_string()`), a plain string, or a list of chat messages.
- Calls the Idemcore OpenAI-compatible `/v1/chat/completions` endpoint with `temperature=0.0` (greedy decoding), whatever temperature is passed at construction, in `extra_body`, or per call.
- Supports Idemcore hosted models:
  - `qwen3-30b-a3b-fp8` (default)
  - `qwen3-coder-30b-a3b-fp8`
  - `qwen3-vl-30b-a3b-fp8`
- `n` completions (`n >= 1`), `stop` sequences, optional `system_prompt`, and `max_tokens`.
- Returns an `LLMResult` with `generations=[[Generation(text=..., generation_info={"finish_reason": ...}), ...]]` and `llm_output` containing `model_name`, `token_usage`, and `idemcore_receipt` (`{"receipt": ..., "receipt_sha256": ...}`).
- `is_finished(response)` returns `True` when every generation finished cleanly (`finish_reason` is `"stop"` or `"tool_calls"`), and `False` for truncated (`"length"`), missing, or empty generations.
- Optional `receipt_log_path`: appends a JSON line per request with the signed receipt, its `receipt_sha256`, and model metadata.
- Records signed receipts in a thread-safe `ReceiptLedger` (`llm.last_receipt`, `llm.last_receipt_entry`, `llm.receipts`, `llm.receipt_entries`, `llm.clear_receipts()`, `llm.ledger`).
- `ReceiptVerificationMetric` (Ragas-compatible single-turn metric) and `assert_valid_receipt()` verify receipts offline with Ed25519 and canonical SHA-256, and fail closed when a receipt is missing, malformed, or tampered with.

## Installation

```bash
pip install idemcore-ragas
# with Ragas:
pip install "idemcore-ragas[ragas]"
```

## Quick start

Set your Idemcore API key:

```bash
export IDEMCORE_API_KEY=...
```

### Use with a Ragas evaluation

```python
from ragas import evaluate
from ragas.dataset_schema import EvaluationDataset, SingleTurnSample
from ragas.metrics import Faithfulness

from idemcore_ragas import IdemcoreRagasLLM

llm = IdemcoreRagasLLM(
    model="qwen3-30b-a3b-fp8",
    receipt_log_path="receipts.jsonl",
)

samples = [
    SingleTurnSample(
        user_input="What is a signed receipt?",
        response="A signed record of an inference request and its output.",
        retrieved_contexts=["A receipt is signed for each inference request."],
    )
]

result = evaluate(
    dataset=EvaluationDataset(samples=samples),
    metrics=[Faithfulness(llm=llm)],
)
print(result)
print(llm.last_receipt)
```

### Direct generation

```python
import asyncio

from idemcore_ragas import IdemcoreRagasLLM

llm = IdemcoreRagasLLM(model="qwen3-vl-30b-a3b-fp8")
result = llm.generate_text("Summarise: receipts bind a request to its output.")
print(result.generations[0][0].text)
print(result.llm_output["idemcore_receipt"])
print(llm.is_finished(result))

print(asyncio.run(llm.agenerate_text("Say hello.", n=2)).generations[0])
```

Constructor options:

| Option | Default | Meaning |
| --- | --- | --- |
| `model` | `qwen3-30b-a3b-fp8` | Hosted model id. |
| `api_key` | `IDEMCORE_API_KEY` | Idemcore API key. |
| `base_url` | `https://api.idemcore.net/v1` | API base URL (`IDEMCORE_BASE_URL` overrides the default). |
| `system_prompt` | none | System message prepended to each request. |
| `max_tokens` | none | Maximum generated tokens. |
| `stop` | none | Stop sequence or list of stop sequences. |
| `receipt_log_path` | none | JSONL file that receives a line per request with `receipt` and `receipt_sha256`. |
| `timeout` | `120` | HTTP timeout in seconds. |
| `max_retries` | `2` | Retries for connection errors and retryable HTTP status codes. |
| `strict_models` | `false` | Raise an error for model ids outside the hosted list. |

### Check receipts in an evaluation suite

`ReceiptVerificationMetric` reads the receipt from `sample.metadata["idemcore_receipt"]`, `sample["idemcore_receipt"]`, or `llm_output["idemcore_receipt"]` (for example on the `LLMResult` returned by `generate_text`), and otherwise from an attached `llm=` or `ledger=` (`last_receipt`). The receipt may be the raw receipt or the `{"receipt": ..., "receipt_sha256": ...}` envelope; when a digest is present it must match. A valid receipt scores `1.0`; a missing, malformed, or tampered receipt scores `0.0`, and the reason is stored in `last_reason`.

```python
from idemcore_ragas import IdemcoreRagasLLM, ReceiptVerificationMetric, assert_valid_receipt

llm = IdemcoreRagasLLM(receipt_log_path="receipts.jsonl")
result = llm.generate_text("Explain signed receipts in a sentence.")

row = {
    "user_input": "Explain signed receipts in a sentence.",
    "response": result.generations[0][0].text,
    "metadata": {"idemcore_receipt": result.llm_output["idemcore_receipt"]},
}

receipt_metric = ReceiptVerificationMetric()
print(receipt_metric.single_turn_score(row), receipt_metric.last_reason)

# Or assert directly; raises AssertionError when the receipt is missing or invalid.
assert_valid_receipt(row)
```

### Verify a receipt log offline

```python
import json

from idemcore_ragas import verify_receipt

with open("receipts.jsonl", encoding="utf-8") as handle:
    for line in handle:
        record = json.loads(line)
        if record["receipt"] is not None:
            checked = verify_receipt(record["receipt"], expected_sha256=record["receipt_sha256"])
            print(record["request_index"], checked.valid, checked.reason)
```

Verification runs offline. It recomputes the canonical SHA-256 digest of the receipt payload (signature fields excluded) and checks the Ed25519 signature against the supplied public key, or the `public_key` field carried in the receipt.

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
