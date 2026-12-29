# idemcore-deepeval

DeepEval judge model for [Idemcore](https://idemcore.net) deterministic inference with signed verifiable receipts.

## Features

- `IdemcoreDeepEvalLLM` subclasses `deepeval.models.DeepEvalBaseLLM` when `deepeval` is installed. When `deepeval` is not installed, a small local base class is used, so the package imports and runs without the optional dependency.
- Implements `load_model()`, `get_model_name()`, `generate(prompt, schema=None)`, and `a_generate(prompt, schema=None)` over synchronous and asynchronous `httpx` clients.
- Calls the Idemcore OpenAI-compatible `/v1/chat/completions` endpoint with `temperature=0.0` (greedy decoding), whatever temperature is passed at construction, in `extra_body`, or per call.
- Supports Idemcore hosted models:
  - `qwen3-30b-a3b-fp8` (default)
  - `qwen3-coder-30b-a3b-fp8`
  - `qwen3-vl-30b-a3b-fp8`
- Optional `system_prompt`, `max_tokens`, and `stop` sequences.
- Optional pydantic `schema`: sends a JSON schema `response_format` and returns the parsed pydantic object, matching the structured judge pattern used by DeepEval metrics.
- Optional `receipt_log_path`: appends a JSON line per request with the signed receipt, its `receipt_sha256`, and model metadata.
- Records signed receipts in a thread-safe `ReceiptLedger` (`llm.last_receipt`, `llm.last_receipt_entry`, `llm.receipts`, `llm.receipt_entries`, `llm.clear_receipts()`, `llm.ledger`).
- `ReceiptMetric` (a DeepEval-compatible metric) and `assert_valid_receipt()` verify receipts offline with Ed25519 and canonical SHA-256, and fail closed when a receipt is missing, malformed, or tampered with.

## Installation

```bash
pip install idemcore-deepeval
# with DeepEval:
pip install "idemcore-deepeval[deepeval]"
```

## Quick start

Set your Idemcore API key:

```bash
export IDEMCORE_API_KEY=...
```

### Use as a DeepEval judge model

```python
from deepeval.metrics import AnswerRelevancyMetric
from deepeval.test_case import LLMTestCase

from idemcore_deepeval import IdemcoreDeepEvalLLM

judge = IdemcoreDeepEvalLLM(
    model="qwen3-30b-a3b-fp8",
    receipt_log_path="receipts.jsonl",
)

metric = AnswerRelevancyMetric(model=judge)
metric.measure(
    LLMTestCase(
        input="What is a signed receipt?",
        actual_output="A signed record of an inference request and its output.",
    )
)
print(metric.score, metric.reason)
print(judge.last_receipt)
```

### Direct generation

```python
import asyncio

from pydantic import BaseModel

from idemcore_deepeval import IdemcoreDeepEvalLLM


class Verdict(BaseModel):
    score: float
    reason: str


llm = IdemcoreDeepEvalLLM(model="qwen3-vl-30b-a3b-fp8")
print(llm.generate("Summarise: receipts bind a request to its output."))

verdict = llm.generate("Score this answer: ...", schema=Verdict)
print(verdict.score, verdict.reason)

print(asyncio.run(llm.a_generate("Say hello.")))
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

Attach the receipt to the test case metadata, for example after generating the output with `IdemcoreDeepEvalLLM`:

```python
from deepeval.test_case import LLMTestCase

from idemcore_deepeval import IdemcoreDeepEvalLLM, ReceiptMetric, assert_valid_receipt

llm = IdemcoreDeepEvalLLM(receipt_log_path="receipts.jsonl")
answer = llm.generate("Explain signed receipts in a sentence.")
entry = llm.last_receipt_entry

test_case = LLMTestCase(
    input="Explain signed receipts in a sentence.",
    actual_output=answer,
    additional_metadata={
        "idemcore_receipt": entry.receipt,
        "receipt_sha256": entry.receipt_sha256,
    },
)

receipt_metric = ReceiptMetric()
receipt_metric.measure(test_case)
assert receipt_metric.is_successful(), receipt_metric.reason

# Or assert directly; raises AssertionError when the receipt is missing or invalid.
assert_valid_receipt(test_case)
```

`ReceiptMetric` reads the receipt from `test_case.additional_metadata["idemcore_receipt"]` (or `metadata`), and otherwise from an attached `llm=` or `ledger=` (`last_receipt`). When the metadata also carries `receipt_sha256`, the canonical digest must match. A valid receipt scores `1.0`; a missing, malformed, or tampered receipt scores `0.0` with `success=False`.

### Verify a receipt log offline

```python
import json

from idemcore_deepeval import verify_receipt

with open("receipts.jsonl", encoding="utf-8") as handle:
    for line in handle:
        record = json.loads(line)
        if record["receipt"] is not None:
            result = verify_receipt(record["receipt"], expected_sha256=record["receipt_sha256"])
            print(record["request_index"], result.valid, result.reason)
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
