# idemcore-lm-eval

EleutherAI [`lm-evaluation-harness`](https://github.com/EleutherAI/lm-evaluation-harness) `LM` provider for [Idemcore](https://idemcore.net) deterministic inference with signed verifiable receipts.

## Features

- Implements `lm_eval.api.model.LM` as `IdemcoreLM` and registers it under the name `"idemcore"` with `register_model("idemcore")` when the package is imported.
- Supports `generate_until` tasks. Calls the Idemcore OpenAI-compatible `/v1/chat/completions` endpoint with `temperature=0.0` enforced (greedy decoding), whatever temperature is passed at construction or in `gen_kwargs`.
- Supports Idemcore hosted models:
  - `qwen3-30b-a3b-fp8` (default)
  - `qwen3-coder-30b-a3b-fp8`
  - `qwen3-vl-30b-a3b-fp8`
- Honours `max_gen_toks` (per request, falling back to the `max_gen_toks` model argument) and stop sequences (`until` as a string or a list of strings). Stop sequences are sent as `stop`, and returned text is also cut at the stop sequence on the client side.
- Optional `system_prompt`, and chat histories produced by `--apply_chat_template` are sent as chat messages.
- Optional `receipt_log_path`: appends one JSON line per request with the signed receipt and its `receipt_sha256`, so evaluation runs keep receipts next to eval results.
- Records signed receipts in a thread-safe `ReceiptLedger` (`lm.last_receipt`, `lm.last_receipt_entry`, `lm.receipts`, `lm.receipt_entries`, `lm.clear_receipts()`).
- Includes an offline Ed25519 + canonical SHA-256 `verify_receipt()` helper.
- `loglikelihood` and `loglikelihood_rolling` raise `NotImplementedError`, because the Idemcore chat API returns generated text rather than token log-probabilities. Use generation tasks (for example `gsm8k`, `ifeval`).

## Installation

```bash
pip install idemcore-lm-eval
```

## Quick start

Set your Idemcore API key:

```bash
export IDEMCORE_API_KEY=...
```

### Command line

lm-eval looks up models by name in its registry. The `idemcore-lm-eval` command imports this package (which registers `"idemcore"`) and then runs the lm-eval CLI with the same arguments:

```bash
idemcore-lm-eval run --model idemcore \
  --model_args model=qwen3-30b-a3b-fp8,max_gen_toks=256,receipt_log_path=receipts.jsonl \
  --tasks gsm8k --apply_chat_template --output_path results/
```

The plain `lm-eval` command does not import third-party providers, so use `idemcore-lm-eval` or the Python API below.

Model arguments:

| Argument | Default | Meaning |
| --- | --- | --- |
| `model` | `qwen3-30b-a3b-fp8` | Hosted model id (`pretrained` is accepted as an alias). |
| `max_gen_toks` | `256` | Default maximum generated tokens when a task does not set `max_gen_toks`. |
| `system_prompt` | none | System message prepended to each request. |
| `receipt_log_path` | none | JSONL file that receives one line per request with `receipt` and `receipt_sha256`. |
| `api_key` | `IDEMCORE_API_KEY` | Idemcore API key. |
| `base_url` | `https://api.idemcore.net/v1` | API base URL (`IDEMCORE_BASE_URL` overrides the default). |
| `timeout` | `120` | HTTP timeout in seconds. |
| `max_retries` | `3` | Retries for connection errors and retryable HTTP status codes. |
| `truncate_at_stop` | `true` | Cut returned text at the stop sequence on the client side. |

### Python

```python
import idemcore_lm_eval  # registers the "idemcore" model
import lm_eval

results = lm_eval.simple_evaluate(
    model="idemcore",
    model_args="model=qwen3-30b-a3b-fp8,receipt_log_path=receipts.jsonl",
    tasks=["gsm8k"],
    apply_chat_template=True,
)
print(results["results"])
```

Or construct the provider directly and call `generate_until`:

```python
from lm_eval.api.instance import Instance

from idemcore_lm_eval import IdemcoreLM, verify_receipt

lm = IdemcoreLM(model="qwen3-30b-a3b-fp8", receipt_log_path="receipts.jsonl")
requests = [
    Instance(
        request_type="generate_until",
        doc={},
        arguments=("Question: What is 2 + 2?\nAnswer:", {"until": ["\n"], "max_gen_toks": 32}),
        idx=0,
    )
]
print(lm.generate_until(requests))

entry = lm.last_receipt_entry
if entry is not None:
    check = verify_receipt(entry.receipt, expected_sha256=entry.receipt_sha256)
    print("Receipt valid:", check.valid)
```

## Receipts

Each successful response that carries a signed Idemcore receipt is appended to the provider ledger. When `receipt_log_path` is set, one JSON line per request is appended to that file with `request_index`, `response_id`, `model`, `receipt` and `receipt_sha256` (`receipt` is `null` when the response carried no receipt).

```python
import json

from idemcore_lm_eval import verify_receipt

with open("receipts.jsonl", encoding="utf-8") as handle:
    for line in handle:
        record = json.loads(line)
        if record["receipt"] is not None:
            result = verify_receipt(record["receipt"], expected_sha256=record["receipt_sha256"])
            print(record["request_index"], result.valid, result.reason)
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
