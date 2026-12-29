# idemcore-langsmith

LangSmith tracing, run metadata, and feedback integration for [Idemcore](https://idemcore.net) deterministic inference with offline Ed25519 signed receipt verification.

## Features

- **Sync and async client**: `IdemcoreLangsmithClient` provides `chat()` and `achat()` over `httpx`, calling `https://api.idemcore.net/v1/chat/completions` with `temperature=0.0` enforced.
- **Duck-typed LangSmith support**: Works with a `langsmith.Client`, a `langsmith.RunTree`, and with the built-in in-memory `FallbackLangsmithClient` and `FallbackRunTree`.
- **Receipt metadata**: Records `idemcore.receipt.present`, `idemcore.receipt.sha256`, `idemcore.receipt.verified`, and `idemcore.receipt.key_id` (plus `idemcore.receipt.reason` on failure) in run `extra.metadata`.
- **Feedback score**: Records feedback `idemcore_receipt_verified` with score `1.0` when verified and `0.0` when the receipt is missing, malformed, or tampered, with a short non-sensitive comment on failure.
- **Strict mode**: `strict_receipts=True` records the failed run metadata and the `0.0` feedback score, then raises `IdemcoreReceiptError` (fail-closed).
- **Redacted attachment**: Optionally attaches the redacted canonical receipt as `receipts/<sha256>.json`.
- **Offline verification**: Thread-safe `ReceiptLedger`, optional JSONL `receipt_log_path`, and `verify_receipt()` (Ed25519 signature plus canonical SHA-256).
- **No secret leakage**: API keys, authorization values, raw signatures, embedded public keys, and internal compute fields are never written to LangSmith.

## Installation

```bash
pip install idemcore-langsmith
```

To install with the optional LangSmith SDK extra:

```bash
pip install "idemcore-langsmith[langsmith]"
```

## Quickstart with `langsmith.Client`

```python
from langsmith import Client
from idemcore_langsmith import IdemcoreLangsmithClient

ls = Client()  # uses LANGSMITH_API_KEY from the environment

with IdemcoreLangsmithClient(
    api_key="...",  # or set IDEMCORE_API_KEY
    langsmith_client=ls,
    project_name="idemcore-eval",
    attach_receipts=True,
) as client:
    result = client.chat("Summarize the receipt format.")
    print(result.content, result.receipt_verified, result.run_id)
```

## Quickstart with `langsmith.RunTree`

```python
from langsmith.run_trees import RunTree
from idemcore_langsmith import IdemcoreLangsmithClient

trace = RunTree(name="my-pipeline", run_type="chain", inputs={"q": "hello"})
trace.post()
child = trace.create_child(name="idemcore.chat", run_type="llm", inputs={})

client = IdemcoreLangsmithClient(run=child)  # receipt metadata is added to this run
result = client.chat("hello")
child.post()
trace.end(outputs={"answer": result.content})
trace.patch()
```

Pass `end_run=False` to add metadata without ending the `RunTree`.

## Offline Quickstart with `FallbackLangsmithClient`

```python
from idemcore_langsmith import FallbackLangsmithClient, record_receipt_in_langsmith

ls = FallbackLangsmithClient(project_name="offline-check")
outcome = record_receipt_in_langsmith(ls, receipt, attach_receipt=True)
print(outcome.valid, outcome.metadata, outcome.score_value)

for run in ls.runs:
    print(ls.run_metadata(run["id"]))
print(ls.feedback)
print(ls.attachments())
```

The `FallbackLangsmithClient` keeps runs, feedback, and attachments in memory, so tests run without the LangSmith SDK and without network access.

## `record_receipt_in_langsmith`

`record_receipt_in_langsmith(target, receipt, ...)` verifies a receipt offline (or accepts a precomputed `verification`) and records it on any duck-typed LangSmith target. With a client, it creates a run (or updates `run_id`) with the receipt fields in `extra.metadata`, writes the outputs, attaches the redacted receipt when requested, and creates the feedback entry. With a `RunTree`, it calls `add_metadata`, sets outputs and attachments on the run, ends it (unless `end_run=False`), and creates feedback through the run or its `ls_client`.

## Recorded Fields

| Location | Key | Description |
| --- | --- | --- |
| Run `extra.metadata` | `idemcore.receipt.present` | Boolean indicating whether a receipt was returned |
| Run `extra.metadata` | `idemcore.receipt.sha256` | Canonical SHA-256 hex digest of the receipt payload |
| Run `extra.metadata` | `idemcore.receipt.verified` | Boolean Ed25519 + SHA-256 verification status |
| Run `extra.metadata` | `idemcore.receipt.key_id` | Signing key identifier from the receipt |
| Run `extra.metadata` | `idemcore.receipt.reason` | Failure reason when verification fails |
| Feedback | `idemcore_receipt_verified` | `1.0` when verified; `0.0` when missing, malformed, or tampered |
| Run attachment (optional) | `receipts/<sha256>.json` | Canonical receipt JSON payload with secrets and raw signatures omitted |

The optional attachment stores the canonical receipt payload with the raw signature, the embedded public key, API keys, authorization values, and internal compute fields removed. The file name carries the canonical SHA-256 digest of the full receipt. The raw signature and embedded public key are kept in the in-memory `ReceiptLedger` and the optional JSONL receipt log (for example `receipts.jsonl`) for offline verification, and are never written to LangSmith.

## Supported Hosted Models

- `qwen3-30b-a3b-fp8` (default)
- `qwen3-coder-30b-a3b-fp8`
- `qwen3-vl-30b-a3b-fp8`

## Receipt verification keys

Receipt verification follows the Idemcore SDK. It accepts the `r1`, `r2` and `r6-draft` receipt formats and checks the Ed25519 signature over the `idemcore-receipt/r1` domain and the canonical receipt body. By default it trusts the bundled Idemcore production public keys. Pass `public_key` to trust your own key instead.

## License

Apache-2.0. See [LICENSE](LICENSE).

