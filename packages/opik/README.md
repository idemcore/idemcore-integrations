# idemcore-opik

Comet Opik tracing, span metadata, and feedback-score integration for [Idemcore](https://idemcore.net) deterministic inference with offline Ed25519 signed receipt verification.

## Features

- **Sync and async client**: `IdemcoreOpikClient` provides `chat()` and `achat()` over `httpx`, calling `https://api.idemcore.net/v1/chat/completions` with `temperature=0.0` enforced.
- **Duck-typed Opik support**: Works with an `opik.Opik` client, an Opik trace, an Opik span, and with the built-in in-memory `FallbackOpikClient`, `FallbackOpikTrace`, and `FallbackOpikSpan`.
- **Receipt metadata**: Records `idemcore.receipt.present`, `idemcore.receipt.sha256`, `idemcore.receipt.verified`, and `idemcore.receipt.key_id` (plus `idemcore.receipt.reason` on failure) in trace or span metadata.
- **Feedback score**: Records feedback score `idemcore_receipt_verified` with value `1.0` when verified and `0.0` when the receipt is missing, malformed, or tampered, with a short non-sensitive reason on failure.
- **Strict mode**: `strict_receipts=True` records the failed trace or span metadata and the `0.0` feedback score, then raises `IdemcoreReceiptError` (fail-closed).
- **Redacted attachment**: Optionally attaches the redacted canonical receipt as `receipts/<sha256>.json`.
- **Offline verification**: Thread-safe `ReceiptLedger`, optional JSONL `receipt_log_path`, and `verify_receipt()` (Ed25519 signature plus canonical SHA-256).
- **No secret leakage**: API keys, authorization values, raw signatures, embedded public keys, and internal compute fields are never written to Opik.

## Installation

```bash
pip install idemcore-opik
```

To install with the optional Comet Opik SDK extra:

```bash
pip install "idemcore-opik[opik]"
```

## Quickstart with the `opik` SDK

```python
import opik
from idemcore_opik import IdemcoreOpikClient

op = opik.Opik(project_name="idemcore-eval")

with IdemcoreOpikClient(
    api_key="...",  # or set IDEMCORE_API_KEY
    opik_client=op,
    project_name="idemcore-eval",
    attach_receipts=True,
) as client:
    result = client.chat("Summarize the receipt format.")
    print(result.content, result.receipt_verified, result.trace_id, result.span_id)

op.flush()
```

Each call creates an Opik trace named `idemcore.chat` with an `llm` span underneath. The receipt metadata, output, feedback score, and optional attachment are recorded on the span. Pass `create_span=False` to record them on the trace instead.

## Quickstart with an existing trace or span

```python
import opik
from idemcore_opik import IdemcoreOpikClient

op = opik.Opik()
trace = op.trace(name="my-pipeline", input={"q": "hello"})
span = trace.span(name="idemcore.chat", type="llm")

# Receipt metadata is added to this span.
client = IdemcoreOpikClient(span=span)
result = client.chat("hello")

# Or pass trace=trace to create a child span under your trace.
trace.end(output={"answer": result.content})
```

Pass `end_observation=False` to add metadata without ending the trace or span.

## Offline Quickstart with `FallbackOpikClient`

```python
from idemcore_opik import FallbackOpikClient, record_receipt_in_opik

op = FallbackOpikClient(project_name="offline-check")
outcome = record_receipt_in_opik(op, receipt, attach_receipt=True)
print(outcome.valid, outcome.metadata, outcome.score_value)

for span in op.spans:
    print(span.metadata, span.attachments)
print(op.feedback)
print(op.attachments())
```

`FallbackOpikClient` keeps traces, spans, feedback scores, and attachments in memory, so tests run without the Opik SDK and without network access.

## `record_receipt_in_opik`

`record_receipt_in_opik(target, receipt, ...)` verifies a receipt offline (or accepts a precomputed `verification`) and records it on any duck-typed Opik target:

- **Client** (`opik.Opik`, `FallbackOpikClient`, or any object with `trace()`): creates a trace, and by default an `llm` span under it, with the receipt fields in metadata, then logs the feedback score with `span.log_feedback_score(...)` or `trace.log_feedback_score(...)`, falling back to `client.log_spans_feedback_scores(...)` or `client.log_traces_feedback_scores(...)`.
- **Trace** (object with `span()`): creates a child span by default, or updates the trace metadata with `trace.update(metadata=...)` when `create_span=False`.
- **Span** (object with `trace_id`): updates the span metadata with `span.update(metadata=...)` and logs the feedback score on the span.

Created or updated traces and spans are ended with `trace.end(...)` or `span.end(...)` unless `end_observation=False`.

## Recorded Fields

| Location | Key | Description |
| --- | --- | --- |
| Trace or span `metadata` | `idemcore.receipt.present` | Boolean indicating whether a receipt was returned |
| Trace or span `metadata` | `idemcore.receipt.sha256` | Canonical SHA-256 hex digest of the receipt payload |
| Trace or span `metadata` | `idemcore.receipt.verified` | Boolean Ed25519 + SHA-256 verification status |
| Trace or span `metadata` | `idemcore.receipt.key_id` | Signing key identifier from the receipt |
| Trace or span `metadata` | `idemcore.receipt.reason` | Failure reason when verification fails |
| Feedback score | `idemcore_receipt_verified` | `1.0` when verified; `0.0` when missing, malformed, or tampered |
| Attachment (optional) | `receipts/<sha256>.json` | Canonical receipt JSON payload with secrets and raw signatures omitted |

The optional attachment stores the canonical receipt payload with the raw signature, the embedded public key, API keys, authorization values, and internal compute fields removed. The file name carries the canonical SHA-256 digest of the full receipt. The raw signature and embedded public key are kept in the in-memory `ReceiptLedger` and the optional JSONL receipt log (for example `receipts.jsonl`) for offline verification, and are never written to Opik. With the Opik SDK, attachments are passed when a trace or span is created; on an existing trace or span they are kept locally when the object exposes an `attachments` container.

## Supported Hosted Models

- `qwen3-30b-a3b-fp8` (default)
- `qwen3-coder-30b-a3b-fp8`
- `qwen3-vl-30b-a3b-fp8`

## Receipt verification keys

Receipt verification follows the Idemcore SDK. It accepts the `r1`, `r2` and `r6-draft` receipt formats and checks the Ed25519 signature over the `idemcore-receipt/r1` domain and the canonical receipt body. By default it trusts the bundled Idemcore production public keys. Pass `public_key` to trust your own key instead.

## License

Apache-2.0. See [LICENSE](LICENSE).
