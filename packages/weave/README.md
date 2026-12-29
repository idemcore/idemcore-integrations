# idemcore-weave

W&B Weave tracing, call metadata, and evaluation scoring integration for [Idemcore](https://idemcore.net) deterministic inference with offline Ed25519 signed receipt verification.

## Features

- **Sync and async client**: `IdemcoreWeaveClient` provides `chat()` and `achat()` over `httpx`, calling `https://api.idemcore.net/v1/chat/completions` with `temperature=0.0` enforced.
- **Duck-typed Weave support**: Works with a Weave client (the object returned by `weave.init(...)`), an existing Weave call, and with the built-in in-memory `FallbackWeaveClient` and `FallbackWeaveCall`.
- **Receipt metadata**: Records `idemcore.receipt.present`, `idemcore.receipt.sha256`, `idemcore.receipt.verified`, and `idemcore.receipt.key_id` (plus `idemcore.receipt.reason` on failure) in call attributes and summary.
- **Feedback score**: Records feedback score `idemcore_receipt_verified` with value `1.0` when verified and `0.0` when the receipt is missing, malformed, or tampered, with a short non-sensitive reason on failure.
- **Evaluation scorer**: `IdemcoreReceiptScorer` follows the Weave `Scorer` convention (`score(*, output=...)`, `summarize(...)`) and works offline without the `weave` SDK.
- **Strict mode**: `strict_receipts=True` records the failed call metadata and the `0.0` score, then raises `IdemcoreReceiptError` (fail-closed).
- **Redacted payload**: Optionally stores the redacted canonical receipt as `receipts/<sha256>.json`.
- **Offline verification**: Thread-safe `ReceiptLedger`, optional JSONL `receipt_log_path`, and `verify_receipt()` (Ed25519 signature plus canonical SHA-256).
- **No secret leakage**: API keys, authorization values, raw signatures, embedded public keys, and internal compute fields are never written to Weave.

## Installation

```bash
pip install idemcore-weave
```

To install with the optional W&B Weave SDK extra:

```bash
pip install "idemcore-weave[weave]"
```

## Quickstart with the `weave` SDK

```python
import weave
from idemcore_weave import IdemcoreWeaveClient

weave_client = weave.init("idemcore-eval")

with IdemcoreWeaveClient(
    api_key="...",  # or set IDEMCORE_API_KEY
    weave_client=weave_client,
    attach_receipts=True,
) as client:
    result = client.chat("Summarize the receipt format.")
    print(result.content, result.receipt_verified, result.call_id)
```

Each request creates a Weave call with op name `idemcore.chat`. The receipt metadata is passed as call attributes when the call is created and copied into the call summary, the output is stored when the call is finished, and the score is added with `call.feedback.add(...)`.

## Quickstart with an existing Weave call

```python
import weave
from idemcore_weave import IdemcoreWeaveClient

weave_client = weave.init("idemcore-eval")
call = weave_client.create_call("my-pipeline", {"q": "hello"})

# Receipt metadata is merged into this call's summary.
client = IdemcoreWeaveClient(call=call)
result = client.chat("hello")

weave_client.finish_call(call, {"answer": result.content})
```

Weave treats call attributes as fixed once a call is created, so on an existing call the metadata is written to `call.summary`. It is also merged into `call.attributes` when that dictionary can be changed locally.

## Offline Quickstart with `FallbackWeaveClient`

```python
from idemcore_weave import FallbackWeaveClient, record_receipt_in_weave

wc = FallbackWeaveClient(project="offline-check")
outcome = record_receipt_in_weave(wc, receipt, attach_receipt=True)
print(outcome.valid, outcome.metadata, outcome.score_value)

for call in wc.calls:
    print(call.attributes, call.summary, call.payloads, call.feedback_entries)
```

`FallbackWeaveClient` keeps calls, attributes, summaries, feedback, and payloads in memory, so tests run without the Weave SDK and without network access.

## `record_receipt_in_weave`

`record_receipt_in_weave(target, receipt, ...)` verifies a receipt offline (or accepts a precomputed `verification`) and records it on any duck-typed Weave target:

- **Client** (the `weave.init(...)` client, `FallbackWeaveClient`, or any object with `create_call()`): creates a call with `client.create_call(op, inputs, attributes=...)`, writes the receipt fields to the call attributes and summary, finishes the call with `client.finish_call(call, output)` unless `finish_call=False`, and adds the score with `call.feedback.add(...)`.
- **Call** (object with `summary`, `attributes`, or `feedback`): merges the receipt fields into `call.summary` and adds the score on the call.

## `IdemcoreReceiptScorer`

```python
import weave
from idemcore_weave import IdemcoreReceiptScorer

scorer = IdemcoreReceiptScorer()

# Score a single output offline.
row = scorer.score(output={"output": "answer", "idemcore_receipt": receipt})
print(row["idemcore_receipt_verified"])  # 1.0 or 0.0

# Or use it inside a Weave evaluation.
evaluation = weave.Evaluation(dataset=[{"receipt": receipt}], scorers=[scorer.score])
```

The scorer looks for the receipt in `output` (as `idemcore_receipt`, `receipt`, a nested `idemcore.receipt`, a result object with a `receipt` attribute, or the receipt mapping itself), in `model_output`, and in a `receipt=` keyword. It returns `idemcore_receipt_verified` together with the non-sensitive receipt fields, and `idemcore.receipt.reason` on failure. `IdemcoreReceiptScorer.summarize(score_rows)` returns the mean score and the verified and total counts.

## Recorded Fields

| Location | Key | Description |
| --- | --- | --- |
| Call `attributes` and `summary` | `idemcore.receipt.present` | Boolean indicating whether a receipt was returned |
| Call `attributes` and `summary` | `idemcore.receipt.sha256` | Canonical SHA-256 hex digest of the receipt payload |
| Call `attributes` and `summary` | `idemcore.receipt.verified` | Boolean Ed25519 + SHA-256 verification status |
| Call `attributes` and `summary` | `idemcore.receipt.key_id` | Signing key identifier from the receipt |
| Call `attributes` and `summary` | `idemcore.receipt.reason` | Failure reason when verification fails |
| Call feedback (type `idemcore.receipt`) | `idemcore_receipt_verified` | `1.0` when verified; `0.0` when missing, malformed, or tampered |
| Payload (optional) | `receipts/<sha256>.json` | Canonical receipt JSON payload with secrets and raw signatures omitted |

The optional payload stores the canonical receipt payload with the raw signature, the embedded public key, API keys, authorization values, and internal compute fields removed. The name carries the canonical SHA-256 digest of the full receipt. The payload is stored in the call summary under the key `receipts/<sha256>.json` (and in `call.payloads` on `FallbackWeaveCall`). The raw signature and embedded public key are kept in the in-memory `ReceiptLedger` and the optional JSONL receipt log (for example `receipts.jsonl`) for offline verification, and are never written to Weave.

## Supported Hosted Models

- `qwen3-30b-a3b-fp8` (default)
- `qwen3-coder-30b-a3b-fp8`
- `qwen3-vl-30b-a3b-fp8`

## Receipt verification keys

Receipt verification follows the Idemcore SDK. It accepts the `r1`, `r2` and `r6-draft` receipt formats and checks the Ed25519 signature over the `idemcore-receipt/r1` domain and the canonical receipt body. By default it trusts the bundled Idemcore production public keys. Pass `public_key` to trust your own key instead.

## License

Apache-2.0. See [LICENSE](LICENSE).
