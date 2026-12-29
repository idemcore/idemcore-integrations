# idemcore-phoenix

Arize Phoenix / OpenInference tracing and evaluation integration for Idemcore inference with signed receipt verification.

## Features

- `IdemcorePhoenixClient` with sync `chat` and async `achat` over `httpx`, calling `https://api.idemcore.net/v1/chat/completions` (configurable `base_url`) with `temperature=0.0` enforced.
- One OpenInference LLM span per call, recorded through any OpenTelemetry `Tracer`, including the tracer provider from `phoenix.otel.register`.
- `record_receipt_on_phoenix_span` helper for existing spans or the current OpenTelemetry span.
- Built-in in-memory `FallbackPhoenixTracer` (with `FallbackPhoenixSpan`) and `InMemoryAnnotationStore`, so the package works without the optional `phoenix` extra.
- Receipt attributes `idemcore.receipt.present`, `idemcore.receipt.sha256`, `idemcore.receipt.verified`, `idemcore.receipt.key_id`, and `idemcore.receipt.reason` on failure.
- Evaluation / annotation score `idemcore_receipt_verified`: `1.0` when the receipt verified, `0.0` when it is missing, malformed, or tampered. The score is written as a span attribute and as an annotation record delivered to an optional annotation sink.
- Optional redacted canonical receipt payload as an `idemcore.receipt.payload` span event (`emit_receipt_payload=True`).
- `strict_receipts=True` fail-closed mode.
- Thread-safe `ReceiptLedger`, optional JSONL `receipt_log_path`, and offline Ed25519 + canonical SHA-256 `verify_receipt()`.

## Installation

```bash
pip install idemcore-phoenix

# Optional: OpenTelemetry SDK, OpenInference conventions, and Arize Phoenix OTel
pip install "idemcore-phoenix[phoenix]"
```

## Quickstart with Arize Phoenix

```python
from phoenix.otel import register

from idemcore_phoenix import IdemcorePhoenixClient

tracer_provider = register(project_name="idemcore")
tracer = tracer_provider.get_tracer("idemcore_phoenix")

client = IdemcorePhoenixClient(api_key="...", tracer=tracer)  # or set IDEMCORE_API_KEY
result = client.chat("Explain receipt verification in one sentence.")
print(result.content, result.receipt_verified, result.score_value)
```

Any OpenTelemetry `TracerProvider` works as well:

```python
from opentelemetry.sdk.trace import TracerProvider

provider = TracerProvider()
client = IdemcorePhoenixClient(tracer_provider=provider)
```

## Offline quickstart with `FallbackPhoenixTracer`

```python
from idemcore_phoenix import FallbackPhoenixTracer, IdemcorePhoenixClient

tracer = FallbackPhoenixTracer()
client = IdemcorePhoenixClient(tracer=tracer)

result = client.chat("Hello")
span = tracer.spans[0]
print(span.attributes["openinference.span.kind"])   # LLM
print(span.attributes["idemcore.receipt.verified"])
print(tracer.annotations)                           # evaluation records
```

Async usage:

```python
result = await client.achat([{"role": "user", "content": "Hello"}])
```

## `record_receipt_on_phoenix_span`

```python
from idemcore_phoenix import InMemoryAnnotationStore, record_receipt_on_phoenix_span

annotations = InMemoryAnnotationStore()
with tracer.start_as_current_span("verify") as span:
    record = record_receipt_on_phoenix_span(
        span,
        receipt,
        annotation_sink=annotations,
        emit_receipt_payload=True,
    )
print(record.valid, record.score)
```

When `span` is `None`, the current OpenTelemetry span is used. `annotation_sink` may be a callable, a list, or an object with `record_annotation`, `log_annotation`, `log_evaluation`, `append`, or `add`.

## Span attributes

| Attribute | Description |
| --- | --- |
| `openinference.span.kind` | `LLM` |
| `llm.provider` / `llm.system` | `idemcore` |
| `llm.model_name` | Model used for the call |
| `llm.invocation_parameters` | JSON with `temperature: 0.0` (plus `max_tokens` / `stop` when set) |
| `llm.token_count.prompt` / `.completion` / `.total` | Token usage from the response |
| `input.value` / `output.value` | Request messages and response text (`record_content=False` disables them) |
| `llm.input_messages.*` / `llm.output_messages.*` | Flattened OpenInference messages |
| `idemcore.receipt.present` | Whether the response carried a receipt |
| `idemcore.receipt.sha256` | Canonical SHA-256 digest of the receipt |
| `idemcore.receipt.verified` | Result of offline Ed25519 verification |
| `idemcore.receipt.key_id` | Signing key id |
| `idemcore.receipt.reason` | Failure reason (missing, malformed, or tampered receipt) |
| `idemcore_receipt_verified` | Evaluation score, `1.0` or `0.0` |

Span events:

- `idemcore.receipt.verification_failed` when the receipt is missing, malformed, or tampered.
- `idemcore.receipt.payload` (optional) with the redacted canonical receipt JSON, named `receipts/<sha256>.json`.

## Redacted receipt payload

The optional receipt payload keeps the canonical signed fields but omits the raw signature, the embedded public key, API keys, authorization values, and internal compute fields. The full signed receipt stays in the `ReceiptLedger` and the optional JSONL receipt log (for example `receipts.jsonl`) for offline verification.

## Strict mode

With `strict_receipts=True`, a missing, malformed, or tampered receipt is still recorded (failed attributes, failure event, and `0.0` score), the span is marked with an error status, and `IdemcoreReceiptError` is raised.

## Secrets

API keys and authorization headers are sent in the HTTP request and are never written to spans, span events, or annotation records.

## Supported Hosted Models

- `qwen3-30b-a3b-fp8` (default)
- `qwen3-coder-30b-a3b-fp8`
- `qwen3-vl-30b-a3b-fp8`

## Receipt verification keys

Receipt verification follows the Idemcore SDK. It accepts the `r1`, `r2` and `r6-draft` receipt formats and checks the Ed25519 signature over the `idemcore-receipt/r1` domain and the canonical receipt body. By default it trusts the bundled Idemcore production public keys. Pass `public_key` to trust your own key instead.

## License

Apache-2.0
