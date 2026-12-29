# idemcore-opentelemetry

OpenTelemetry instrumentation for Idemcore inference. `idemcore-opentelemetry` wraps Idemcore chat completions in trace spans that carry the OpenTelemetry GenAI semantic convention attributes together with Idemcore signed-receipt attributes, and adds a span event whenever a receipt is missing, malformed, or fails offline verification.

- Sync and async calls through `httpx` to `https://api.idemcore.net/v1/chat/completions`.
- `temperature=0.0` is enforced on every request.
- Hosted models: `qwen3-30b-a3b-fp8` (default), `qwen3-coder-30b-a3b-fp8`, `qwen3-vl-30b-a3b-fp8`.
- Thread-safe `ReceiptLedger`, optional JSONL `receipt_log_path`, offline Ed25519 + canonical SHA-256 `verify_receipt()`.
- Works with `opentelemetry-api` / `opentelemetry-sdk`; without them a small built-in in-memory tracer keeps the same span API.

## Install

```bash
pip install idemcore-opentelemetry
pip install "idemcore-opentelemetry[opentelemetry]"   # with the OpenTelemetry API
pip install opentelemetry-sdk                          # optional, for exporting spans
```

Set your API key in `IDEMCORE_API_KEY` (or pass `api_key=`).

## Quickstart with the OpenTelemetry SDK

```python
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from idemcore_opentelemetry import instrument_idemcore

exporter = InMemorySpanExporter()
provider = TracerProvider()
provider.add_span_processor(SimpleSpanProcessor(exporter))

client = instrument_idemcore(tracer_provider=provider)  # reads IDEMCORE_API_KEY
result = client.chat("Explain idempotency in one sentence.")
print(result.content, result.receipt_verified)

for span in exporter.get_finished_spans():
    print(span.name, dict(span.attributes))
```

To export to an OpenTelemetry Collector or another backend, register an OTLP exporter on the provider instead:

```python
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.trace.export import BatchSpanProcessor

provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
```

Async usage:

```python
result = await client.achat([{"role": "user", "content": "Hello"}])
```

Without the OpenTelemetry extra, `IdemcoreTracedClient()` uses the built-in `FallbackTracer`, whose finished spans are available as `client.tracer.spans`.

## Receipt verification

Each response receipt is verified offline with Ed25519 over the canonical JSON payload (sorted keys, compact separators, signature fields excluded) and its SHA-256 digest.

```python
from idemcore_opentelemetry import verify_receipt

check = verify_receipt(result.receipt, expected_sha256=result.receipt_sha256)
print(check.valid, check.reason, check.key_id)
```

- `verify_receipts=True` (default): records `idemcore.receipt.verified` and adds an `idemcore.receipt.verification_failed` span event when the receipt is missing, malformed, or tampered.
- `strict_receipts=True`: additionally sets the span status to error and raises `IdemcoreReceiptError`.
- `public_key=`: use your own Ed25519 public key instead of the bundled Idemcore production keys.
- `receipt_log_path="receipts.jsonl"`: append one JSON line per call with the receipt and its verification outcome.

```python
from idemcore_opentelemetry import IdemcoreTracedClient

client = IdemcoreTracedClient(strict_receipts=True, receipt_log_path="receipts.jsonl")
```

Record a receipt on any span by hand:

```python
from idemcore_opentelemetry import record_receipt_on_span

record_receipt_on_span(span, receipt)  # span=None uses the current OpenTelemetry span
```

## Span attributes

| Attribute | Meaning |
| --- | --- |
| `gen_ai.system` | Always `idemcore` |
| `gen_ai.operation.name` | `chat` |
| `gen_ai.request.model` | Requested model |
| `gen_ai.request.temperature` | Always `0.0` |
| `gen_ai.request.max_tokens` | Max tokens, when set |
| `gen_ai.response.id` | Response id |
| `gen_ai.response.model` | Model reported by the response |
| `gen_ai.response.finish_reasons` | Finish reasons of the choices |
| `gen_ai.usage.input_tokens` | Prompt tokens |
| `gen_ai.usage.output_tokens` | Completion tokens |
| `server.address` | API host name |
| `error.type` | HTTP status or exception type on failure |
| `idemcore.receipt.present` | Whether the response carried a receipt |
| `idemcore.receipt.sha256` | Canonical SHA-256 digest of the receipt |
| `idemcore.receipt.verified` | Offline verification result |
| `idemcore.receipt.key_id` | Receipt signing key id, when present |

Span event `idemcore.receipt.verification_failed` carries `idemcore.receipt.reason` (for example `missing_receipt`, `invalid_signature`, `sha256_mismatch`).

API keys, authorization headers, receipt signatures, public keys, and internal compute fields are never written to spans or events.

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
