# idemcore-mirascope

Mirascope-style call decorators and a structured-output wrapper for Idemcore
inference, with offline verification of signed Idemcore receipts.

- `@idemcore_call` and `@async_idemcore_call` turn a prompt function into a call
  that returns an `IdemcoreCallResponse`.
- `IdemcoreCallResponse` carries `content`, `parsed`, `receipt`,
  `verification`, `receipt_sha256`, `raw_response`, `metadata`, and the
  optional `redacted_receipt`.
- `IdemcoreMirascopeClient` (sync `chat` / `call`) and
  `AsyncIdemcoreMirascopeClient` (async `chat` / `achat` / `call`).
- Deterministic structured JSON extraction (raw JSON, fenced JSON, or JSON
  inside text) with validation for dataclasses, `TypedDict`, duck-typed
  Pydantic v2 style models (`model_validate`), JSON Schema dicts, and `dict`.
- Requests always use `temperature=0.0`.
- No required runtime dependencies beyond the Python standard library. HTTP
  uses `urllib.request`; async calls run it in `asyncio.to_thread`.

## Install

```bash
pip install idemcore-mirascope
pip install "idemcore-mirascope[verify]"   # optional: Ed25519 signature checks
```

Set your Idemcore API key in `IDEMCORE_API_KEY`, or pass `api_key=`.

## Quickstart

```python
from dataclasses import dataclass

from idemcore_mirascope import idemcore_call


@dataclass
class Book:
    title: str
    author: str


@idemcore_call(model="qwen3-30b-a3b-fp8", response_model=Book)
def recommend_book(genre: str) -> str:
    """You are a librarian."""
    return f"Recommend a {genre} book as JSON with title and author."


response = recommend_book("fantasy")
print(response.parsed)  # Book(title=..., author=...)
print(response.verified)  # True when the receipt signature checks out
print(response.receipt_sha256)  # canonical SHA-256 of the receipt
```

The decorated function can return a prompt string, a list of chat message
dicts, or a Messages-style object. Its docstring is used as the system prompt
unless `system=` is given. When `response_model` is set, a deterministic
instruction with the JSON schema is added to the system prompt (disable it with
`json_schema_prompt=False`).

## Async calls

```python
from idemcore_mirascope import async_idemcore_call


@async_idemcore_call(response_model={"type": "object", "required": ["title"]})
async def summarize(title: str) -> str:
    return f"Summarize {title} as a JSON object with a title field."


response = await summarize("Dune")
```

## Clients

```python
from idemcore_mirascope import AsyncIdemcoreMirascopeClient, IdemcoreMirascopeClient

client = IdemcoreMirascopeClient(strict_receipts=True, receipt_log_path="receipts.jsonl")
result = client.chat("Hello")
response = client.call('{"title": "Dune"}', response_model=dict)


@idemcore_call(client=client)
def ask(question: str) -> str:
    return question


async_client = AsyncIdemcoreMirascopeClient()
```

Pass `client=` to a decorator, or pass `client=` when calling the decorated
function. Without a client, the decorator creates one from its keyword
arguments (`api_key`, `base_url`, `transport`, `strict_receipts`,
`receipt_log_path`, `ledger`, `attach_redacted_receipt`).

## Receipts

Each response is checked offline: the canonical SHA-256 of the receipt is
recomputed with the standard library, and the Ed25519 signature is checked when
the optional `verify` extra (`cryptography`) is installed. With
`strict_receipts=True`, a missing, malformed, or invalid receipt raises
`IdemcoreReceiptError` and no response is returned.

`response.metadata` holds the redacted fields `idemcore.receipt.present`,
`idemcore.receipt.sha256`, `idemcore.receipt.verified`,
`idemcore.receipt.key_id`, and `idemcore.receipt.reason` on failure. With
`attach_redacted_receipt=True`, `response.redacted_receipt` maps
`receipts/<sha256>.json` to the canonical receipt with the raw signature,
embedded public key, credentials, and internal fields removed.

Receipts are kept in a thread-safe in-memory `ReceiptLedger`. Set
`receipt_log_path` to append each receipt as a JSON line. Invalid JSON or a
schema mismatch raises `IdemcoreStructuredOutputError`.

Offline verification of a stored receipt:

```python
from idemcore_mirascope import verify_receipt

result = verify_receipt(receipt, expected_sha256=receipt_sha256)
```

## Supported models

- `qwen3-30b-a3b-fp8` (default)
- `qwen3-coder-30b-a3b-fp8`
- `qwen3-vl-30b-a3b-fp8`

## Receipt verification keys

Receipt verification follows the Idemcore SDK. It accepts the `r1`, `r2` and `r6-draft` receipt formats and checks the Ed25519 signature over the `idemcore-receipt/r1` domain and the canonical receipt body. By default it trusts the bundled Idemcore production public keys. Pass `public_key` to trust your own key instead.

## License

Apache-2.0

