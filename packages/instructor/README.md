# idemcore-instructor

`instructor` structured-output client for [Idemcore](https://idemcore.net) deterministic inference with signed verifiable receipts.

## Features

- Wraps `instructor` and the `openai` SDK (`OpenAI` / `AsyncOpenAI`) pointed at the Idemcore OpenAI-compatible API.
- Provides synchronous and asynchronous helpers: `from_idemcore()` returns an `IdemcoreInstructorClient`, and `async_from_idemcore()` returns an `AsyncIdemcoreInstructorClient`.
- Supports `create()` and `create_with_completion()` (also via `client.chat.completions`) with Pydantic `response_model` classes, `max_retries` validation retries, and configurable `instructor.Mode` (`Mode.TOOLS` by default, for example `Mode.JSON` or `Mode.MD_JSON`).
- Sends `temperature=0.0` on every `/chat/completions` request. The value is set on the call arguments and rewritten again in the HTTP transport, so validation retries and calls made through the wrapped clients also send `temperature=0.0`.
- Supports Idemcore hosted models:
  - `qwen3-30b-a3b-fp8` (default)
  - `qwen3-coder-30b-a3b-fp8`
  - `qwen3-vl-30b-a3b-fp8`
- Reads each raw HTTP response and records every signed Idemcore receipt, including receipts from validation retry attempts, in a thread-safe `ReceiptLedger` (`client.last_receipt`, `client.last_receipt_entry`, `client.receipts`, `client.receipt_entries`, `client.clear_receipts()`, `client.ledger`).
- Includes an offline Ed25519 + canonical SHA-256 `verify_receipt()` helper.

## Installation

```bash
pip install idemcore-instructor
```

## Quick start

Set your Idemcore API key:

```bash
export IDEMCORE_API_KEY=...
```

Extract a Pydantic model:

```python
from pydantic import BaseModel

from idemcore_instructor import from_idemcore, verify_receipt


class Person(BaseModel):
    name: str
    age: int


client = from_idemcore()
person = client.create(
    response_model=Person,
    messages=[{"role": "user", "content": "An is 31 years old."}],
    max_retries=2,
)
print(person)

entry = client.last_receipt_entry
if entry is not None:
    check = verify_receipt(entry.receipt, expected_sha256=entry.receipt_sha256)
    print("Receipt valid:", check.valid)
```

Async usage:

```python
import asyncio

from idemcore_instructor import async_from_idemcore


async def main() -> None:
    client = async_from_idemcore(model="qwen3-vl-30b-a3b-fp8")
    person, completion = await client.create_with_completion(
        response_model=Person,
        messages=[{"role": "user", "content": "An is 31 years old."}],
    )
    print(person, completion.usage)
    await client.close()


asyncio.run(main())
```

The base URL defaults to `https://api.idemcore.net/v1`. Override it with `base_url=...` or with the `IDEMCORE_BASE_URL` environment variable. A custom `httpx.Client` / `httpx.AsyncClient` (for example with `httpx.MockTransport`) can be passed as `http_client=...`.

## Receipts

Every response that carries a signed Idemcore receipt is appended to the client ledger, in the order the responses arrive:

```python
print(len(client.receipts))
for entry in client.receipt_entries:
    result = verify_receipt(
        entry.receipt,
        expected_sha256=entry.receipt_sha256,
    )
    print(result.valid, result.reason)
client.clear_receipts()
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
