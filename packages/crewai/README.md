# idemcore-crewai

CrewAI `BaseLLM` wrapper for the [Idemcore](https://idemcore.net) OpenAI-compatible `/v1/chat/completions` API, with a thread-safe `ReceiptLedger` and offline Ed25519 receipt verification.

## Features

- Drop-in `crewai.BaseLLM` subclass (`IdemcoreLLM`) supporting synchronous `call()` and asynchronous `acall()`.
- Enforces `temperature=0.0` on every request.
- Supports live Idemcore models:
  - `qwen3-30b-a3b-fp8` (default)
  - `qwen3-coder-30b-a3b-fp8`
  - `qwen3-vl-30b-a3b-fp8`
- Server-Sent Events (SSE) streaming (`stream=True`), tool/function calling, stop sequences, and Pydantic `response_model` structured outputs.
- Thread-safe `ReceiptLedger` capturing signed Idemcore receipts across every CrewAI turn (`llm.last_receipt`, `llm.receipts`, `llm.receipt_entries`).
- Offline Ed25519 signature and canonical SHA-256 verification via `verify_receipt()`.

## Installation

```bash
pip install idemcore-crewai
```

## Quickstart

```python
import os
from crewai import Agent
from idemcore_crewai import IdemcoreLLM, verify_receipt

llm = IdemcoreLLM(
    model="qwen3-30b-a3b-fp8",
    api_key=os.environ["IDEMCORE_API_KEY"],
)

agent = Agent(
    role="Compliance Analyst",
    goal="Summarize regulatory filings with verifiable outputs.",
    backstory="Reviews public filings and records signed receipts.",
    llm=llm,
)

reply = llm.call("Summarize the key reporting deadline in one sentence.")
print(reply)

receipt = llm.last_receipt
print("Captured receipts:", len(llm.receipts))

# Verify the signed receipt offline with Idemcore's Ed25519 public key
check = verify_receipt(llm, public_key=os.environ["IDEMCORE_PUBLIC_KEY"])
assert check.ok, check.errors
```

## Configuration

| Parameter | Default | Description |
| --- | --- | --- |
| `model` | `"qwen3-30b-a3b-fp8"` | Idemcore model ID (`qwen3-30b-a3b-fp8`, `qwen3-coder-30b-a3b-fp8`, `qwen3-vl-30b-a3b-fp8`). |
| `api_key` | `$IDEMCORE_API_KEY` | Bearer token for `https://api.idemcore.net/v1`. |
| `base_url` | `"https://api.idemcore.net/v1"` | Base URL of the OpenAI-compatible Idemcore API. |
| `temperature` | `0.0` | Must be `0.0`. Passing a non-zero value raises `ValueError`. |
| `stream` | `None` | Set `True` to stream chat completion chunks over SSE while still recording receipts. |
| `timeout` | `60.0` | HTTP request timeout in seconds. |
| `receipt_ledger` | `ReceiptLedger()` | Optional shared thread-safe ledger across multiple `IdemcoreLLM` instances. |

## Receipt Verification

Every completed turn is appended to `llm.receipt_ledger`. You can inspect `llm.last_receipt`, `llm.last_receipt_entry`, `llm.receipts`, or `llm.receipt_entries`, and verify any receipt offline:

```python
from idemcore_crewai import verify_receipt

result = verify_receipt(
    llm.last_receipt,
    public_key=ed25519_public_key_hex_or_pem_or_jwk,
    expected_sha256=llm.last_receipt_entry.receipt_sha256,
)
print(result.ok, result.receipt_id, result.receipt_sha256)
```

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
