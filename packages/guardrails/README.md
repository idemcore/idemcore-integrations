# idemcore-guardrails

Guardrails AI structured-validation wrapper for [Idemcore](https://idemcore.net) deterministic inference with offline Ed25519 signed receipt verification.

## Features

- **Sync and async clients**: `IdemcoreGuardrailsClient` provides sync `chat()`, `run_guard()`, and `validate()`. `AsyncIdemcoreGuardrailsClient` provides async `chat()` / `achat()` and async `run_guard()`.
- **Guardrails AI LLM adapters**: `make_guardrails_llm()` and `make_async_guardrails_llm()` return callable LLM adapters for the Guardrails custom LLM pattern `Guard(...)(llm_api=...)`. The adapters accept the Guardrails call signature `(messages=..., prompt=..., instructions=..., msg_history=..., **kwargs)` and return the model output as a string. They support prompt-based and messages-based Guardrails calls.
- **Verified guard results**: `VerifiedGuardResult` returns the validated output, the raw LLM output and guard outcome, and the receipt proof (`receipt`, `verification`, `receipts` for reask attempts, `receipt_sha256`, `verified`, `key_id`, `metadata`, and the optional redacted payload).
- **Standard-library transport**: HTTP uses `urllib.request` for sync calls and `asyncio.to_thread` for async calls. Custom transport callables can be injected for tests. No third-party HTTP library is required.
- **Zero required runtime dependencies**: the package runs on the Python standard library. Ed25519 signature verification uses the optional `cryptography` extra. `guardrails-ai` is an optional extra; the adapters are duck-typed and do not import it.
- **Deterministic decoding**: `temperature=0.0` is enforced. A non-zero `temperature` passed to `chat()` is rejected, and a `temperature` passed by Guardrails to an adapter is overridden to `0.0`.
- **Receipt audit metadata**: records `idemcore.receipt.present`, `idemcore.receipt.sha256`, `idemcore.receipt.verified`, and `idemcore.receipt.key_id` (plus `idemcore.receipt.reason` on failure) in the guard history and audit log.
- **Strict mode**: `strict_receipts=True` records the failed audit metadata, then raises `IdemcoreReceiptError` (fail-closed).
- **Redacted payload**: optionally includes the redacted canonical receipt as `receipts/<sha256>.json`.
- **Offline verification**: thread-safe `ReceiptLedger`, optional JSONL `receipt_log_path` (for example `receipts.jsonl`), and `verify_receipt()` (Ed25519 signature plus canonical SHA-256).
- **No secret leakage**: `IDEMCORE_API_KEY` is sent in the request authorization header and never written to guard history, audit logs, metadata, outputs, or redacted receipts. Raw signatures, embedded public keys, authorization values, and internal compute fields are stripped from recorded data.

## Installation

```bash
pip install idemcore-guardrails
pip install "idemcore-guardrails[verify]"  # adds cryptography for Ed25519 signature checks
pip install "idemcore-guardrails[guardrails]"  # adds guardrails-ai
```

The `verify` and `crypto` extras both install `cryptography>=42.0`. Without the extra, `verify_receipt()` still computes and checks the canonical SHA-256 with the standard library; when a signature check is requested it returns `valid=False` with the reason `signature_verification_unavailable`.

## Quickstart: Guardrails AI with `make_guardrails_llm()`

```python
from guardrails import Guard
from idemcore_guardrails import make_guardrails_llm

llm = make_guardrails_llm(
    api_key="...",  # or set IDEMCORE_API_KEY
    strict_receipts=True,
    attach_receipts=True,
)

guard = Guard()
outcome = guard(
    llm_api=llm,
    prompt="Return a JSON object with the keys name and age.",
)

print(outcome.validated_output)
print(llm.last_receipt)  # receipt of the most recent LLM call
print(llm.client.ledger.receipts)
```

Use `IdemcoreGuardrailsClient.run_guard()` to get the validated output and the verified receipt proof together:

```python
from guardrails import Guard
from idemcore_guardrails import GuardAuditLog, IdemcoreGuardrailsClient

audit = GuardAuditLog()
guard = Guard()

with IdemcoreGuardrailsClient(strict_receipts=True, audit_log=audit) as client:
    result = client.run_guard(guard, prompt="Return JSON with name and age.")
    print(result.validated_output, result.verified, result.receipt_sha256, result.key_id)
    print(result.metadata)  # idemcore.receipt.* fields

for entry in audit.entries:
    print(entry["metadata"])
```

`run_guard()` calls `guard(llm_api=<adapter>, prompt=..., messages=...)`, records every LLM call (including reasks) in the client's `ReceiptLedger`, and attaches redacted receipt metadata to the guard history and the audit log. `validate()` is an alias of `run_guard()`.

## Async quickstart

```python
import asyncio
from idemcore_guardrails import AsyncIdemcoreGuardrailsClient, make_async_guardrails_llm


async def main(async_guard) -> None:
    async with AsyncIdemcoreGuardrailsClient(strict_receipts=True) as client:
        llm = make_async_guardrails_llm(client)
        outcome = await async_guard(llm_api=llm, prompt="Return JSON.")
        result = await client.run_guard(async_guard, prompt="Return JSON.")
        print(result.validated_output, result.verified)
        chat = await client.achat("hello")
        print(chat.content, chat.receipt_verified)


asyncio.run(main(async_guard))  # async_guard: a Guardrails AsyncGuard
```

## Offline tests with `FallbackGuard`

```python
from idemcore_guardrails import FallbackGuard, IdemcoreGuardrailsClient

guard = FallbackGuard(validator=lambda raw: raw.strip())
client = IdemcoreGuardrailsClient(transport=my_transport)
result = client.run_guard(guard, prompt="hello")
```

`FallbackGuard` and `GuardAuditLog` keep guard calls and audit entries in memory, so unit tests run without `guardrails-ai` and without network access.

## Audit fields

| Field | Description |
| --- | --- |
| `idemcore.receipt.present` | Boolean indicating whether a receipt was returned |
| `idemcore.receipt.sha256` | Canonical SHA-256 hex digest of the receipt payload |
| `idemcore.receipt.verified` | Boolean Ed25519 + SHA-256 verification status |
| `idemcore.receipt.key_id` | Signing key identifier from the receipt |
| `idemcore.receipt.reason` | Failure reason when verification fails |
| `receipts/<sha256>.json` | Optional redacted canonical receipt payload |

The optional payload stores the canonical receipt payload with the raw signature, the embedded public key, API keys, authorization values, and internal compute fields removed. The raw signature and embedded public key are kept in the in-memory `ReceiptLedger` and the optional JSONL receipt log for offline verification.

## Supported hosted models

- `qwen3-30b-a3b-fp8` (default)
- `qwen3-coder-30b-a3b-fp8`
- `qwen3-vl-30b-a3b-fp8`

## Receipt verification keys

Receipt verification follows the Idemcore SDK. It accepts the `r1`, `r2` and `r6-draft` receipt formats and checks the Ed25519 signature over the `idemcore-receipt/r1` domain and the canonical receipt body. By default it trusts the bundled Idemcore production public keys. Pass `public_key` to trust your own key instead.

## License

Apache-2.0. See [LICENSE](LICENSE).
