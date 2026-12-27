# Changelog

## 0.2.0 (2026-12-18)

- Upgraded to `idemcore>=0.5.0,<0.6` and Python `>=3.10`.
- Added package `LICENSE` (Apache-2.0) and neutral org author metadata.
- Set default `base_url` to `https://api.idemcore.net/v1` and exported
  `DEFAULT_BASE_URL` and `LIVE_MODELS` (`qwen3-30b-a3b-fp8`,
  `qwen3-coder-30b-a3b-fp8`, `qwen3-vl-30b-a3b-fp8`).
- Exposed `response_metadata["idemcore_receipt"]` alongside `receipt` and
  `receipt_id`, and added `verify_receipts=True` option on `ChatIdemcore`.
- Added mocked HTTP transport unit tests for `https://api.idemcore.net/v1`
  across all three live models with Ed25519 receipt verification.

## 0.1.4 (2026-11-20)

- Dropped required `idemcore-verify` dependency; added optional `[verify]` extra.

## 0.1.3 (2026-11-19)

- Added OpenAI-format tool calling (`bind_tools`, `tool_choice`, streaming
  `tool_call_chunks`) with offline-verifiable receipts.
