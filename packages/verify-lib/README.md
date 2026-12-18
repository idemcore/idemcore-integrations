# @idemcore/verify-lib

Helper used by the GitHub Action (`@idemcore/verify-action`) and the Chrome extension. It checks
Idemcore receipts, public token logs, and audit exports **offline**, using
`@idemcore/sdk` 0.3.1 `verifyReceipt` (and the public token-log helpers). It
never calls a model and never needs an API key.

Audit event-chain and signed daily-root checks are not part of the published
SDK; they follow the algorithm in the public `@idemcore/mcp` 0.1.0
`dist/audit.js` module (Apache-2.0).

## Token logs

`checkTokenLog(text, { chainDigest })` checks a format v1 public token log. With
the receipt's `chain_digest` it recomputes the SHA-256 chain from the log and
compares; without it only the structure is checked (`checked: "structure"`).
`checkReceipt(receipt, { logText })` runs the full L2 check.

Format v2 logs (`FORMAT idemcore-log/v2`) are reported as not checked here; use
the open verifier `idemcore-verify` 0.4.0 or later (`pip install idemcore-verify`).

## Changes

- 0.1.1: uses `@idemcore/sdk` 0.3.1; token logs are checked against the receipt
  `chain_digest`; format v2 logs point to `idemcore-verify`.


## Public share links

`parseReceiptLink` and `extractPublicShareLinks` understand the opt-in public
share format (once that endpoint is deployed):

- `rshare_` + 32 hex digits
- `https://api.idemcore.net/v1/public/receipts/rshare_…`
- `https://idemcore.net/r/rshare_…` (proposed site alias, rewritten to the API URL)

These lookups do not use an API key. Private `GET /v1/receipts/{id}` links still
require `receipts:read`; this library does not send a key, so callers should
fall back to pasted or checked-in JSON.
