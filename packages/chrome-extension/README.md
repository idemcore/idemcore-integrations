# Idemcore Receipt Check (Chrome extension)

Manifest V3 popup: paste a signed Idemcore receipt as JSON, or a receipt
link, and check it **offline in the browser** with `@idemcore/sdk` 0.3.0
`verifyReceipt` (bundled). The result shows valid/invalid, the model, the
signer key id, and the issue timestamp.

Licensed Apache-2.0. A Chrome Web Store submission is a separate, approved step and is not done from this package by default.

## What you can paste

- A receipt JSON object (r1 or r2), or a wrapper such as `{ "receipt": { ... } }`
- A receipt id `rcpt_` + 24 hex digits
- A public API URL from the SDK / MCP docs:
  - `https://api.idemcore.net/v1/receipts/{id}`
  - `https://api.idemcore.net/v1/receipts/{id}/log`

Fetching those API URLs is documented as requiring a `receipts:read` API key.
This extension **does not send a key**. If the fetch returns 401 or 403, it
asks you to paste the JSON instead. Host permissions are limited to
`api.idemcore.net` and `idemcore.net` (no `<all_urls>`).

By default the production public keys bundled in the SDK are used. For a test
or on-prem signing key, paste a JWK / JWKS under “Trusted keys”.

## Build a local zip

```bash
cd packages/chrome-extension
npm install
npm test
npm run zip
```

This writes an unpacked build to `dist/` and
`idemcore-receipt-check-0.1.0.zip` next to the package. Load `dist/` via
chrome://extensions → “Load unpacked”. Do not submit the zip to a store
without explicit approval.

## Tests

Unit tests cover the verify and link-parsing logic. They use the official
public vectors from `fixtures/public-idemcore-python/` (copied from the
public `idemcore-python` repository; ephemeral test key).


## Public share links

Paste a public share URL once that opt-in endpoint is deployed:

`https://api.idemcore.net/v1/public/receipts/rshare_…`

or the proposed site alias `https://idemcore.net/r/rshare_…`. The extension
fetches the signed receipt (and public token log) and checks it offline. It
never sends an API key. If the share is missing, expired, or revoked, paste the
receipt JSON instead. Private `/v1/receipts/{id}` links still need a key on the
server and will prompt you to paste JSON.
