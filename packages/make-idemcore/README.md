# make-idemcore

Make (Integromat) custom app *definition* for offline review. Make's scenario
builder is online; this JSON is the module list you would import or recreate
by hand. Installing this definition on a Make account is a separate, approved step and is not done from this package by default.

## What it exposes

Defined in `make-app.json`:

- Connection: API key (the host is always `https://api.idemcore.net`).
- **Create a chat completion** — `POST /v1/chat/completions`, returns the full API body plus the answer text. Model is a select loaded from `GET /v1/models`.
- **Verify a receipt** — `POST /v1/receipts/verify` (server-side; uses the connection key). Returns the API body. A fully offline check is not available inside Make; use the SDK, Action, or extension for that.
- **Get a public share** — `GET /v1/public/receipts/{share_id}`, no key. Returns the API body.
- **Make an API call** — universal module. Host is fixed to `https://api.idemcore.net`; the path must start with `/v1/`. Methods: GET or POST (the public API has no PUT, PATCH, or DELETE). Optional body, query string, and headers. Authorization comes from the connection via the Base.

```
cd packages/make-idemcore
npm test
```

## IML mappings (private custom app)

The definition above is installed as a Make custom app (`idemcore-77xrr4` on eu1). Authorization, error handling (`[{{statusCode}}] message`), and log sanitization live in the Base. All module inputs are mappable parameters.

- `buildMessages(prompt, messages)` sends a Prompt as `[{ role: "user", content }]`, or an optional Messages array when one is provided.
- Chat output returns the whole body and adds `text` from `choices[1].message.content` (Make arrays are 1-indexed). The receipt is `idemcore.receipt`; `issued_at` is parsed as a date.
- `unwrapReceipt()` accepts a receipt object, a JSON string, or a chat/share payload that contains a receipt.
- Verify a receipt and Get a public share return `{{body}}`. Receipt and verification-level fields are described as collections.
- `safeApiPath()` requires a path that starts with `/v1/` (and stays on the Idemcore API host). The universal module calls it as `{{safeApiPath(parameters.url)}}`.

## Listing assets

Logo files: `assets/icon-512.png` and `assets/icon-256.png` (square transparent PNG from the Idemcore site mark). Docs: https://idemcore.net/docs. Privacy: https://idemcore.net/privacy. Terms: https://idemcore.net/terms. These were also applied on the custom app via the Custom Apps API.
