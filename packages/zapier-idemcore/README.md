# zapier-idemcore

Zapier Platform CLI app, licensed Apache-2.0. A `zapier push` / platform submission is a separate, approved step and is not done from this package by default.

## What it exposes

- Custom auth: API key + optional base URL.
- Action **Chat With Receipt**: `@idemcore/sdk` `chat()`, returns text + signed receipt.
- Action **Verify Receipt**: offline `verifyReceipt` (the key is not used).

```
cd packages/zapier-idemcore
npm install
npm test
```

To upload later (only with an explicit later approval): `zapier login` then
`zapier push`. That is not part of this work.

## Models

The Chat With Receipt action defaults to `qwen3-30b-a3b-fp8`. The Model list offers the current commercial models: `qwen3-30b-a3b-fp8`, `qwen3-coder-30b-a3b-fp8`, `qwen3-vl-30b-a3b-fp8`, and `gpt-oss-120b`.

## Branding (Platform UI)

The CLI cannot upload a logo. In the Platform UI, open Branding and upload `assets/icon-512.png` (square transparent PNG; a 256×256 copy is also in `assets/`). Use primary color `#111111`. Preferred marketing description: "Idemcore is a verifiable AI chat service that returns a signed receipt for every answer so you can prove what the model said." Docs: https://idemcore.net/docs, privacy: https://idemcore.net/privacy, terms: https://idemcore.net/terms.
