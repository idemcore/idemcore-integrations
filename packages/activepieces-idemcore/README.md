# Idemcore piece for Activepieces

Use [Idemcore](https://idemcore.net) in Activepieces flows: get AI answers with a signed receipt for every response, and check that a receipt is genuine and unchanged.

## Actions

- **Create Chat Completion**: send a prompt (optional system prompt and OpenAI-style tools) and get the answer, any tool calls, and a signed receipt. Billed per token on your Idemcore account.
- **Verify Receipt**: check a receipt inside the flow. Needs no API key and is free.
- **Get Public Share**: fetch a receipt its owner shared publicly (`rshare_…`). Needs no API key.
- **Custom API Call**: call any `https://api.idemcore.net/v1/` endpoint with your connection.

## Connection

Sign in at https://idemcore.net, open the API keys page and create a key. Paste it into the **API Key** field.

## Install on a self-hosted Activepieces

Platform Admin → Setup → Pieces → **Install Piece** → choose **NPM Registry**, package name `@idemcore/piece-idemcore`, version `0.1.1`.

## Develop

```
npm install
npm test
```

License: MIT. Publisher: MATEIAM COMPANY LIMITED.
