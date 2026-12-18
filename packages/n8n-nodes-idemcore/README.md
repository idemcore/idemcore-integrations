# @idemcore/n8n-nodes-idemcore

n8n community node for the [Idemcore](https://idemcore.net) API. Add chat-with-receipt, and offline receipt checks, to an n8n workflow.

Install guide: https://idemcore.net/integrations/n8n

## Install

In n8n, open Settings, Community nodes, and install `@idemcore/n8n-nodes-idemcore`.

Requires n8n 1.x and an Idemcore API key for the Chat operation. Verify Receipt runs offline and does not use the key.

```bash
npm i @idemcore/n8n-nodes-idemcore
```

## What it exposes

- Credential type `idemcoreApi`: API key + optional base URL.
- Operation **Chat**: calls `@idemcore/sdk` `chat()` and returns the answer text, `receipt_id`, and the signed receipt.
- Operation **Verify Receipt**: offline `verifyReceipt` (no API key, no model).

## Quickstart

1. Add an Idemcore credential with your API key (optional base URL).
2. Add an Idemcore node, choose Chat, set the model and message, and run it.
3. Add a second node, choose Verify Receipt, and pass the receipt from the previous node.

## Tests

```bash
npm install
npm test
```
