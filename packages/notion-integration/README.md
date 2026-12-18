# notion-integration

Script that stamps a Notion page with “AI content with verifiable receipt”
(receipt id, model, issued time, and a verify link). Uses the official Notion
API. **No real token is stored or required for tests.**

```
cp .env.example .env   # fill locally, never commit
node src/stamp.mjs      # not run in this work without a token
npm test
```

## What it exposes

- `receiptBlocks(info)` — Notion block payload for the badge.
- `stampNotionPage({ token, pageId, receiptId, shareId, model, issuedAt })` —
  `PATCH /v1/blocks/{pageId}/children`.

Verification is by the public share link (when provided) or by pointing the
reader at the open verifier / browser extension. This script does not embed a
signing key or send an Idemcore API key.
