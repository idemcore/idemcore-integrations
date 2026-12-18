# Marketplace listing copy — Idemcore Receipt Stamp

Public-facing fields are in the sections below. The submitter notes are not part of the store listing.

## Submitter notes

- Application name: Idemcore Receipt Stamp (must match the OAuth consent screen)
- Trader status: Trader (chosen by Don Wick)
- Language: English
- Category: Productivity (or the closest Productivity / Business tools option)
- Pricing: Free of charge (confirm before submit)
- Privacy policy: https://idemcore.net/privacy
- Terms of service: https://idemcore.net/terms
- Support: https://idemcore.net/docs
- Optional setup / help: https://idemcore.net/docs
- Developer website: https://idemcore.net
- Application website: https://idemcore.net
- App integration: Google Workspace add-on
- Deployment ID (version 1): recorded in the private run notes.
- Project number: recorded in the private run notes.
- Icons: `icon-32.png` (32×32), `icon-128.png` (128×128). Resize `icon-128.png` or the source 512 mark if 48×48 or 96×96 are requested.
- Card banner: `card-banner.png` (220×140, #111111)
- Screenshot: `screenshot-01-overview.png` (1280×800, square corners, no padding). It shows a successful stamp in Google Docs. The API key field is empty; only the placeholder is visible. The receipt id and public share id in the shot are from a public share used in the test.

## Short description

141 characters (limit 200).

```
Stamp a Google Doc with a verifiable AI-content receipt. Look up a receipt or public share on Idemcore and append a badge with a verify link.
```

## Detailed description

1214 characters (limit 16,000).

```
Idemcore Receipt Stamp adds a verifiable AI-content badge to the Google Doc you have open.

Paste a public share id (rshare_…) or a receipt id (rcpt_…). The add-on looks up the receipt on the Idemcore API and writes a short stamp at the end of the document: the receipt id, the model, the issued time, and a public verify link when one is available.

Public share links can be looked up without an API key. To look up a private receipt, save your Idemcore API key in the add-on. The key is stored only for your account on this add-on. It is never written into the document and is never shown again after you save it. When a key is present, the add-on also runs an API check on the receipt.

The stamp is a badge in the document so readers can follow the verify link, or check the receipt with the Idemcore browser extension or the open verifier.

How to use it

1. Open the add-on from the side panel in Google Docs.
2. Optionally save your Idemcore API key.
3. Enter a receipt id or a public share id.
4. Choose Look up to preview the receipt, then Stamp in this document.

Documentation, terms of service, and the privacy policy:

https://idemcore.net/docs
https://idemcore.net/terms
https://idemcore.net/privacy
```
