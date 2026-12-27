# gdocs-addon

Google Docs Workspace add-on (Apps Script / CardService / clasp), licensed Apache-2.0.

The add-on can ask Idemcore to write into the open Google Doc, then stamps the
answer with an "AI content with verifiable receipt" badge. It can also look up
an existing receipt on `https://api.idemcore.net` and stamp the document with
the receipt id, model, issued time, and a public verify link
(`https://idemcore.net/r/rshare_…`) when one is available.

Asking Idemcore requires a saved API key (`chat` and `receipts:read`). Console keys start with `idc_live_`; legacy `ick_` keys still work. New
accounts can create a key in the [console](https://console.idemcore.net/); they
get $2 of trial credit, no card needed. Generation uses `privacy=hash_only`
and creates a public share without plaintext. The default model is
`qwen3-30b-a3b-fp8`, with a short model picker and a timeout warning for
larger models (Workspace add-on actions are limited to 30 seconds). The retired
`qwen2.5-7b-instruct-q4` id is no longer offered; if an open card still sends
it, the add-on uses `qwen3-30b-a3b-fp8` and says so. On a cold-start
`503 warming_up` the add-on retries once (pause capped at 5 s) only when the
retry still fits inside the 30-second limit; otherwise it shows "The model is
warming up…" so the user can try again in about a minute.

The user's Idemcore API key is stored with `PropertiesService.getUserProperties`
only. It is never hardcoded, never written into the document, and never shown
again after it is saved. Public share ids (`rshare_…`) can be looked up without
a key. Private receipt ids (`rcpt_…`) need a saved key (`receipts:read`). When a
key is present, the add-on also calls `POST /v1/receipts/verify`.

```
cd packages/gdocs-addon
npm test
```

The Apps Script project is created with clasp. Copy `.clasp.json.example` to `.clasp.json`
and fill in your Apps Script project id. `.clasp.json` is git-ignored and must not be committed.
Do not commit `.clasprc.json`.

## Test the add-on in a Google Doc

These steps are done in the browser, signed in as the same account that owns
the script (the script owner account):

1. From this package, `npx clasp push` updates the script **HEAD** only. Do
   not run `clasp deploy` or `clasp redeploy` unless you intend to version the
   published Marketplace deployment (do not do that without an explicit OK).
2. Open the Apps Script editor for this project.
3. Deploy > Test deployments > Install (Google Docs / Workspace add-on). This
   uses HEAD, not the published Marketplace version.
4. Open a Google Doc. Open the add-on from the right-hand sidebar. If you also
   have the Marketplace install, use the test / developer install, not the
   store listing.
5. Save an Idemcore API key (`idc_live_…` from the console, or a legacy `ick_…`
   key). Type a short prompt in Ask Idemcore, choose **Ask and insert**, and
   confirm the answer and stamp appear at the cursor (or at the end). You can
   also paste a public share id, look up a receipt, and stamp the document as
   before.

Do not submit or update the Marketplace listing from this package by default.

## After a private test, before a store listing

These are also browser steps, and they are not done automatically:

- The live privacy policy must be updated before a public ship (see the draft
  in `docs/privacy-docs-addon-section-8-draft-20261126.md` in this repo).
- To reach existing Marketplace users, create a **new version of the existing
  deployment** (same deployment ID). Do not create a new deployment ID.
- Do not change Marketplace App Details (name or descriptions) unless that
  listing update is explicitly approved. Those fields trigger a store review.
- Do not submit the public listing, or version the published deployment, until
  that step is explicitly approved.
