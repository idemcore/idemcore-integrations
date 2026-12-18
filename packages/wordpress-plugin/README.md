# wordpress-plugin (Idemcore Receipt Stamp)

WordPress plugin that stamps a post with “AI content with verifiable receipt”
via a shortcode and a Gutenberg block. Licensed GPL-2.0-or-later. A WordPress.org
submission is a separate, approved step and is not done from this package by default.

The WordPress.org-style `readme.txt` ships with the plugin. This `README.md` is
for the local monorepo.

## What it exposes

- Shortcode: `[idemcore_receipt id="rcpt_…" share="rshare_…" model="…" issued="…"]`
- Block: `idemcore/receipt-badge` (same fields).
- The badge shows the receipt id, model, timestamp, and a **Verify receipt**
  link. A `share` value of `rshare_` + 32 hexadecimal digits becomes
  `https://api.idemcore.net/v1/public/receipts/rshare_…`.

The plugin does not ship an API key and does not run a model. Cryptographic
verification happens when the reader opens the public share or uses the
browser extension / open verifier.

```
cd packages/wordpress-plugin
npm test
```
