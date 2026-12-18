# Notion OAuth stamp worker

Minimal public-connection flow for stamping a Notion page with “AI content with verifiable receipt”.

The access token is held only in a short-lived encrypted HttpOnly cookie (about 15 minutes). It is not stored in a database and is not written to logs.

## Worker

- Name: `idemcore-notion-oauth`
- workers.dev URL: used for smoke tests (public unless Access is added)
- Production route: `api.idemcore.net/integrations/notion*`
- `api.idemcore.net` itself stays a Workers Custom Domain on `idemcore-api`. The more-specific route wins only under `/integrations/notion*`.

## Routes

- `GET /health` — liveness on the workers.dev URL; reports whether OAuth env vars are present (not their values). On the production host use `/integrations/notion/health`.
- `GET /integrations/notion/start` — signed `state`, then redirect to Notion’s authorize URL. This is the Installation URL for the Notion public connection.
- `GET /integrations/notion/callback` — checks `state`, exchanges the code server-side, sets the cookie, redirects to the stamp form.
- `GET /integrations/notion` — stamp form (no token in the page).
- `POST /integrations/notion/stamp` — reads the cookie, appends the badge, redirects with success or error.

## Secrets

Set secrets with Wrangler; do not put them in this repo:

```
npx wrangler secret put NOTION_CLIENT_ID
npx wrangler secret put NOTION_CLIENT_SECRET
npx wrangler secret put OAUTH_COOKIE_SECRET
npx wrangler secret put NOTION_REDIRECT_URI
```

`NOTION_REDIRECT_URI` must match the redirect URI on the Notion form character for character:

`https://api.idemcore.net/integrations/notion/callback`

## What the Notion public-connection form needs

- Connection name: Idemcore
- Type: Public (any workspace)
- Company / website: Idemcore, https://idemcore.net
- Privacy policy: https://idemcore.net/privacy
- Terms: https://idemcore.net/terms
- Support email: don.wick@idemcore.net (or the public support address you prefer)
- Logo: `packages/notion-integration/assets/icon-512.png`
- Capabilities: insert content (and read content if the form requires it to open the page picker)
- Redirect URI: `https://api.idemcore.net/integrations/notion/callback`
- Installation URL: `https://api.idemcore.net/integrations/notion/start`
- OAuth client id and secret: copy into Wrangler secrets, never into git

## Rollback

1. Delete Worker route id `9b3cb738aaf9493f8b694e86ac5cfdbd` (`api.idemcore.net/integrations/notion*` on zone `idemcore.net`, zone id `e927db6e21c028a6a39bbb0959a0329b`). Do not remove the `api.idemcore.net` Custom Domain on `idemcore-api` (domain id `b6a4521fe9576b292258571a5143023e16c30368`).
2. Confirm `https://api.idemcore.net/v1/health` still returns 200 from `idemcore-api` (current production version `b20668c1-a647-4bfb-8477-a7142594b54b`; previous `198e67e7-f87a-4529-a8c1-9c64b81648ef` if an API rollback is ever required).
3. Optionally delete or disable the `idemcore-notion-oauth` Worker after the route is gone. The workers.dev URL is `https://idemcore-notion-oauth.mateiam.workers.dev`.
