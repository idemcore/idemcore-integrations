# Idemcore API sandbox Worker

Stateless Cloudflare Worker that serves a **non-production mock** of the
OpenAI-compatible Idemcore API at `https://sandbox.idemcore.net/v1`.

This package is a draft. The hostname is **planned / not yet live**. Do not
advertise `https://sandbox.idemcore.net/v1` in external pull requests or issues
until the owner deploys it and a smoke test passes.

The Worker:

- returns deterministic mock chat completions (no model run, no GPU cost)
- keeps no database and no production credentials
- does not log request bodies or `Authorization` headers
- signs mock receipts at runtime with a Worker secret (`SANDBOX_SIGNING_KEY_JWK`)

Live inference smoke tests still use a manual maintainer key requested from
**dev@idemcore.net**. Issuing any live `ictk_` key needs owner approval. See
[`docs/upstream-integration-kit/maintainer-sandbox-api-key.md`](../../docs/upstream-integration-kit/maintainer-sandbox-api-key.md).

## Endpoints

| Method | Path | Result |
| --- | --- | --- |
| `GET` | `/` or `/health` | JSON info: this is the non-production mock sandbox |
| `GET` | `/v1/models` | OpenAI list of `qwen3.8-27b-idna` and `qwen3.6-35b-a3b-idna` |
| `POST` | `/v1/chat/completions` | Deterministic mock completion |
| `GET` | `/v1/sandbox/public-key` | Non-production test signing public key |
| `GET` | `/.well-known/sandbox-jwks.json` | Same public key as a JWKS document |

Every response, including errors and CORS preflight, carries:

- `X-Idemcore-Sandbox: true`
- `X-Idemcore-Notice: mock-response-not-live-inference`
- `Cache-Control: no-store`

CORS is permissive for browser connectors. Preflight allows `Authorization`,
`Content-Type`, and `X-Sandbox-Scenario`. Exposed headers include
`Idemcore-Receipt-Id`, `X-Idemcore-Sandbox`, `X-Idemcore-Notice`, and
`Retry-After`.

## Auth

Missing `Authorization` is accepted. Placeholder tokens such as
`Bearer idemcore_sandbox_demo` are accepted.

Any credential whose token starts with `ictk_` (with or without `Bearer `,
case-insensitive) is rejected with **HTTP 400**. Do not send a live maintainer
key to this sandbox.

## `X-Sandbox-Scenario`

On `POST /v1/chat/completions`:

| Value | Response |
| --- | --- |
| omitted or `ok` | `200` with mock completion, signed receipt, and `Idemcore-Receipt-Id` |
| `no_receipt` | `200` without `idemcore.receipt` or `Idemcore-Receipt-Id` |
| `unauthorized` | `401` JSON error |
| `rate_limit` | `429` JSON error and `Retry-After` |
| `warming_up` | `503` JSON error with `code: "warming_up"` and `Retry-After` |
| any other value | `400` JSON error |

Request bodies larger than 16 KB are rejected with **HTTP 413**. The Worker
checks both `Content-Length` and the actual byte length.

## Receipt format and `key_id`

Mock receipts use the public **r2** closed field set from
`draft-wick-ai-inference-receipt-01` and the public Idemcore SDKs. The kit
fixture [`mock-chat-completion.example.json`](../../docs/upstream-integration-kit/fixtures/mock-chat-completion.example.json)
is also r2 (placeholder, unsigned). Current production chat receipts may use
`r6-draft`; this sandbox stays on r2 so offline L1 checks match the fixture
and the r2 vectors in this repository.

The signature is Ed25519 over:

```text
"idemcore-receipt/r1\n" || canonical_json(receipt without "signature")
```

`key_id` is **not** the label `idemcore-sandbox-test-v1`. Public verifiers
require:

```text
ed25519:<first 16 hex characters of SHA-256(raw 32-byte public key)>
```

The JWKS documents carry the non-production label **outside** the receipt:

```json
{
  "sandbox": true,
  "production": false,
  "description": "idemcore-sandbox-test-v1"
}
```

The published JWK includes `kty`, `crv`, `x`, and `kid` only. Private
parameter `d` is never returned.

These receipts are mock wiring artefacts. Hash fields are deterministic
placeholders. An L1 signature check against the sandbox public key can pass.
They are not evidence of a live model run, and they will not match the
production keys bundled in the SDKs. Pass the sandbox JWKS when verifying.

## Local checks

```bash
cd packages/sandbox-worker
npm install
npm test
npm run typecheck
```

Unit tests generate an ephemeral Ed25519 key inside the test process. They do
not use a committed private key.

## Generate a signing key (owner / deploy)

Generate a fresh non-production key locally. Do not commit the output.

```bash
cd packages/sandbox-worker
node scripts/generate-sandbox-key.mjs > /tmp/sandbox-signing.jwk
npx wrangler secret put SANDBOX_SIGNING_KEY_JWK < /tmp/sandbox-signing.jwk
rm /tmp/sandbox-signing.jwk
```

`wrangler.toml` does not contain an account id. Set `CLOUDFLARE_ACCOUNT_ID` in
the deploy environment if Wrangler needs it.

This repository change does **not** deploy the Worker.

## Deploy checklist (owner)

1. Confirm `sandbox.idemcore.net` is free on zone `idemcore.net` (no conflicting CNAME).
2. Export `CLOUDFLARE_ACCOUNT_ID` for the account that owns the zone. Do not commit it.
3. Generate a fresh Ed25519 JWK and store it with `wrangler secret put SANDBOX_SIGNING_KEY_JWK`.
4. From `packages/sandbox-worker`, run `npx wrangler deploy`.
5. Add the recommended Cloudflare rate-limit rule below.
6. Run the smoke test. Only after it passes, update the integration-kit docs from
   "planned / not yet live" to live.

## Recommended edge rate limit

The Worker itself does not claim an in-memory rate limit. After deploy, add a
Cloudflare WAF rate-limiting rule on zone `idemcore.net`:

- Hostname equals `sandbox.idemcore.net`
- Characteristic: IP
- When rate exceeds **30 requests per 1 minute**
- Action: Block (HTTP 429)

Dashboard path: Security rules → Create rule → Rate limiting rules.
See [Cloudflare rate limiting rules](https://developers.cloudflare.com/waf/rate-limiting-rules/).

Free-plan zones may only expose a subset of rate-limit fields; if hostname
matching is unavailable, match path `/` on the sandbox hostname after the
Custom Domain is attached, or use the dashboard fields the plan allows.

## Smoke test (after deploy)

```bash
BASE=https://sandbox.idemcore.net

curl -sS "$BASE/health"
curl -sS "$BASE/v1/models"
curl -sS "$BASE/.well-known/sandbox-jwks.json"

curl -sS -D - "$BASE/v1/chat/completions" \
  -H "Authorization: Bearer idemcore_sandbox_demo" \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen3.8-27b-idna","messages":[{"role":"user","content":"Name the three primary colours."}]}' \
  -o /tmp/sandbox-ok.json

curl -sS -D - "$BASE/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -H "X-Sandbox-Scenario: no_receipt" \
  -d '{"model":"qwen3.8-27b-idna","messages":[{"role":"user","content":"ping"}]}'

curl -sS -o /dev/null -w "%{http_code}\n" "$BASE/v1/chat/completions" \
  -H "Content-Type: application/json" -H "X-Sandbox-Scenario: unauthorized" \
  -d '{"messages":[{"role":"user","content":"ping"}]}'

curl -sS -D - "$BASE/v1/chat/completions" \
  -H "Content-Type: application/json" -H "X-Sandbox-Scenario: rate_limit" \
  -d '{"messages":[{"role":"user","content":"ping"}]}'

curl -sS -D - "$BASE/v1/chat/completions" \
  -H "Content-Type: application/json" -H "X-Sandbox-Scenario: warming_up" \
  -d '{"messages":[{"role":"user","content":"ping"}]}'

curl -sS -o /dev/null -w "%{http_code}\n" "$BASE/v1/chat/completions" \
  -H "Authorization: Bearer ictk_should_be_rejected" \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"ping"}]}'
```

Expect `200`, `200` without a receipt, `401`, `429`, `503`, and `400` for the
`ictk_` call. Confirm every response includes `X-Idemcore-Sandbox: true`.

Offline receipt check: save `.idemcore.receipt` from `/tmp/sandbox-ok.json`,
fetch `/.well-known/sandbox-jwks.json`, and verify the Ed25519 signature with
the sandbox public key (not the production keys bundled in the SDKs). Confirm
the JWKS body has no `"d"` member.

## Wrangler config

- Worker name: `idemcore-sandbox`
- Custom Domain: `sandbox.idemcore.net` (`custom_domain = true`)
- Account id: omitted; use env var `CLOUDFLARE_ACCOUNT_ID`
- Secret: `SANDBOX_SIGNING_KEY_JWK`
