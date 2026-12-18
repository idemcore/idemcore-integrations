# Idemcore verify (GitHub Action)

Offline checks of Idemcore receipts, public token logs, and audit exports
found in a repository. This action uses only `@idemcore/sdk` 0.3.1
`verifyReceipt` (and the SDK's public token-log helpers). Audit event-chain
and signed daily-root checks follow the public `@idemcore/mcp` 0.1.0
`audit.js` algorithm. **No API key is used. The closed engine is never
downloaded or run.**

Private. Do not publish this action to the GitHub Marketplace.

## Inputs

| Input | Default | Meaning |
|---|---|---|
| `path` | `**/*.{json,jsonl,ndjson,log}` | Glob (or comma-separated globs) relative to the workspace |
| `keys` | (bundled production keys) | Path to a JWK, JWK array, or JWKS file |
| `fail_on_error` | `true` | Fail the step when any check fails |
| `require_files` | `true` | Fail when the glob matches no checkable files |

## Outputs

`passed`, `failed`, `checked`. A Markdown table is written to the job summary.

The step exits with a non-zero status when `failed > 0` (and `fail_on_error`
is true), or when no checkable files were found and `require_files` is true.

## Example workflow

See `examples/verify-receipts.yml`. From a checkout of this monorepo:

```yaml
- uses: ./packages/verify-action
  with:
    path: "receipts/**/*.{json,jsonl,ndjson,log}"
```

To check the official public SDK test vectors in this repo (ephemeral test
key, not the production key):

```yaml
- uses: ./packages/verify-action
  with:
    path: "fixtures/public-idemcore-python/*.json"
    keys: "fixtures/public-idemcore-python/keys.json"
```

`keys.json` is not shipped; build it from `vectors.json` (`{ "keys": [ ... ] }`)
or point `keys` at any JWKS you trust.

## Recognised files

- A signed receipt JSON (r1 or r2), or a wrapper with a `receipt` field
- A file with several receipts (`receipts` array or object)
- An audit export JSON (`events`, `roots`, optional `receipts`) as described
  by `idemcore_verify_audit` / `POST /v1/audit/export`
- JSONL / NDJSON with one of the objects above per line
- A public format v1 token log (position lines plus an `ALL` line). On its own
  only its structure is checked; a receipt wrapper with `log_text` gets the full
  `chain_digest` check. Format v2 logs (`FORMAT idemcore-log/v2`) fail with a
  note to use the open verifier `idemcore-verify` 0.4.0 or later.

JSON files that are not any of the above are skipped, so a broad default
glob will not fail on ordinary package manifests.

## Local run

```bash
cd packages/verify-action && npm install && npm test
GITHUB_WORKSPACE=/path/to/repo INPUT_PATH='fixtures/**/*.json' \
  INPUT_KEYS='path/to/jwks.json' node src/main.js
```

## Tests

Unit tests use the official public vectors from
`fixtures/public-idemcore-python/` (copied from the public `idemcore-python`
repository). They are marked as test vectors; the signing key is ephemeral.


## Public share links

If a matched file is a public share URL (or a small JSON wrapper with
`share_url` / `share_id`) the Action fetches `GET /v1/public/receipts/{share_id}`
and checks the signed receipt offline. No API key is sent. A 404 is a failed
check. Private `/v1/receipts/{id}` links are not fetched; store the receipt JSON
in the repository instead.

## Changes

- 0.1.1: uses `@idemcore/sdk` 0.3.1 and `@idemcore/verify-lib` 0.1.1 from npm
  (0.1.0 pointed at a local path); format v2 logs point to `idemcore-verify`.
