# Maintainer sandbox API key: spec and request guide

> **Status: policy and template.** Sandbox keys for upstream maintainers are
> issued **manually** by Idemcore on request. Nothing in this document issues,
> mints or stores a key.

Upstream maintainers sometimes need to run an integration against the live
Idemcore API, for example to review a connector or to reproduce a bug. This
page describes what a maintainer sandbox key is meant to be, how to request
one, and how integration tests can run in CI with **no key at all**.

## 1. Zero-secret CI contract (default)

Integration tests should pass in CI without any Idemcore credential and
without network access to Idemcore:

- Mock all HTTP traffic to the Idemcore API with a local fake server or a
  mocked transport (for example `respx`, `responses`, `unittest.mock`,
  `nock` or `msw`).
- Use the **public** receipt test vectors shipped with the public SDKs (for
  example `tests/fixtures/vectors_r2.json` in
  [idemcore-python](https://github.com/idemcore/idemcore-python)). They are
  signed with an ephemeral test key, not a production key.
- Cover at least: a successful chat answer with a receipt, a response without
  a receipt, HTTP 401, HTTP 429 with `Retry-After`, and HTTP 503 with code
  `warming_up` followed by a successful retry.
- Never read a real key from the repository. Live smoke tests run when
  `IDEMCORE_API_KEY` is set in the environment and are skipped otherwise.
- Never commit `.env` files. Start from [`.env.example`](../../.env.example)
  at the repository root, which holds placeholders.

A mock response shaped like the API response is in
[`fixtures/mock-chat-completion.example.json`](fixtures/mock-chat-completion.example.json).
It contains no key and no real receipt.

Existing examples of this pattern: the mocked fakes in
[lm-eval-idemcore](https://github.com/idemcore/lm-eval-idemcore/blob/main/tests/fake_idemcore.py)
and [inspect-idemcore](https://github.com/idemcore/inspect-idemcore/blob/main/tests/fake_idemcore.py).

## 2. Sandbox key properties (target policy)

A maintainer sandbox key should be:

| Property | Policy |
| --- | --- |
| Scoped | limited to what the integration needs, normally `chat` and `receipts:read`; no audit export |
| Model-limited | restricted to the hosted models needed for the review, where the credential type supports it |
| Rate-limited | a low request rate, suitable for manual review and small smoke runs |
| Spend-limited | a small quota, so a leaked key cannot create meaningful cost |
| Expiring | a fixed expiry date agreed with the maintainer |
| Revocable | revoked by Idemcore at any time, and always at expiry or when the review ends |
| Named | labelled with the upstream project and maintainer, so it can be found and revoked |
| Private | delivered through a private channel, never posted in an issue, PR, log or repository |

The public API already supports credentials with some of these controls:
scoped API tokens (prefix `ictk_`) can carry selected permissions, can be
limited to specific models, and can have an expiry; they are created, rolled
and revoked in the console (see <https://idemcore.net/docs>, section
"Authentication"). Whether a given sandbox key is an API key or a scoped token
is decided by Idemcore when the request is reviewed.

## 3. How a maintainer requests a sandbox key

Email **dev@idemcore.net** with the subject
`Sandbox API key request: <upstream project>` and include:

```text
Upstream project:   <repository URL>
Your role:          <maintainer / reviewer>
Purpose:            <review a connector PR, reproduce an issue, CI smoke test>
Models needed:      <model ids, or "API default">
Expected duration:  <for example 14 days>
Delivery contact:   <where to send the key privately>
```

Idemcore reviews each request and replies by email. If approved, the key is
sent privately, together with its scope, limits and expiry. Do not paste a key
into a GitHub issue, pull request or CI log.

To revoke a key early, or to report a leaked key, email dev@idemcore.net with
the project name.

## Live sandbox endpoint (planned / draft)

A stateless mock Worker for connector wiring is drafted in
[`packages/sandbox-worker/`](../../packages/sandbox-worker/). The planned base
URL is `https://sandbox.idemcore.net/v1`.

**This hostname is not live.** Contributors must not advertise it in external
pull requests or issues until the owner deploys the Worker and a smoke test
passes.

When it is live, the mock endpoint is meant for client wiring, error-scenario
headers, and offline checks of **sandbox-signed** receipts. It does not run a
model. It rejects live `ictk_` tokens with HTTP 400 so a maintainer key is not
sent to the mock by accident.

Manual `ictk_` maintainer keys requested from **dev@idemcore.net** remain the
path for live-inference smoke tests. Issuing any live key still requires owner
approval.

## 4. Rules for Idemcore contributors

- Do not mint production keys for upstream projects.
- Do not commit keys, tokens or `.env` files, including in test fixtures.
- Offer the sandbox request path in the upstream PR description, before
  maintainers have to ask.
- Issuing any live key requires approval from the Idemcore owner.

## Related

- [Generic OpenAI-compatible integration guide](generic-api-connector-guide.md)
- [Upstream PR checklist and lessons learned](upstream-pr-checklist.md)
