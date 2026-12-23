# Upstream PR checklist and lessons learned

Checklist for Idemcore pull requests to other open-source projects
(evaluation harnesses, SDKs, connectors).

## Lesson learned: aiverify-foundation/aiverify-evals-toolkit#51

On 2026-12-23 the maintainers closed
[aiverify-foundation/aiverify-evals-toolkit#51](https://github.com/aiverify-foundation/aiverify-evals-toolkit/pull/51),
which added a dedicated Idemcore connector adapter. The automated checks on
the PR were clean. The maintainer
[@aivf-harry](https://github.com/aivf-harry) explained that it would be hard
for them to maintain the feature over time without API tokens for the Idemcore
platform, and pointed out that users can already connect through the built-in
**Application Connectors -> API Connector**.

Idemcore replied
[on the PR](https://github.com/aiverify-foundation/aiverify-evals-toolkit/pull/51#issuecomment-7986209574),
thanked the maintainer, and pointed users to the OpenAI-compatible endpoint
and to offline receipt verification.

What we take from it:

- A provider-specific adapter adds maintenance work for the upstream project.
  If the maintainers cannot exercise it themselves, that cost is hard to
  justify.
- A generic OpenAI-compatible connector is often enough for users, and costs
  the upstream project nothing extra to maintain.
- Receipt verification does not need to live inside the upstream project. It
  can stay in standalone public Idemcore tools.

## Checklist before opening an upstream PR

### Integration path

- [ ] Include a **generic OpenAI-compatible configuration** as the low-maintenance
      fallback (base URL `https://api.idemcore.net/v1`, bearer
      `IDEMCORE_API_KEY`), see
      [generic-api-connector-guide.md](generic-api-connector-guide.md).
- [ ] Prefer contributing a generic example or documentation over a bespoke
      adapter when the upstream project already has a generic API connector.
- [ ] Keep receipt verification **standalone**, through the public Idemcore
      SDKs, <https://idemcore.net/verify> or
      [idemcore-verifier](https://github.com/idemcore/idemcore-verifier). A
      dedicated adapter that captures receipts is optional.

### Credentials and CI

- [ ] Ship **zero-secret mocked CI tests**: all Idemcore HTTP mocked, public
      test vectors, no network, no key.
- [ ] Offer a **maintainer sandbox key** up front in the PR description, by
      request to **dev@idemcore.net**, see
      [maintainer-sandbox-api-key.md](maintainer-sandbox-api-key.md).
- [ ] Never commit real keys or tokens, and never mint production keys for an
      upstream project. Issuing a live key needs owner approval.

### Live sandbox endpoint

- [ ] `https://sandbox.idemcore.net/v1` may be offered as a **stateless mock
      API sandbox** for wiring checks. Say clearly that it is not live
      inference, not the production endpoint, and not a separate Eval Sandbox
      credit URL.
- [ ] Keep **zero-secret mocked CI** as the default. The live mock does not
      replace local fakes or public test vectors.
- [ ] Keep the manual `ictk_` maintainer key path for live-inference smoke
      tests (request via **dev@idemcore.net**, owner approval required). Do
      not send an `ictk_` key to the mock sandbox; it rejects those tokens
      with HTTP 400.
- [ ] If the PR mentions sandbox receipts, note that they are **r2**, signed
      with non-production `key_id` `ed25519:fedaaf19b88fb0df`, and verified
      against `https://sandbox.idemcore.net/.well-known/sandbox-jwks.json`
      (`sandbox: true`, `production: false`,
      `description: "idemcore-sandbox-test-v1"`).

### Review and credit

- [ ] Credit outside reviewers transparently, by name, with a clickable GitHub
      link, for example [Eshaan Jain (@eshaanjain26)](https://github.com/eshaanjain26).
      Prefer finishing the fix before replying with the link.
- [ ] Respect the maintainers' decision on maintenance burden; reply politely
      and leave a working fallback path.

### Privacy and quality checks

- [ ] Run the Idemcore red-line privacy scan on every file and on the PR title
      and body before each public commit, push or PR. Resolve every BLOCK and
      REVIEW hit.
- [ ] Keep public text limited to observable behaviour and outcomes. No implementation details, raw
      logs or private paths in public text.
- [ ] Run the upstream project's own checks (for Python, for example
      `black`, `isort` and `flake8`; for JavaScript, its lint and type checks)
      and its test suite.
- [ ] Add the sign-off required by the upstream project (for example
      `Signed-off-by` for the Developer Certificate of Origin).

### Coordination

- [ ] Get owner approval before opening, updating or replying on an upstream
      PR when that is required by current Idemcore rules.
- [ ] Record the outcome (PR link, status, lesson) so the next upstream PR can
      reuse it.

## Related

- [Generic OpenAI-compatible integration guide](generic-api-connector-guide.md)
- [Maintainer sandbox API key: spec and request guide](maintainer-sandbox-api-key.md)
