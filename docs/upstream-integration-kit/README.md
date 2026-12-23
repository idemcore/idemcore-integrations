# Upstream integration kit

A small kit for connecting evaluation harnesses and applications to Idemcore,
and for preparing upstream pull requests.

| Document | Purpose |
| --- | --- |
| [generic-api-connector-guide.md](generic-api-connector-guide.md) | Connect any OpenAI-compatible client or generic API connector (including AI Verify Foundation **Application Connectors -> API Connector**) to `https://api.idemcore.net/v1`, handle warm-up and rate-limit responses, and check signed receipts offline |
| [maintainer-sandbox-api-key.md](maintainer-sandbox-api-key.md) | Zero-secret mocked CI contract, and the policy and request template for rate-limited, scoped, expiring maintainer sandbox keys (manual request via dev@idemcore.net) |
| [upstream-pr-checklist.md](upstream-pr-checklist.md) | Checklist for upstream PRs, with the lesson learned from aiverify-foundation/aiverify-evals-toolkit#51 |
| [fixtures/mock-chat-completion.example.json](fixtures/mock-chat-completion.example.json) | Mock chat completion response for offline tests (no key, placeholder receipt) |
| [`packages/sandbox-worker/`](../../packages/sandbox-worker/) | Stateless mock API sandbox live at `https://sandbox.idemcore.net/v1` (not live inference, not production) |
