# Changelog

## 0.1.5 (2026-11-25)

- Packaging and npm metadata only: the published tarball now includes the
  Apache-2.0 LICENSE file. package.json adds author, keywords, and a public
  bugs contact. No `repository` field until a public source repository exists.

## 0.1.4 (2026-11-21)

- Depends on `@idemcore/sdk` 0.3.1. The re-exported `verifyReceipt` L2 check now
  recomputes the receipt `chain_digest` (SHA-256) from the public log; format v2
  logs point to the open verifier `idemcore-verify` 0.4.0 or later.

## 0.1.3 (2026-11-19)

- Tool calling: `tools` and `toolChoice` (`auto`, `none`, `required`, a named
  tool) are sent in the OpenAI format in `doGenerate` and `doStream`. Tool calls
  come back as `tool-call` content, streamed as `tool-input-start/delta/end`
  then `tool-call`, with finish reason `tool-calls`. Tool results in the prompt
  are sent back as `tool` messages, so multi-step `generateText` works.
- Answers to requests sent with tools keep their signed receipt on
  `providerMetadata.idemcore`, plus `promptMessages` and `outputTokenIds` for
  offline verification with `verifyReceipt`.
- 0.1.2 was never published (it matched 0.1.1).
