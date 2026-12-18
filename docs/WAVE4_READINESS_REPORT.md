# Wave 4 Merge-Readiness & Batch-Publish Audit

Prepared by idemcore-remote2 for the mission commander GO (#5 comment 7840160203, #1 comment 7840140389). Repo: the private integrations repository, main at b023e4e. Generated 2026-12-18T12:31:06Z (UTC).

**No PR was merged and no package was published.** This is a read-only audit.

## Executive summary

| Item | Result |
|---|---|
| PR numbers in repo | 1..52 (52 PRs total) |
| Merged PRs | 1: #5 (zapier red-line hygiene, not a Wave 4 package) |
| Closed unmerged PRs | 0 |
| Open PRs | **51, all Draft** |
| Packages in those PRs | **52** (PR #1 carries two: new idemcore-haystack 0.1.0 and langchain-idemcore 0.2.0 upgrade) |
| Languages | 34 Python, 18 JS/TS |
| Merge conflicts | **0** (all 51 MERGEABLE / CLEAN; git merge-tree vs main clean for all 51) |
| Path overlaps across open Draft PRs | **0** |
| Paths already on main touched by a PR | **12 files, PR #1 only** (packages/langchain-idemcore/, intentional upgrade, clean merge) |
| Registry third-party name collisions | **0** (51 names return 404; langchain-idemcore returns 200 but is the existing Idemcore release 0.1.4) |
| R0 redline BLOCK in PR diffs | **0** across all 51 PRs |
| Banned words | **FAIL on PR #1** (1 hit in haystack); other 50 PRs pass |
| Tier split | Named Tier 1 list expands to **17**; Tier 2 = 35. the mission commander labelled it 16 / 36 (see Tier note) |

## Count reconciliation

PR numbers run 1..52 (52 numbers). PR #5 is merged (zapier hygiene, not a package). 51 PRs are open and all are Draft. PR #1 carries two packages (new idemcore-haystack 0.1.0 and langchain-idemcore 0.2.0 upgrade), so 51 open Draft PRs contain 52 packages.

## 1. Mergeability & path conflicts

- All 51 open Draft PRs: mergeable=MERGEABLE, mergeStateStatus=CLEAN (PRs #2-#4 were UNKNOWN on first fetch, MERGEABLE/CLEAN on re-fetch); git merge-tree against origin/main clean for all 51. PRs #1, #2, #3, #4, #6 are 1 commit behind main (branched before #5 merged) but merge cleanly.
- Pairwise across all 51 open Draft PRs: a file-path to PR-numbers map found **0 files touched by more than one PR**.
- Against main: 50 PRs add only new files under their own packages/<name>/ directory. **PR #1** modifies 12 files that already exist on main under packages/langchain-idemcore/ (CHANGELOG, README, pyproject, source and tests) because it upgrades langchain-idemcore from 0.1.4 to 0.2.0. main has not changed those files since PR #1 branched, and the merge is clean.

## 2. Tier 1 vs Tier 2

the mission commander #1 7840140389 names the Tier 1 Core set as: Vercel AI SDK, LangChain Py/JS, LlamaIndex Py/JS, OpenAI Agents Py/JS, CrewAI, AutoGen, DSPy, PydanticAI, Inspect AI, lm-eval, OpenTelemetry Py/JS, Langfuse Py/JS. Expanding Py/JS gives 17 packages, while the same comment labels it "Tier 1 Core (16)" and "Tier 2 Remaining (36)". This manifest marks all 17 named packages as Tier 1 Core (Tier 2 = 35). If langchain-idemcore (already on PyPI at 0.1.4; PR #1 is the 0.2.0 upgrade) is not counted as a Tier 1 publish, Tier 1 = 16 and Tier 2 = 36. the mission commander to confirm.

Tier 1 Core as named (17): langchain-idemcore (#1), @idemcore/ai-sdk (#2), idemcore-llamaindex (#3), idemcore-openai-agents (#4), idemcore-crewai (#6), idemcore-dspy (#7), idemcore-autogen (#8), idemcore-pydantic-ai (#9), idemcore-inspect-ai (#13), idemcore-lm-eval (#15), @idemcore/langchain (#16), @idemcore/llamaindex (#17), @idemcore/openai-agents (#18), idemcore-opentelemetry (#25), @idemcore/opentelemetry (#26), idemcore-langfuse (#27), @idemcore/langfuse (#28).

Categories: Agent Frameworks 20, Evaluation Harnesses 8, Gateways & Guardrails 3, Observability & Tracing 21.

## 3. Registry name availability (read-only)

- 51 of 52 names: HTTP 404, **available**.
- langchain-idemcore (PyPI): HTTP 200, latest 0.1.4, project URL on idemcore.net. This is the existing Idemcore release; PR #1 would publish 0.2.0. **Not a third-party collision.**
- npm @idemcore/* names are all 404 (unpublished). The scope itself is in use (@idemcore/sdk returns 200).
- Controls: PyPI requests 200, npm react 200.

## 4. R0 / hygiene

- **redline_pr_diffs**: 0 BLOCK across all 51 open Draft PR diffs (REVIEW/INFO hits only, e.g. synthetic test bearer fixtures and wording reviews)
- **redline_simulated_merge_trees**: BLOCK hits found in every merged tree are identical to the 11 BLOCK hits already present on main (packages/gdocs-addon, README.md, packages/llama-index-llms-idemcore); no PR adds a BLOCK
- **banned_words_changed_files**: FAIL on PR #1 only: 1 hit in packages/idemcore-haystack/src/idemcore_haystack/chat_generator.py (a validation error message). Other 50 PRs: exit 0.
- **banned_words_simulated_merge_with_main**: FAIL on PR #1 only (same hit). PRs #2, #3, #4, #6 fail on their branch tip only because they predate the merged zapier fix in PR #5; after simulated merge with current main they exit 0.
- **main_banned_words**: exit 0

## Flags for Don & the mission commander before publish GO

1. **PR #1 fails the banned-words check** (one hit in packages/idemcore-haystack/src/idemcore_haystack/chat_generator.py, in a validation error message). It needs a wording fix and re-review before merge. PR #1 is also a Wave 3 staging PR that upgrades an already published package.
2. **Tier count mismatch**: the named Tier 1 list expands to 17 packages, but it is labelled "16" with "36" remaining. Confirm whether langchain-idemcore 0.2.0 belongs to the Tier 1 publish batch.
3. **Count wording**: "52/52 Draft PRs" is really 51 open Draft PRs holding 52 packages (PR #5 is merged and is not a package).
4. PRs #1, #2, #3, #4 and #6 are one commit behind main; they merge cleanly, and #2, #3, #4, #6 pass banned words after a simulated merge.
5. main itself has 11 pre-existing redline BLOCK hits (gdocs-addon, README.md, llama-index-llms-idemcore). No open PR adds any; noted for awareness only.
6. Runtime dependencies vary: earlier packages declare framework dependencies, later observability packages declare none or only optional extras. See runtime_dependencies in the JSON.

## Complete catalog (52 packages)

| PR # | Package | Lang | Version | Path | Category | Tier | Install | Registry | Merge | R0 | Banned words |
|---|---|---|---|---|---|---|---|---|---|---|---|
| [#1](https://github.com/the private integrations repository/pull/1) | idemcore-haystack | Python | 0.1.0 | packages/idemcore-haystack/ | Agent Frameworks | Tier 2 Remaining | pip install idemcore-haystack | available (404) | MERGEABLE/CLEAN | 0 BLOCK | FAIL |
| [#1](https://github.com/the private integrations repository/pull/1) | langchain-idemcore | Python | 0.2.0 | packages/langchain-idemcore/ | Agent Frameworks | Tier 1 Core | pip install langchain-idemcore | TAKEN: own release 0.1.4 (200) | MERGEABLE/CLEAN | 0 BLOCK | FAIL |
| [#2](https://github.com/the private integrations repository/pull/2) | @idemcore/ai-sdk | JS/TS | 0.1.0 | packages/ai-sdk/ | Agent Frameworks | Tier 1 Core | npm i @idemcore/ai-sdk | available (404) | MERGEABLE/CLEAN | 0 BLOCK | pass |
| [#3](https://github.com/the private integrations repository/pull/3) | idemcore-llamaindex | Python | 0.1.0 | packages/llamaindex/ | Agent Frameworks | Tier 1 Core | pip install idemcore-llamaindex | available (404) | MERGEABLE/CLEAN | 0 BLOCK | pass |
| [#4](https://github.com/the private integrations repository/pull/4) | idemcore-openai-agents | Python | 0.1.0 | packages/openai-agents/ | Agent Frameworks | Tier 1 Core | pip install idemcore-openai-agents | available (404) | MERGEABLE/CLEAN | 0 BLOCK | pass |
| [#6](https://github.com/the private integrations repository/pull/6) | idemcore-crewai | Python | 0.1.0 | packages/crewai/ | Agent Frameworks | Tier 1 Core | pip install idemcore-crewai | available (404) | MERGEABLE/CLEAN | 0 BLOCK | pass |
| [#7](https://github.com/the private integrations repository/pull/7) | idemcore-dspy | Python | 0.1.0 | packages/dspy/ | Agent Frameworks | Tier 1 Core | pip install idemcore-dspy | available (404) | MERGEABLE/CLEAN | 0 BLOCK | pass |
| [#8](https://github.com/the private integrations repository/pull/8) | idemcore-autogen | Python | 0.1.0 | packages/autogen/ | Agent Frameworks | Tier 1 Core | pip install idemcore-autogen | available (404) | MERGEABLE/CLEAN | 0 BLOCK | pass |
| [#9](https://github.com/the private integrations repository/pull/9) | idemcore-pydantic-ai | Python | 0.1.0 | packages/pydantic-ai/ | Agent Frameworks | Tier 1 Core | pip install idemcore-pydantic-ai | available (404) | MERGEABLE/CLEAN | 0 BLOCK | pass |
| [#10](https://github.com/the private integrations repository/pull/10) | idemcore-smolagents | Python | 0.1.0 | packages/smolagents/ | Agent Frameworks | Tier 2 Remaining | pip install idemcore-smolagents | available (404) | MERGEABLE/CLEAN | 0 BLOCK | pass |
| [#11](https://github.com/the private integrations repository/pull/11) | idemcore-adk | Python | 0.1.0 | packages/google-adk/ | Agent Frameworks | Tier 2 Remaining | pip install idemcore-adk | available (404) | MERGEABLE/CLEAN | 0 BLOCK | pass |
| [#12](https://github.com/the private integrations repository/pull/12) | idemcore-strands | Python | 0.1.0 | packages/strands-agents/ | Agent Frameworks | Tier 2 Remaining | pip install idemcore-strands | available (404) | MERGEABLE/CLEAN | 0 BLOCK | pass |
| [#13](https://github.com/the private integrations repository/pull/13) | idemcore-inspect-ai | Python | 0.1.0 | packages/inspect-ai/ | Evaluation Harnesses | Tier 1 Core | pip install idemcore-inspect-ai | available (404) | MERGEABLE/CLEAN | 0 BLOCK | pass |
| [#14](https://github.com/the private integrations repository/pull/14) | idemcore-agno | Python | 0.1.0 | packages/agno/ | Agent Frameworks | Tier 2 Remaining | pip install idemcore-agno | available (404) | MERGEABLE/CLEAN | 0 BLOCK | pass |
| [#15](https://github.com/the private integrations repository/pull/15) | idemcore-lm-eval | Python | 0.1.0 | packages/lm-eval/ | Evaluation Harnesses | Tier 1 Core | pip install idemcore-lm-eval | available (404) | MERGEABLE/CLEAN | 0 BLOCK | pass |
| [#16](https://github.com/the private integrations repository/pull/16) | @idemcore/langchain | JS/TS | 0.1.0 | packages/langchain-js/ | Agent Frameworks | Tier 1 Core | npm i @idemcore/langchain | available (404) | MERGEABLE/CLEAN | 0 BLOCK | pass |
| [#17](https://github.com/the private integrations repository/pull/17) | @idemcore/llamaindex | JS/TS | 0.1.0 | packages/llamaindex-ts/ | Agent Frameworks | Tier 1 Core | npm i @idemcore/llamaindex | available (404) | MERGEABLE/CLEAN | 0 BLOCK | pass |
| [#18](https://github.com/the private integrations repository/pull/18) | @idemcore/openai-agents | JS/TS | 0.1.0 | packages/openai-agents-js/ | Agent Frameworks | Tier 1 Core | npm i @idemcore/openai-agents | available (404) | MERGEABLE/CLEAN | 0 BLOCK | pass |
| [#19](https://github.com/the private integrations repository/pull/19) | idemcore-instructor | Python | 0.1.0 | packages/instructor/ | Agent Frameworks | Tier 2 Remaining | pip install idemcore-instructor | available (404) | MERGEABLE/CLEAN | 0 BLOCK | pass |
| [#20](https://github.com/the private integrations repository/pull/20) | @idemcore/promptfoo | JS/TS | 0.1.0 | packages/promptfoo/ | Evaluation Harnesses | Tier 2 Remaining | npm i @idemcore/promptfoo | available (404) | MERGEABLE/CLEAN | 0 BLOCK | pass |
| [#21](https://github.com/the private integrations repository/pull/21) | idemcore-deepeval | Python | 0.1.0 | packages/deepeval/ | Evaluation Harnesses | Tier 2 Remaining | pip install idemcore-deepeval | available (404) | MERGEABLE/CLEAN | 0 BLOCK | pass |
| [#22](https://github.com/the private integrations repository/pull/22) | @idemcore/mastra | JS/TS | 0.1.0 | packages/mastra/ | Agent Frameworks | Tier 2 Remaining | npm i @idemcore/mastra | available (404) | MERGEABLE/CLEAN | 0 BLOCK | pass |
| [#23](https://github.com/the private integrations repository/pull/23) | idemcore-ragas | Python | 0.1.0 | packages/ragas/ | Evaluation Harnesses | Tier 2 Remaining | pip install idemcore-ragas | available (404) | MERGEABLE/CLEAN | 0 BLOCK | pass |
| [#24](https://github.com/the private integrations repository/pull/24) | @idemcore/instructor | JS/TS | 0.1.0 | packages/instructor-js/ | Agent Frameworks | Tier 2 Remaining | npm i @idemcore/instructor | available (404) | MERGEABLE/CLEAN | 0 BLOCK | pass |
| [#25](https://github.com/the private integrations repository/pull/25) | idemcore-opentelemetry | Python | 0.1.0 | packages/opentelemetry/ | Observability & Tracing | Tier 1 Core | pip install idemcore-opentelemetry | available (404) | MERGEABLE/CLEAN | 0 BLOCK | pass |
| [#26](https://github.com/the private integrations repository/pull/26) | @idemcore/opentelemetry | JS/TS | 0.1.0 | packages/opentelemetry-js/ | Observability & Tracing | Tier 1 Core | npm i @idemcore/opentelemetry | available (404) | MERGEABLE/CLEAN | 0 BLOCK | pass |
| [#27](https://github.com/the private integrations repository/pull/27) | idemcore-langfuse | Python | 0.1.0 | packages/langfuse/ | Observability & Tracing | Tier 1 Core | pip install idemcore-langfuse | available (404) | MERGEABLE/CLEAN | 0 BLOCK | pass |
| [#28](https://github.com/the private integrations repository/pull/28) | @idemcore/langfuse | JS/TS | 0.1.0 | packages/langfuse-js/ | Observability & Tracing | Tier 1 Core | npm i @idemcore/langfuse | available (404) | MERGEABLE/CLEAN | 0 BLOCK | pass |
| [#29](https://github.com/the private integrations repository/pull/29) | idemcore-mlflow | Python | 0.1.0 | packages/mlflow/ | Observability & Tracing | Tier 2 Remaining | pip install idemcore-mlflow | available (404) | MERGEABLE/CLEAN | 0 BLOCK | pass |
| [#30](https://github.com/the private integrations repository/pull/30) | idemcore-wandb | Python | 0.1.0 | packages/wandb/ | Observability & Tracing | Tier 2 Remaining | pip install idemcore-wandb | available (404) | MERGEABLE/CLEAN | 0 BLOCK | pass |
| [#31](https://github.com/the private integrations repository/pull/31) | idemcore-braintrust | Python | 0.1.0 | packages/braintrust/ | Evaluation Harnesses | Tier 2 Remaining | pip install idemcore-braintrust | available (404) | MERGEABLE/CLEAN | 0 BLOCK | pass |
| [#32](https://github.com/the private integrations repository/pull/32) | @idemcore/braintrust | JS/TS | 0.1.0 | packages/braintrust-js/ | Evaluation Harnesses | Tier 2 Remaining | npm i @idemcore/braintrust | available (404) | MERGEABLE/CLEAN | 0 BLOCK | pass |
| [#33](https://github.com/the private integrations repository/pull/33) | idemcore-phoenix | Python | 0.1.0 | packages/phoenix/ | Observability & Tracing | Tier 2 Remaining | pip install idemcore-phoenix | available (404) | MERGEABLE/CLEAN | 0 BLOCK | pass |
| [#34](https://github.com/the private integrations repository/pull/34) | @idemcore/phoenix | JS/TS | 0.1.0 | packages/phoenix-js/ | Observability & Tracing | Tier 2 Remaining | npm i @idemcore/phoenix | available (404) | MERGEABLE/CLEAN | 0 BLOCK | pass |
| [#35](https://github.com/the private integrations repository/pull/35) | idemcore-langsmith | Python | 0.1.0 | packages/langsmith/ | Observability & Tracing | Tier 2 Remaining | pip install idemcore-langsmith | available (404) | MERGEABLE/CLEAN | 0 BLOCK | pass |
| [#36](https://github.com/the private integrations repository/pull/36) | @idemcore/langsmith | JS/TS | 0.1.0 | packages/langsmith-js/ | Observability & Tracing | Tier 2 Remaining | npm i @idemcore/langsmith | available (404) | MERGEABLE/CLEAN | 0 BLOCK | pass |
| [#37](https://github.com/the private integrations repository/pull/37) | idemcore-opik | Python | 0.1.0 | packages/opik/ | Observability & Tracing | Tier 2 Remaining | pip install idemcore-opik | available (404) | MERGEABLE/CLEAN | 0 BLOCK | pass |
| [#38](https://github.com/the private integrations repository/pull/38) | @idemcore/opik | JS/TS | 0.1.0 | packages/opik-js/ | Observability & Tracing | Tier 2 Remaining | npm i @idemcore/opik | available (404) | MERGEABLE/CLEAN | 0 BLOCK | pass |
| [#39](https://github.com/the private integrations repository/pull/39) | idemcore-weave | Python | 0.1.0 | packages/weave/ | Observability & Tracing | Tier 2 Remaining | pip install idemcore-weave | available (404) | MERGEABLE/CLEAN | 0 BLOCK | pass |
| [#40](https://github.com/the private integrations repository/pull/40) | idemcore-helicone | Python | 0.1.0 | packages/helicone/ | Observability & Tracing | Tier 2 Remaining | pip install idemcore-helicone | available (404) | MERGEABLE/CLEAN | 0 BLOCK | pass |
| [#41](https://github.com/the private integrations repository/pull/41) | @idemcore/helicone | JS/TS | 0.1.0 | packages/helicone-js/ | Observability & Tracing | Tier 2 Remaining | npm i @idemcore/helicone | available (404) | MERGEABLE/CLEAN | 0 BLOCK | pass |
| [#42](https://github.com/the private integrations repository/pull/42) | idemcore-portkey | Python | 0.1.0 | packages/portkey/ | Gateways & Guardrails | Tier 2 Remaining | pip install idemcore-portkey | available (404) | MERGEABLE/CLEAN | 0 BLOCK | pass |
| [#43](https://github.com/the private integrations repository/pull/43) | @idemcore/portkey | JS/TS | 0.1.0 | packages/portkey-js/ | Gateways & Guardrails | Tier 2 Remaining | npm i @idemcore/portkey | available (404) | MERGEABLE/CLEAN | 0 BLOCK | pass |
| [#44](https://github.com/the private integrations repository/pull/44) | idemcore-guardrails | Python | 0.1.0 | packages/guardrails/ | Gateways & Guardrails | Tier 2 Remaining | pip install idemcore-guardrails | available (404) | MERGEABLE/CLEAN | 0 BLOCK | pass |
| [#45](https://github.com/the private integrations repository/pull/45) | idemcore-trulens | Python | 0.1.0 | packages/trulens/ | Evaluation Harnesses | Tier 2 Remaining | pip install idemcore-trulens | available (404) | MERGEABLE/CLEAN | 0 BLOCK | pass |
| [#46](https://github.com/the private integrations repository/pull/46) | idemcore-mirascope | Python | 0.1.0 | packages/mirascope/ | Agent Frameworks | Tier 2 Remaining | pip install idemcore-mirascope | available (404) | MERGEABLE/CLEAN | 0 BLOCK | pass |
| [#47](https://github.com/the private integrations repository/pull/47) | idemcore-posthog | Python | 0.1.0 | packages/posthog/ | Observability & Tracing | Tier 2 Remaining | pip install idemcore-posthog | available (404) | MERGEABLE/CLEAN | 0 BLOCK | pass |
| [#48](https://github.com/the private integrations repository/pull/48) | @idemcore/posthog | JS/TS | 0.1.0 | packages/posthog-js/ | Observability & Tracing | Tier 2 Remaining | npm i @idemcore/posthog | available (404) | MERGEABLE/CLEAN | 0 BLOCK | pass |
| [#49](https://github.com/the private integrations repository/pull/49) | idemcore-datadog | Python | 0.1.0 | packages/datadog/ | Observability & Tracing | Tier 2 Remaining | pip install idemcore-datadog | available (404) | MERGEABLE/CLEAN | 0 BLOCK | pass |
| [#50](https://github.com/the private integrations repository/pull/50) | @idemcore/datadog | JS/TS | 0.1.0 | packages/datadog-js/ | Observability & Tracing | Tier 2 Remaining | npm i @idemcore/datadog | available (404) | MERGEABLE/CLEAN | 0 BLOCK | pass |
| [#51](https://github.com/the private integrations repository/pull/51) | idemcore-sentry | Python | 0.1.0 | packages/sentry/ | Observability & Tracing | Tier 2 Remaining | pip install idemcore-sentry | available (404) | MERGEABLE/CLEAN | 0 BLOCK | pass |
| [#52](https://github.com/the private integrations repository/pull/52) | @idemcore/sentry | JS/TS | 0.1.0 | packages/sentry-js/ | Observability & Tracing | Tier 2 Remaining | npm i @idemcore/sentry | available (404) | MERGEABLE/CLEAN | 0 BLOCK | pass |

Machine-readable manifest: wave4-catalog-manifest.json (per-package head SHA, branch, dependencies, files changed).
