# idemcore-reproducibility-eval

An [Inspect AI](https://inspect.aisi.org.uk/) evaluation that measures **multi-pass bit-exact
reproducibility** of a model's answers and, when the provider returns them, the
**cryptographic receipt verification rate**.

For every prompt in a fixed, bundled suite the task sends the identical request `passes`
times (default 5) with Inspect's response cache turned off. A prompt passes the bit-exact
check when all of its answers are identical byte for byte, compared through the SHA-256
digest of the UTF-8 answer text with no normalisation (no trimming, no case folding, no
Unicode normalisation). When answers come with signed Idemcore receipts, each receipt is
checked offline with the public `inspect-idemcore` verifier.

The eval works with `inspect-idemcore` (`idemcore/<model-id>`), listed in Inspect AI's official
extensions directory (UKGovernmentBEIS/inspect_ai#7440), and with any other Inspect model provider, including
OpenAI-compatible endpoints, so results from different providers can be compared with the
same prompts and settings.

## What is measured

| Metric | Meaning |
|---|---|
| `bit_exact_pass_rate` | Share of prompts whose repeated answers are all byte-identical. |
| `receipt_verified_rate` | Share of checked passes whose receipt verified. Shown as `n/a` in the report when no receipts were checked (Inspect's metric table shows 0.000 with `receipt_checked_passes` = 0 in that case). |
| `receipt_checked_passes` | Number of passes for which a receipt check was scored. |
| `mean_distinct_digests` | Mean number of distinct answer digests per prompt; 1.0 means every prompt was bit-exact. |

Each scored sample also stores, in `Score.metadata`:

* a **per-pass digest table**: pass index, SHA-256, byte length, stop reason, receipt id,
  receipt status (`verified`, `invalid`, `missing`, `unverifiable`, `not_applicable`) and the answer text;
* **divergence diagnostics**: for each pass that differs from pass 0, the byte offset of the
  earliest difference and both digests.

### Receipt policies (`-T receipt_policy=`)

* `auto` (default): receipts are checked when the provider returns at least one receipt for
  the prompt; a missing receipt on another pass of that prompt counts as not verified. If no
  pass returned a receipt, receipt checks are `not_applicable`.
* `required`: receipts are always expected; missing receipts count as not verified.
* `off`: receipt checks are skipped.

Note: the public `idemcore` SDK rejects an Idemcore response that carries no receipt, so with
the `idemcore` provider such a response ends the run with an error rather than being scored.

## Prompt suite

`src/idemcore_reproducibility_eval/data/prompt_suite_v1.jsonl` is committed in this directory
and versioned with the code, so no external download is needed. Version `v1` has 12 prompts,
3 in each category:

* `structured_json`: produce JSON with a fixed schema;
* `math_reasoning`: multi-step arithmetic and number reasoning;
* `code_generation`: short Python and SQL functions or queries;
* `summarization`: summarise or list the points of a short passage.

The prompts were written for this eval. Suite SHA-256: `1c6ca4b510bb0680b4cf83efec0051bc48d6c333f84a962e92986d9075f2d407`.

## Install

```bash
# from a checkout of this repository, on the branch that carries this eval:
cd evals/idemcore-reproducibility-eval
uv sync --extra idemcore      # or: pip install -e ".[idemcore]"
```

`inspect-ai>=0.3.298` is required. The `idemcore` extra installs `inspect-idemcore` for the
`idemcore/<model-id>` provider and receipt checks.

## Run

```bash
# Idemcore (needs IDEMCORE_API_KEY)
idemcore-repro-eval run --model idemcore/<MODEL_ID> --passes 5

# Any OpenAI-compatible provider (needs that provider's key)
idemcore-repro-eval run --model openai/<MODEL_ID> --passes 5 --temperature 0

# Offline smoke run, no key
idemcore-repro-eval run --model mockllm/model --passes 3
```

Or directly with Inspect:

```bash
inspect eval reproducibility_eval.py@idemcore_reproducibility --model idemcore/<MODEL_ID> -T passes=5
```

Rebuild the report from a saved log:

```bash
idemcore-repro-eval report logs/<file>.eval --report reproducibility_report.json
```

The report JSON holds the summary (`bit_exact_pass_rate`, `receipt_verified_rate`,
`receipt_checked_passes`, per-category counts) and the per-sample digest tables.

### Task arguments (`-T`)

| Arg | Default | Meaning |
|---|---|---|
| `passes` | 5 | Repeated calls per prompt (at least 2) |
| `suite` | `v1` | Bundled prompt suite version |
| `max_tokens` | 512 | Answer length cap sent on every pass |
| `temperature` | 0.0 | Sent on every pass |
| `seed` | unset | Optional seed sent on every pass (providers that do not accept it ignore it) |
| `system_message` | unset | Optional system message for every prompt |
| `receipt_policy` | `auto` | `auto`, `required` or `off` |
| `keys_file` | unset | Trusted public keys (JWK / JWKS) for receipt checks; default: keys bundled with the SDK |
| `check_disclosure` | false | Also check prompt/answer commitments when disclosure data is present |

For comparable results, report the model id, provider, `passes`, `max_tokens`,
`temperature`, `seed` and suite version together with the metrics.

## Tests

```bash
uv sync --extra dev
uv run pytest
```

The tests run offline: they use Inspect's `mockllm` model and a local fake of the public
Idemcore API that signs receipts with an ephemeral Ed25519 key. No API key, network or GPU
is needed. They cover 100% bit-exact passes, single-bit divergence, missing, tampered and
untrusted receipts, multi-pass aggregation, report output and the CLI report command.

## Register status

This evaluation is staged for review. It has not been submitted to the Inspect Evals
Register.

## License

Apache-2.0. `tests/fake_idemcore.py` is adapted from the public `inspect-idemcore` test
suite (Apache-2.0).
