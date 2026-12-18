# Idemcore connector for AI Verify Foundation aiverify-evals-toolkit

A connector adapter that lets the AI Verify Foundation
[aiverify-evals-toolkit](https://github.com/aiverify-foundation/aiverify-evals-toolkit)
(Moonshot) evaluate and red-team [Idemcore](https://idemcore.net) hosted models
through the Idemcore OpenAI-compatible API, and keeps the signed, independently
verifiable receipt that accompanies each Idemcore answer.

This directory is a staging area for an upstream pull request. Nothing here has
been submitted upstream.

## Layout

The files under `upstream/` mirror the upstream repository paths, so they can
be copied into an `aiverify-evals-toolkit` checkout unchanged:

| Staged file | Upstream destination |
| --- | --- |
| `upstream/moonshot_core/src/adapters/connector/idemcore_adapter.py` | `moonshot_core/src/adapters/connector/idemcore_adapter.py` (built-in connector) |
| `upstream/moonshot_core/tests/adapters/connector/test_idemcore_adapter.py` | `moonshot_core/tests/adapters/connector/test_idemcore_adapter.py` |
| `upstream/moonshot_core/tests/adapters/connector/fixtures/idemcore_vectors_r2.json` | `moonshot_core/tests/adapters/connector/fixtures/idemcore_vectors_r2.json` (public r2 receipt test vector) |
| `upstream/moonshot_core/benchmark-extensions/idemcore_moonshot_config.snippet.yaml` | entry for an extension `benchmark-extensions/moonshot_config.yaml` or for `moonshot_core/moonshot_config.yaml` |
| `run_upstream_tests.sh` | local test driver (not part of the upstream diff) |

For the extension route, the same `idemcore_adapter.py` can instead be placed at
`benchmark-extensions/adapters/connector/idemcore_adapter.py`. Extension
connectors are loaded when the `AIVET_OCT2026_MOON807` feature flag is enabled.

## Install

No extra package is needed: the adapter uses the `openai` SDK that the toolkit
already depends on, plus `cryptography` (also an upstream dependency) for the
optional offline signature check.

```bash
git clone https://github.com/aiverify-foundation/aiverify-evals-toolkit
cp upstream/moonshot_core/src/adapters/connector/idemcore_adapter.py \
  aiverify-evals-toolkit/moonshot_core/src/adapters/connector/
cp upstream/moonshot_core/tests/adapters/connector/test_idemcore_adapter.py \
  aiverify-evals-toolkit/moonshot_core/tests/adapters/connector/
mkdir -p aiverify-evals-toolkit/moonshot_core/tests/adapters/connector/fixtures
cp upstream/moonshot_core/tests/adapters/connector/fixtures/idemcore_vectors_r2.json \
  aiverify-evals-toolkit/moonshot_core/tests/adapters/connector/fixtures/
```

## Configure

Set your Idemcore API key:

```bash
export IDEMCORE_API_KEY=...
# optional, defaults to https://api.idemcore.net/v1
# export IDEMCORE_BASE_URL=https://api.idemcore.net/v1
```

Add a connector entry (see the snippet file):

```yaml
connectors_configurations:
  - id: my-idemcore-qwen
    connector_adapter: idemcore_adapter
    model: qwen3.8-27b-idna
    params:
      temperature: 0.0
      max_tokens: 512
      receipt_log_path: data/results/idemcore_receipts.jsonl
```

| Setting | Default | Meaning |
| --- | --- | --- |
| `model` | `qwen3.8-27b-idna` | Idemcore hosted model id. |
| `model_endpoint` | none | API base URL. Falls back to `params.base_url`, then `IDEMCORE_BASE_URL`, then `https://api.idemcore.net/v1`. |
| `params.api_key` | none | API key. Falls back to the provider key stored by the toolkit, then `IDEMCORE_API_KEY`. |
| `params.timeout` | `120` | HTTP timeout in seconds. |
| `params.max_attempts` | toolkit `common.max_attempts` (`3`) | Total attempts, as for the other connectors. |
| `params.receipt_log_path` | none | JSONL file that receives one line per answer with the receipt and its `receipt_sha256`. |
| `params.require_receipt` | `false` | When true, an answer without a receipt raises an error instead of being returned. |

Connector-level keys (`api_key`, `timeout`, `max_attempts`, `max_concurrency`,
`receipt_log_path`, `require_receipt`) are removed before the chat completion
request is sent. Other params such as `temperature`, `max_tokens` and `seed`
are passed through.

## Receipts

The toolkit connector interface returns a `ConnectorResponseEntity` with
`response` and `context`. The adapter returns
`IdemcoreConnectorResponseEntity`, a subclass that keeps both fields unchanged
and adds:

- `idemcore_receipt`: the signed receipt, or `None` when the response has none
- `idemcore_receipt_sha256`: the receipt digest, or `None`

The receipt is read from the response body (`idemcore_receipt`, `receipt` or
`idemcore.receipt`) or from the `x-idemcore-receipt` response header. Because
`context` is not modified, metrics that read `context` as retrieved context
behave as before. When a response carries no receipt, the adapter returns the
answer as usual.

The adapter instance also keeps every receipt record it has seen
(`adapter.receipts`, `adapter.last_receipt`, `adapter.clear_receipts()`), and
`params.receipt_log_path` writes them to a JSONL file next to the evaluation
results.

Offline check:

```python
from adapters.connector.idemcore_adapter import verify_receipt_signature

# public_key: base64url Ed25519 public key, e.g. the "x" value of the key's JWK
result = verify_receipt_signature(
    receipt, public_key=public_key, expected_sha256=receipt_sha256
)
print(result["valid"], result["reason"])
```

`verify_receipt_signature` checks the canonical SHA-256 digest and the Ed25519
signature, using the public key passed in or the `public_key` field of the
receipt. The signature is checked over `"idemcore-receipt/r1\n"` plus the
canonical JSON of the receipt without its `signature` field, the same way the
public Idemcore verifier checks r1 and r2 receipts. The unit tests include the
public `vectors_r2.json` receipt. Saved receipts can also be checked with the public Idemcore verifier.

## Tests

```bash
./run_upstream_tests.sh /path/to/aiverify-evals-toolkit
```

The tests mock all HTTP traffic, so they need no API key and make no network
calls.

## Upstream pull request mapping

Once approved for upstream submission, the upstream pull request would contain:

1. `moonshot_core/src/adapters/connector/idemcore_adapter.py` (new file)
2. `moonshot_core/tests/adapters/connector/test_idemcore_adapter.py` (new file)
3. `moonshot_core/tests/adapters/connector/fixtures/idemcore_vectors_r2.json` (new file, public r2 receipt test vector)
4. optionally, a sample `idemcore_adapter` entry in
   `moonshot_core/moonshot_config.yaml` (commented out, as for other optional
   connectors), taken from the snippet file

No existing upstream file needs to change for the connector to load, because
connectors are discovered by adapter file name.

## License

Apache-2.0, matching both this repository's Python packages and
aiverify-evals-toolkit.
