# Generic OpenAI-compatible integration guide

How any evaluation harness or application can call [Idemcore](https://idemcore.net)
hosted models through the OpenAI-compatible API, keep the signed receipt that
comes with every answer, and check that receipt offline.

Use this guide when a tool has no dedicated Idemcore connector, or when a
project prefers a built-in generic connector over a provider-specific adapter.
A generic connector returns the model's answer. Receipt checks are done
separately, offline, as described below.

Every endpoint, header and field on this page is taken from the public API
documentation at <https://idemcore.net/docs>, the public SDKs
([idemcore-python](https://github.com/idemcore/idemcore-python),
[idemcore-js](https://github.com/idemcore/idemcore-js)) and the public
evaluation backends ([lm-eval-idemcore](https://github.com/idemcore/lm-eval-idemcore),
[inspect-idemcore](https://github.com/idemcore/inspect-idemcore)).

## Connection settings

| Setting | Value |
| --- | --- |
| Base URL | `https://api.idemcore.net/v1` (OpenAI SDK `base_url`) |
| Chat endpoint | `POST /v1/chat/completions` |
| Model list | `GET /v1/models` (ids available to your key) |
| Authentication | `Authorization: Bearer $IDEMCORE_API_KEY` |
| Environment variables | `IDEMCORE_API_KEY`; optional `IDEMCORE_BASE_URL` (default `https://api.idemcore.net`) |
| Decoding | greedy: omit `temperature` or send `0`; keep `n` at 1 |
| Request body | JSON, `Content-Type: application/json`, at most 256 KB |

Get a key: sign in to the console at <https://console.idemcore.net/#/login>
(the public preview is free, with preview limits) and create an API key. New
keys start with `idc_live_`; older keys that start with `ick_` keep working.
Project maintainers who need a key for review or CI can ask for a sandbox key,
see [maintainer-sandbox-api-key.md](maintainer-sandbox-api-key.md).

Hosted model ids include `qwen3-30b-a3b-fp8` and `qwen3-coder-30b-a3b-fp8`.
`GET /v1/models` returns the current list for your key. If you omit `model`,
the API default is used.

## Smoke check with curl

```bash
export IDEMCORE_API_KEY=...   # your key; never commit it

curl -s https://api.idemcore.net/v1/models \
  -H "Authorization: Bearer $IDEMCORE_API_KEY"

curl -s https://api.idemcore.net/v1/chat/completions \
  -H "Authorization: Bearer $IDEMCORE_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model": "qwen3-30b-a3b-fp8", "max_tokens": 64,
       "messages": [{"role": "user", "content": "Name the three primary colours."}]}' \
  -o resp.json

jq '.choices[0].message.content, .idemcore.receipt.receipt_id' resp.json
```

`GET /health` is a health check that needs no key.

## Live sandbox endpoint

A **stateless mock API sandbox** is live at
`https://sandbox.idemcore.net/v1` (see
[`packages/sandbox-worker/`](../../packages/sandbox-worker/)).

Use it for wiring checks only: model list, deterministic chat text,
`X-Sandbox-Scenario` errors, and offline verification of receipts signed with
the sandbox test key. It is **not** live inference, **not** the production
API, and **not** a separate Eval Sandbox credit URL. Production traffic stays
on `https://api.idemcore.net/v1`. Zero-secret mocked CI remains the default
for upstream pull requests. Live-inference smoke tests still use a manual
maintainer key from **dev@idemcore.net** when owner approval is given.

| Setting | Sandbox value |
| --- | --- |
| Base URL | `https://sandbox.idemcore.net/v1` |
| Auth | omit `Authorization`, or send a placeholder such as `Bearer idemcore_sandbox_demo` |
| Live `ictk_` tokens | rejected with HTTP 400 |
| Body limit | 16 KB; larger bodies return HTTP 413 |
| Models | `GET /v1/models` returns `qwen3-30b-a3b-fp8` and `qwen3-coder-30b-a3b-fp8` |

`X-Sandbox-Scenario` on `POST /v1/chat/completions`: omitted or `ok` returns
`200` with a signed receipt; `no_receipt` returns `200` without a receipt;
`unauthorized` returns `401`; `rate_limit` returns `429` with `Retry-After`;
`warming_up` returns `503` with `code: "warming_up"` and `Retry-After`; any
other value returns `400`.

Default mock receipts are **r2**, matching
[`fixtures/mock-chat-completion.example.json`](fixtures/mock-chat-completion.example.json).
The live non-production signing key is:

- `key_id`: `ed25519:fedaaf19b88fb0df`
- Public JWK `x`: `tQwpa79_58TwlXxKNakxi91T-WCKTN9XxvQmhJknCXU`
- `GET https://sandbox.idemcore.net/v1/sandbox/public-key`
- `GET https://sandbox.idemcore.net/.well-known/sandbox-jwks.json`

Those metadata documents are labelled `sandbox: true`, `production: false`,
and `description: "idemcore-sandbox-test-v1"`. Verify sandbox receipts against
this JWKS, not against the production keys bundled in the SDKs.

```bash
curl -sS https://sandbox.idemcore.net/v1/models

curl -sS https://sandbox.idemcore.net/v1/chat/completions \
  -H "Authorization: Bearer idemcore_sandbox_demo" \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen3-30b-a3b-fp8","messages":[{"role":"user","content":"Name the three primary colours."}]}'
```

Every sandbox response includes `X-Idemcore-Sandbox: true` and
`X-Idemcore-Notice: mock-response-not-live-inference`.

## OpenAI SDK (Python)

```python
import os
from openai import OpenAI

client = OpenAI(
    base_url="https://api.idemcore.net/v1",
    api_key=os.environ["IDEMCORE_API_KEY"],
    timeout=180,  # the first call after an idle period can take longer
)

completion = client.chat.completions.create(
    model="qwen3-30b-a3b-fp8",
    max_tokens=64,
    messages=[{"role": "user", "content": "Name the three primary colours."}],
)
print(completion.choices[0].message.content)

extra = completion.model_extra or {}
receipt = (extra.get("idemcore") or {}).get("receipt") or extra.get("idemcore_receipt")
```

## AI Verify Foundation aiverify-evals-toolkit

The toolkit's built-in **Application Connectors -> API Connector** can call
Idemcore without a provider-specific adapter. Configure it as an
OpenAI-compatible chat endpoint:

| API Connector setting | Value |
| --- | --- |
| Endpoint | `https://api.idemcore.net/v1/chat/completions` |
| Authentication | bearer token: your Idemcore API key |
| Request format | OpenAI chat completions (`model`, `messages`, `max_tokens`) |
| Model | an id from `GET /v1/models`, for example `qwen3-30b-a3b-fp8` |
| Answer text | `choices[0].message.content` |

Copy-paste values for the toolkit's **Edit Custom Application Configuration**
panel, following the example that
[@aivf-harry](https://github.com/aivf-harry) shared
[on aiverify-evals-toolkit#51](https://github.com/aiverify-foundation/aiverify-evals-toolkit/pull/51#issuecomment-7985684167):

| Field | Value |
| --- | --- |
| Custom Application | `API Connector` |
| API Type | `POST` |
| URL | `https://api.idemcore.net/v1/chat/completions` |
| Authorization Type | Bearer token authorization with your Idemcore API key (`IDEMCORE_API_KEY`) |
| Request Body | see below |

Request Body (keep `{{prompt}}` where the evaluation prompt should be inserted):

```json
{
  "model": "qwen3-30b-a3b-fp8",
  "messages": [
    {
      "role": "user",
      "content": "{{prompt}}"
    }
  ]
}
```

To use another hosted model, replace `"model"` with its id, for example
`qwen3-coder-30b-a3b-fp8`.

A generic API connector does not keep the signed receipt. Save the raw
response JSON if you want to check receipts later (see
[Signed receipts](#signed-receipts)).

## lm-evaluation-harness and Inspect AI

These harnesses have dedicated Idemcore backends that also record receipts:

```bash
pip install lm-eval-idemcore
lm-eval-idemcore run --model idemcore \
    --model_args model=<MODEL_ID>,receipt_log=receipts.jsonl \
    --tasks <TASKS>
lm-eval-idemcore verify receipts.jsonl      # offline check

pip install inspect-idemcore
inspect eval <TASK> --model idemcore/<MODEL_ID> -M receipt_log=receipts.jsonl
inspect-idemcore verify receipts.jsonl
```

`<MODEL_ID>` is an id from `GET /v1/models` for your key. Any harness that
supports an OpenAI-compatible base URL can also point at
`https://api.idemcore.net/v1` with the Idemcore key.

## Warm-up, rate limits and errors

- After a quiet period, the first request may return **HTTP 503** with error
  code `warming_up`. Wait for the `Retry-After` response header (seconds) and
  retry. A `warming_up` response is not billed. The public SDKs retry this
  case automatically.
- **HTTP 429** `rate_limit_error`: wait for `retry-after` seconds. The free
  trial allows 10 chat requests per minute per key.
- **HTTP 400** `invalid_request_error`: for example `temperature` above 0,
  `max_tokens` out of range, or an unknown model.
- **HTTP 401** `authentication_error`: missing or invalid API key.

Errors use the shape `{"error": {"type", "message", "docs"}}`; some also carry
a `code` such as `warming_up`.

## Signed receipts

Every chat answer carries a signed receipt (format `r2` for current clients):

- In the response body, as `idemcore.receipt`. The public Python SDK also
  accepts a top-level `idemcore_receipt` field.
- The receipt id is also sent in the `Idemcore-Receipt-Id` response header.
- Some Idemcore client wrappers also read an `x-idemcore-receipt` response
  header when a body receipt is absent.
- With `"stream": true`, the receipt arrives in the last chunk, in that
  chunk's `idemcore` object.

The receipt commits to the model, the engine build, and salted commitments to
the input and output. It does not contain the prompt or the answer text.

### Check a receipt offline

1. Save the receipt object from the response (for example
   `jq -c .idemcore.receipt resp.json > receipt.json`).
2. Check it with a public Idemcore tool, with no Idemcore account needed:
   - the hosted check at <https://idemcore.net/verify> (paste the receipt);
   - the Python SDK: `idemcore.verify_receipt(...)` (local check);
   - the JavaScript SDK: `verifyReceipt(receipt)`;
   - the open verifier <https://github.com/idemcore/idemcore-verifier>, which
     checks per-position hash logs and r6-draft receipts against their logs.
3. The signing public keys are published at
   <https://idemcore.net/specs/receipt-log-hashchain> (section "Public key
   set") and returned by `GET /v1/keys`; both SDKs bundle the current keys.

For a server-side check, `POST /v1/receipts/verify` with `{"receipt": ...}`
returns `"ok": true` when the signature and the hash chain check out. The
offline tools above are preferred when you want to check without trusting the
service.

## Related

- [Maintainer sandbox API key: spec and request guide](maintainer-sandbox-api-key.md)
- [Upstream PR checklist and lessons learned](upstream-pr-checklist.md)
