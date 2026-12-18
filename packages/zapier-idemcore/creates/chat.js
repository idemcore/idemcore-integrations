const { normalizeMessages } = require("./messages");
const { assertSafeBaseUrl } = require("../auth_url");

// Zapier stops an action after 30 seconds. Give up on the HTTP call well
// before that so we can return a clear, retryable error instead of a hard kill.
const REQUEST_TIMEOUT_MS = 24000;
const DEFAULT_MODEL = "qwen3.8-27b-idna";
const DEFAULT_MAX_TOKENS = 512;
const MODEL_CHOICES = {
  "qwen3.8-27b-idna": "qwen3.8-27b-idna (default, fastest)",
  "qwen3.6-35b-a3b-idna": "qwen3.6-35b-a3b-idna",
  "gpt-oss-120b": "gpt-oss-120b",
  "qwen2.5-7b-instruct-q4": "qwen2.5-7b-instruct-q4",
};
const WARMING_DELAY_S = 90;
const WARMING_MESSAGE =
  "The Idemcore model is starting up and did not answer within Zapier's time limit. " +
  "This happens on the first request after a quiet period or after switching models. " +
  "Zapier will retry automatically; if you are testing in the editor, wait about 1-2 minutes and test again.";

async function loadSdk() {
  return import("@idemcore/sdk");
}

function parseMaxTokens(value) {
  if (value === undefined || value === null || value === "") return DEFAULT_MAX_TOKENS;
  const n = Number(value);
  if (!Number.isInteger(n) || n < 1 || n > 2048) {
    return { error: "Max Tokens must be a whole number from 1 to 2048." };
  }
  return n;
}

function retryAfterSeconds(err) {
  const v = Number(err && err.headers && err.headers["retry-after"]);
  return Number.isFinite(v) && v > 0 ? Math.min(Math.ceil(v), 600) : null;
}

function toZapierError(z, err) {
  const name = (err && err.name) || "";
  const status = err && err.status;
  const type = err && err.type;
  const message = (err && err.message) || String(err);
  if (name === "AbortError" || name === "TimeoutError" || /abort|timed? ?out/i.test(message) ||
      status === 503 || type === "service_unavailable" || /warming/i.test(message)) {
    return new z.errors.ThrottledError(WARMING_MESSAGE, retryAfterSeconds(err) || WARMING_DELAY_S);
  }
  if (status === 429 && type !== "insufficient_quota") {
    return new z.errors.ThrottledError("Idemcore rate limit reached for this API key. Zapier will retry shortly.", retryAfterSeconds(err) || 60);
  }
  if (status === 401) {
    return new z.errors.ExpiredAuthError("Idemcore did not accept the API key. Reconnect the account with a valid key from the Idemcore console.");
  }
  if (status === 402 || type === "insufficient_quota") {
    return new z.errors.Error("This Idemcore account has no remaining balance. Add credit in the Idemcore console and try again.", "insufficient_quota", status || 402);
  }
  if (status === 403) {
    return new z.errors.Error("This API key is not allowed to use chat. Check the key's scopes in the Idemcore console.", "permission_error", 403);
  }
  if (status === 400 && /model/i.test(message)) {
    return new z.errors.Error(`Idemcore rejected the model: ${message}. Pick a model from the Model list.`, "invalid_model", 400);
  }
  if (status === 400 || name === "InvalidRequestError") {
    return new z.errors.Error(`Idemcore rejected the request: ${message}`, "invalid_request", status || 400);
  }
  if (status >= 500) {
    return new z.errors.Error(`Idemcore had a temporary server error (${status}). Try again in a minute; if it keeps failing, pick another model.`, "server_error", status);
  }
  if (name === "APIConnectionError") {
    return new z.errors.ThrottledError("Could not reach Idemcore. Zapier will retry shortly.", 60);
  }
  return err;
}

async function perform(z, bundle, deps = {}) {
  const Client = deps.Idemcore || (await loadSdk()).Idemcore;
  const maxTokens = parseMaxTokens(bundle.inputData.maxTokens);
  if (maxTokens && maxTokens.error) throw new z.errors.Error(maxTokens.error, "invalid_request", 400);
  const client = new Client({
    apiKey: bundle.authData.apiKey,
    baseURL: assertSafeBaseUrl(bundle.authData.baseUrl),
    fetch: deps.fetch,
    timeout: deps.timeout || REQUEST_TIMEOUT_MS,
    maxRetries: 0,
  });
  const messages = normalizeMessages(bundle.inputData.messages);
  let result;
  try {
    result = await client.chat(messages, {
      model: (bundle.inputData.model || "").trim() || DEFAULT_MODEL,
      maxTokens,
      privacy: bundle.inputData.privacy || "hash_only",
    });
  } catch (err) {
    throw toZapierError(z, err);
  }
  return {
    text: result.text,
    receipt_id: result.receiptId,
    receipt: result.receipt,
    model: result.model,
    finish_reason: result.finishReason,
    usage: result.usage,
    privacy: result.privacy,
  };
}

module.exports = {
  key: "chat",
  noun: "Receipt",
  display: {
    label: "Chat With Receipt",
    description: "Send a chat request and return the answer plus its signed receipt",
  },
  operation: {
    cleanInputData: false,
    inputFields: [
      { key: "messages", required: true, type: "text", helpText: "User prompt, or a JSON array of messages" },
      {
        key: "model",
        required: false,
        type: "string",
        choices: MODEL_CHOICES,
        default: DEFAULT_MODEL,
        helpText: "Model to use. Leave empty for qwen3.8-27b-idna. The first request after a quiet period or a model switch can take 1-2 minutes to warm up; Zapier retries automatically.",
      },
      {
        key: "maxTokens",
        required: false,
        type: "number",
        default: String(DEFAULT_MAX_TOKENS),
        helpText: "Maximum answer length in tokens (1-2048, default 512). Keep it at 1024 or less so the answer fits in Zapier's 30-second limit.",
      },
      { key: "privacy", required: false, type: "string", default: "hash_only", choices: { hash_only: "hash_only", full: "full" } },
    ],
    perform,
    sample: { text: "hello", receipt_id: "rcpt_0123456789abcdef01234567", model: "qwen3.8-27b-idna", finish_reason: "stop", privacy: "hash_only" },
  },
};

// Internals for tests only; kept off the action object so the Zapier schema stays valid.
Object.defineProperty(module.exports, "_internals", {
  enumerable: false,
  value: { DEFAULT_MODEL, DEFAULT_MAX_TOKENS, REQUEST_TIMEOUT_MS, toZapierError },
});
