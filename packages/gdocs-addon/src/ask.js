/** Pure helpers for the Ask Idemcore Docs add-on feature. Mirrored in Code.gs. */

const ASK_DEFAULT_MODEL = "qwen3.8-27b-idna";
const ASK_MAX_TOKENS = 512;
const ASK_SELECTION_CAP = 2000;
const ASK_FETCH_TIMEOUT_SEC = 28;
const ASK_CONSOLE_URL = "https://console.idemcore.net/";
const ASK_VERIFY_BASE = "https://idemcore.net/r/";
const ASK_SYSTEM =
  "Write only the requested text for a Google Doc. Do not add a preamble, title, or explanation unless asked.";
const ASK_MODELS = [
  { id: "qwen3.8-27b-idna", label: "Qwen3.8 27B (recommended)", slow: false },
  { id: "qwen3.6-35b-a3b-idna", label: "Qwen3.6 35B (may time out)", slow: true },
  { id: "gpt-oss-120b", label: "gpt-oss-120b (often times out)", slow: true },
];

/** Retired model ids still sent by an already-open card; mapped to the default. */
const ASK_MODEL_ALIASES = { "qwen2.5-7b-instruct-q4": "qwen3.8-27b-idna" };

/** Workspace add-on actions are cut off at 30 s; everything (waits, retries, share, insert) must finish within this. */
const ASK_ACTION_BUDGET_SEC = 26;
/** Time kept back after a retry starts: a warm short answer (~6-8 s) plus the share call (~2 s). */
const ASK_RETRY_RESERVE_SEC = 10;
/** Skip the public share call (~2 s) if the answer arrives after this, so the insert still fits; the stamp keeps the receipt id. */
const ASK_SHARE_DEADLINE_SEC = 23;
/** Pause used when a warming_up 503 has no Retry-After. */
const ASK_RETRY_DEFAULT_WAIT_SEC = 5;
/** Upper bound on chat attempts in one click (first call + retries). */
const ASK_MAX_ATTEMPTS = 4;
const ASK_WARMING_MESSAGE =
  "The model is warming up. Wait about 30 seconds, then choose Ask and insert again. Nothing was billed.";
const ASK_UNAVAILABLE_MESSAGE =
  "This model is unavailable right now. Choose Qwen3.8 27B and try again.";

function resolveAskModel(modelId) {
  const id = String(modelId || "").trim();
  if (Object.prototype.hasOwnProperty.call(ASK_MODEL_ALIASES, id)) {
    return { model: ASK_MODEL_ALIASES[id], remappedFrom: id };
  }
  if (isAllowedAskModel(id)) return { model: id, remappedFrom: "" };
  return { model: ASK_DEFAULT_MODEL, remappedFrom: "" };
}

/** Parse a Retry-After header (seconds, or an HTTP date). Returns seconds or null. */
function parseRetryAfter(value, nowMs) {
  const raw = String(value == null ? "" : value).trim();
  if (!raw) return null;
  if (/^\d+(\.\d+)?$/.test(raw)) return Number(raw);
  const at = Date.parse(raw);
  if (isNaN(at)) return null;
  return Math.max(0, (at - (nowMs == null ? Date.now() : nowMs)) / 1000);
}

/** Is this API error the cold-start 503 that is worth one retry? */
function isWarmingUpError(status, apiCode) {
  if (Number(status) !== 503) return false;
  const code = String(apiCode || "");
  if (code === "model_unavailable") return false;
  return code === "" || code === "warming_up" || code === "service_unavailable";
}

/**
 * Decide whether to retry once after a 503 warming_up, and how long to wait first.
 * elapsedSec is time since the action started.
 */
function planWarmupRetry(opts) {
  const o = opts || {};
  if (Number(o.attempt || 1) >= ASK_MAX_ATTEMPTS) return { retry: false, waitSec: 0 };
  if (!isWarmingUpError(o.status, o.apiCode)) return { retry: false, waitSec: 0 };
  let hinted = o.retryAfterSec == null ? ASK_RETRY_DEFAULT_WAIT_SEC : Number(o.retryAfterSec);
  if (o.readySec != null && Number(o.readySec) >= 0) hinted = Math.min(hinted, Number(o.readySec));
  const waitSec = Math.max(0, hinted);
  // Retry only if the model should be ready early enough to answer and share inside the budget.
  if (Number(o.elapsedSec || 0) + waitSec + ASK_RETRY_RESERVE_SEC > ASK_ACTION_BUDGET_SEC) {
    return { retry: false, waitSec: 0 };
  }
  return { retry: true, waitSec: Math.round(waitSec * 10) / 10 };
}

/** Final user-facing message for a 503 after the retry (or with no retry). */
function askUnavailableMessage(apiCode, readySec) {
  if (String(apiCode || "") === "model_unavailable") return ASK_UNAVAILABLE_MESSAGE;
  const n = Number(readySec);
  if (readySec == null || isNaN(n) || n <= 0) return ASK_WARMING_MESSAGE;
  const rounded = Math.max(5, Math.ceil(n / 5) * 5);
  return "The model is warming up and should be ready in about " + rounded + " seconds. Choose Ask and insert again then. Nothing was billed.";
}

function isAllowedAskModel(modelId) {
  return ASK_MODELS.some((m) => m.id === String(modelId || ""));
}

function isSlowAskModel(modelId) {
  const found = ASK_MODELS.find((m) => m.id === String(modelId || ""));
  return Boolean(found && found.slow);
}

function timeoutWarning(modelId) {
  if (!isSlowAskModel(modelId)) return "";
  return "This model may not finish within the 30-second Docs limit. If it times out, try again or choose Qwen3.8 27B.";
}

function clipSelection(text, cap) {
  const limit = cap == null ? ASK_SELECTION_CAP : cap;
  const raw = String(text || "");
  if (raw.length <= limit) return { text: raw, truncated: false };
  return { text: raw.slice(0, limit), truncated: true };
}

function buildAskMessages(prompt, selectedText) {
  const messages = [{ role: "system", content: ASK_SYSTEM }];
  const selection = String(selectedText || "").trim();
  const question = String(prompt || "").trim();
  if (selection) {
    messages.push({
      role: "user",
      content:
        "Use the following selected text as context. Do not repeat it unless asked.\n\n---\n" +
        selection +
        "\n---\n\n" +
        question,
    });
  } else {
    messages.push({ role: "user", content: question });
  }
  return messages;
}

function siteShareUrl(shareId) {
  const text = String(shareId || "").trim();
  const match = text.match(/rshare_[0-9a-f]{32}/i);
  if (!match) return null;
  return ASK_VERIFY_BASE + match[0].toLowerCase();
}

function parseChatCompletion(body) {
  if (!body || typeof body !== "object") {
    throw new Error("The API did not return a chat response.");
  }
  const choice = Array.isArray(body.choices) ? body.choices[0] : null;
  const content = String((choice && choice.message && choice.message.content) || "").trim();
  if (!content) {
    throw new Error("The model returned an empty answer. Try a shorter prompt.");
  }
  const receipt = (body.idemcore && body.idemcore.receipt) || null;
  const receiptId = String((receipt && (receipt.receipt_id || receipt.receiptId)) || "").trim();
  if (!receiptId) {
    throw new Error("The API did not return a receipt for this answer.");
  }
  return {
    text: content,
    receipt,
    receiptId,
    model: String((receipt && (receipt.model || receipt.model_id)) || body.model || "").trim(),
    issuedAt: String((receipt && (receipt.issued_at || receipt.issuedAt)) || "").trim(),
  };
}

function parseShareResponse(body) {
  const shareId = String((body && (body.share_id || body.shareId)) || "").trim();
  if (!shareId) return { shareId: "", verifyUrl: null };
  return { shareId, verifyUrl: siteShareUrl(shareId) };
}

function chatRequestBody(model, messages) {
  return {
    model: resolveAskModel(model).model,
    messages,
    max_tokens: ASK_MAX_TOKENS,
    privacy: "hash_only",
  };
}


const ASK_RECEIPT_NOTE_EN =
  "The receipt confirms the text was produced by the model and not changed. It does not confirm the content is true. Check it before use.";
const ASK_RECEIPT_NOTE_VI =
  "Biên nhận xác nhận nội dung do model sinh ra và chưa bị sửa, không xác nhận nội dung đúng sự thật. Hãy kiểm tra trước khi dùng.";
const STAMP_COLOR = "#5f6368";
const STAMP_FONT_SIZE = 9;

function isVietnameseLocale(locale) {
  const s = String(locale || "")
    .toLowerCase()
    .replace("_", "-");
  return s === "vi" || s.startsWith("vi-");
}

function askReceiptNote(locale) {
  return isVietnameseLocale(locale) ? ASK_RECEIPT_NOTE_VI : ASK_RECEIPT_NOTE_EN;
}

function insertionMode(hasSelection, hasCursor) {
  if (hasSelection) return "after-selection";
  if (hasCursor) return "after-cursor";
  return "end";
}

module.exports = {
  ASK_DEFAULT_MODEL,
  ASK_MAX_TOKENS,
  ASK_SELECTION_CAP,
  ASK_FETCH_TIMEOUT_SEC,
  ASK_CONSOLE_URL,
  ASK_VERIFY_BASE,
  ASK_SYSTEM,
  ASK_MODELS,
  ASK_MODEL_ALIASES,
  ASK_ACTION_BUDGET_SEC,
  ASK_RETRY_RESERVE_SEC,
  ASK_RETRY_DEFAULT_WAIT_SEC,
  ASK_MAX_ATTEMPTS,
  ASK_SHARE_DEADLINE_SEC,
  ASK_WARMING_MESSAGE,
  ASK_UNAVAILABLE_MESSAGE,
  resolveAskModel,
  parseRetryAfter,
  isWarmingUpError,
  planWarmupRetry,
  askUnavailableMessage,
  ASK_RECEIPT_NOTE_EN,
  ASK_RECEIPT_NOTE_VI,
  STAMP_COLOR,
  STAMP_FONT_SIZE,
  isAllowedAskModel,
  isSlowAskModel,
  timeoutWarning,
  clipSelection,
  buildAskMessages,
  siteShareUrl,
  parseChatCompletion,
  parseShareResponse,
  chatRequestBody,
  isVietnameseLocale,
  askReceiptNote,
  insertionMode,
};
