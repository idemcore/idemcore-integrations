/**
 * Idemcore API key shapes accepted by api.idemcore.net (KEY_RE in the API).
 * New console keys are idc_live_…; legacy ick_… keys still work.
 * idc_test_ is reserved and is not accepted yet.
 */
const API_KEY_RE = /^(?:ick_|idc_live_)[A-Za-z0-9_-]{43}$/;

function looksLikeMaskedApiKey(key) {
  const s = String(key || "").trim();
  return /^(?:ick_|idc_)/.test(s) && /[…⋯]|\.{3}/.test(s);
}

function isIdemcoreApiKey(key) {
  return API_KEY_RE.test(String(key || "").trim());
}

function apiKeyError(key) {
  const s = String(key || "").trim();
  if (!s) return "Paste an Idemcore API key to save it.";
  if (looksLikeMaskedApiKey(s)) {
    return "That looks like the masked key ID from the console, not the full key. The full key is shown only once when you create it. Create a new key if you no longer have it.";
  }
  if (s.indexOf("idc_test_") === 0) {
    return "Test keys are not accepted yet. Paste a live key starting with idc_live_, or a legacy key starting with ick_.";
  }
  if (!isIdemcoreApiKey(s)) {
    return "That does not look like an Idemcore API key. Paste the full key (it starts with idc_live_ or ick_).";
  }
  return "";
}

module.exports = { API_KEY_RE, looksLikeMaskedApiKey, isIdemcoreApiKey, apiKeyError };
