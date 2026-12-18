const assert = require("node:assert/strict");
const { test } = require("node:test");
const { readFileSync } = require("node:fs");
const { join } = require("node:path");
const { API_KEY_RE, isIdemcoreApiKey, looksLikeMaskedApiKey, apiKeyError } = require("../src/apikey.js");

const code = readFileSync(join(__dirname, "..", "Code.gs"), "utf8");
const body43 = "A".repeat(43);

test("API accepts idc_live_ and legacy ick_ keys with a 43-character body", () => {
  assert.equal(isIdemcoreApiKey("ick_" + body43), true);
  assert.equal(isIdemcoreApiKey("idc_live_" + body43), true);
  assert.equal(API_KEY_RE.test("idc_test_" + body43), false);
  assert.equal(isIdemcoreApiKey("idc_test_" + body43), false);
  assert.equal(isIdemcoreApiKey("idc_live_" + body43.slice(1)), false);
  assert.equal(isIdemcoreApiKey(""), false);
});

test("masked console IDs are rejected with a clear explanation", () => {
  assert.equal(looksLikeMaskedApiKey("idc_live_zwoh…elgQ"), true);
  assert.equal(looksLikeMaskedApiKey("idc_live_zwoh...elgQ"), true);
  assert.equal(looksLikeMaskedApiKey("ick_AbCdEfGh…wxYZ"), true);
  assert.equal(looksLikeMaskedApiKey("idc_live_" + body43), false);
  assert.match(apiKeyError("idc_live_zwoh…elgQ"), /masked key ID/);
  assert.match(apiKeyError("idc_test_" + body43), /Test keys are not accepted/);
  assert.match(apiKeyError("nope"), /idc_live_ or ick_/);
  assert.equal(apiKeyError("idc_live_" + body43), "");
});

test("Code.gs accepts the same prefixes and does not require ick_ only", () => {
  assert.match(code, /function isIdemcoreApiKey_/);
  assert.match(code, /idc_live_/);
  assert.match(code, /function apiKeyError_/);
  assert.match(code, /looksLikeMaskedApiKey_/);
  assert.doesNotMatch(code, /key\.indexOf\('ick_'\) !== 0/);
  assert.match(code, /idc_live_… or ick_…/);
});
