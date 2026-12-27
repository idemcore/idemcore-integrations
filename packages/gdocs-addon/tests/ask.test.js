const assert = require("node:assert/strict");
const { test } = require("node:test");
const { readFileSync } = require("node:fs");
const { join } = require("node:path");
const ask = require("../src/ask.js");
const { publicShareUrl } = require("../src/stamp.js");

const root = join(__dirname, "..");
const code = readFileSync(join(root, "Code.gs"), "utf8");
const manifest = JSON.parse(readFileSync(join(root, "appsscript.json"), "utf8"));

test("default model, token cap, and selection cap match the approved plan", () => {
  assert.equal(ask.ASK_DEFAULT_MODEL, "qwen3-30b-a3b-fp8");
  assert.equal(ask.ASK_MAX_TOKENS, 512);
  assert.equal(ask.ASK_SELECTION_CAP, 2000);
  assert.equal(ask.ASK_FETCH_TIMEOUT_SEC, 28);
});

test("Code.gs mirrors the Ask helpers and does not enable tools", () => {
  assert.match(code, /function askAndInsert/);
  assert.match(code, /function buildAskMessages_/);
  assert.equal(code.includes(ask.ASK_DEFAULT_MODEL), true);
  assert.match(code, /max_tokens:\s*ASK_MAX_TOKENS/);
  assert.match(code, /privacy:\s*'hash_only'/);
  assert.doesNotMatch(code, /\btools\s*:/);
  assert.doesNotMatch(code, /stream:\s*true/);
  assert.doesNotMatch(code, /\bModal\b/i);
  assert.doesNotMatch(code, /\bVast\b/i);
  assert.doesNotMatch(code, /ick_[A-Za-z0-9]{8,}/);
});

test("buildAskMessages uses a short system prompt and optional selection context", () => {
  const plain = ask.buildAskMessages("Write a one-line intro.", "");
  assert.equal(plain[0].role, "system");
  assert.match(plain[0].content, /Google Doc/);
  assert.deepEqual(plain[1], { role: "user", content: "Write a one-line intro." });

  const withCtx = ask.buildAskMessages("Summarise this.", "A long vendor memo.");
  assert.match(withCtx[1].content, /selected text as context/);
  assert.match(withCtx[1].content, /A long vendor memo/);
  assert.match(withCtx[1].content, /Summarise this/);
});

test("clipSelection caps context and flags truncation", () => {
  const short = ask.clipSelection("hello");
  assert.equal(short.truncated, false);
  assert.equal(short.text, "hello");
  const long = ask.clipSelection("x".repeat(ask.ASK_SELECTION_CAP + 25));
  assert.equal(long.truncated, true);
  assert.equal(long.text.length, ask.ASK_SELECTION_CAP);
});

test("slow models get a timeout warning; the default model does not", () => {
  assert.equal(ask.isSlowAskModel(ask.ASK_DEFAULT_MODEL), false);
  assert.equal(ask.timeoutWarning(ask.ASK_DEFAULT_MODEL), "");
  assert.equal(ask.isSlowAskModel("qwen3-coder-30b-a3b-fp8"), true);
  assert.equal(ask.isSlowAskModel("qwen3-vl-30b-a3b-fp8"), true);
  assert.match(ask.timeoutWarning("qwen3-vl-30b-a3b-fp8"), /30-second Docs limit/);
  assert.doesNotMatch(ask.timeoutWarning("qwen3-vl-30b-a3b-fp8"), /Qwen2\.5 7B/);
  assert.equal(ask.isAllowedAskModel("not-a-model"), false);
  assert.equal(ask.chatRequestBody("not-a-model", []).model, ask.ASK_DEFAULT_MODEL);
  assert.equal(ask.chatRequestBody(ask.ASK_DEFAULT_MODEL, []).privacy, "hash_only");
  assert.equal(ask.chatRequestBody(ask.ASK_DEFAULT_MODEL, []).max_tokens, 512);
});

test("the retired 7B model is no longer offered and is mapped to the default model", () => {
  assert.equal(ask.ASK_MODELS.some((m) => m.id === "qwen2.5-7b-instruct-q4"), false);
  assert.equal(ask.isAllowedAskModel("qwen2.5-7b-instruct-q4"), false);
  assert.deepEqual(ask.resolveAskModel("qwen2.5-7b-instruct-q4"), {
    model: "qwen3-30b-a3b-fp8",
    remappedFrom: "qwen2.5-7b-instruct-q4",
  });
  assert.deepEqual(ask.resolveAskModel(""), { model: "qwen3-30b-a3b-fp8", remappedFrom: "" });
  assert.deepEqual(ask.resolveAskModel("qwen3-vl-30b-a3b-fp8"), { model: "qwen3-vl-30b-a3b-fp8", remappedFrom: "" });
  assert.equal(ask.chatRequestBody("qwen2.5-7b-instruct-q4", []).model, "qwen3-30b-a3b-fp8");
  assert.doesNotMatch(code, /id: 'qwen2\.5-7b-instruct-q4'/);
  assert.match(code, /ASK_MODEL_ALIASES = \{ 'qwen2\.5-7b-instruct-q4': 'qwen3-30b-a3b-fp8' \}/);
});

test("Retry-After parsing accepts seconds and HTTP dates", () => {
  assert.equal(ask.parseRetryAfter("30"), 30);
  assert.equal(ask.parseRetryAfter(" 12 "), 12);
  assert.equal(ask.parseRetryAfter(""), null);
  assert.equal(ask.parseRetryAfter(null), null);
  assert.equal(ask.parseRetryAfter("soon"), null);
  const now = Date.parse("2026-11-30T10:00:00Z");
  assert.equal(ask.parseRetryAfter("Mon, 30 Nov 2026 10:00:20 GMT", now), 20);
});

test("warm-up retries wait for Retry-After only when the answer still fits in the 26 s budget", () => {
  const w = (o) => ask.planWarmupRetry({ status: 503, apiCode: "warming_up", attempt: 1, ...o });
  assert.ok(ask.ASK_ACTION_BUDGET_SEC <= 26);
  assert.ok(ask.ASK_SHARE_DEADLINE_SEC < ask.ASK_ACTION_BUDGET_SEC);
  // Measured live (API v97, 30 Nov): 503 warming_up after ~3.5 s; retry-after counts down 30, 26, 23 ... 12.
  // Fully cold (retry-after 30): no point waiting past the budget, so the friendly message comes back at ~4 s.
  assert.equal(w({ retryAfterSec: 30, readySec: 33, elapsedSec: 4.4 }).retry, false);
  // Nearly ready: wait the hint, then retry inside the same click.
  assert.deepEqual(w({ retryAfterSec: 12, readySec: 12, elapsedSec: 3.5 }), { retry: true, waitSec: 12 });
  assert.ok(3.5 + 12 + ask.ASK_RETRY_RESERVE_SEC <= ask.ASK_ACTION_BUDGET_SEC);
  // The smaller of retry-after and estimated_ready_seconds wins.
  assert.deepEqual(w({ retryAfterSec: 9, readySec: 6, elapsedSec: 3.5 }), { retry: true, waitSec: 6 });
  // No Retry-After: default short pause.
  assert.deepEqual(w({ elapsedSec: 3.5 }), { retry: true, waitSec: ask.ASK_RETRY_DEFAULT_WAIT_SEC });
  // A second (or third) retry is allowed while it fits...
  assert.equal(w({ retryAfterSec: 5, elapsedSec: 10, attempt: 2 }).retry, true);
  // ...but not past the budget or the attempt cap.
  assert.equal(w({ retryAfterSec: 5, elapsedSec: 12, attempt: 2 }).retry, false);
  assert.equal(w({ retryAfterSec: 0, elapsedSec: 1, attempt: ask.ASK_MAX_ATTEMPTS }).retry, false);
  // model_unavailable and other errors are not retried.
  assert.equal(ask.planWarmupRetry({ status: 503, apiCode: "model_unavailable", retryAfterSec: 300, elapsedSec: 1, attempt: 1 }).retry, false);
  assert.equal(ask.planWarmupRetry({ status: 500, apiCode: "", elapsedSec: 1, attempt: 1 }).retry, false);
  assert.equal(ask.planWarmupRetry({ status: 429, apiCode: "", elapsedSec: 1, attempt: 1 }).retry, false);
  // Messages.
  assert.match(ask.askUnavailableMessage("warming_up"), /warming up/);
  assert.match(ask.askUnavailableMessage("warming_up", 33), /about 35 seconds/);
  assert.match(ask.askUnavailableMessage("warming_up", 2), /about 5 seconds/);
  assert.match(ask.askUnavailableMessage("model_unavailable", 300), /Qwen3 30B-A3B/);
});

test("Code.gs mirrors the warm-up retry and model mapping", () => {
  for (const name of ["resolveAskModel_", "parseRetryAfter_", "isWarmingUpError_", "planWarmupRetry_", "askUnavailableMessage_", "headerValue_"]) {
    assert.match(code, new RegExp("function " + name + "\\("));
  }
  for (const [k, v] of [["ASK_ACTION_BUDGET_SEC", ask.ASK_ACTION_BUDGET_SEC], ["ASK_RETRY_RESERVE_SEC", ask.ASK_RETRY_RESERVE_SEC], ["ASK_RETRY_DEFAULT_WAIT_SEC", ask.ASK_RETRY_DEFAULT_WAIT_SEC], ["ASK_MAX_ATTEMPTS", ask.ASK_MAX_ATTEMPTS], ["ASK_SHARE_DEADLINE_SEC", ask.ASK_SHARE_DEADLINE_SEC]]) {
    assert.match(code, new RegExp("var " + k + " = " + v + ";"));
  }
  assert.equal(code.includes(ask.ASK_WARMING_MESSAGE), true);
  assert.equal(code.includes(ask.ASK_UNAVAILABLE_MESSAGE), true);
  assert.match(code, /Utilities\.sleep\(/);
  assert.match(code, /for \(var attempt = 1; attempt <= ASK_MAX_ATTEMPTS; attempt\+\+\)/);
  assert.match(code, /apiErr\.readySec = /);
  assert.doesNotMatch(code, /while \(chatBody/);
  assert.match(code, /> ASK_SHARE_DEADLINE_SEC\)/);
  assert.match(code, /apiErr\.retryAfterSec = parseRetryAfter_\(headerValue_\(res, 'retry-after'\)\)/);
});

test("parseChatCompletion reads the answer and receipt; parseShareResponse builds the site verify URL", () => {
  const shareId = "rshare_" + "ab".repeat(16);
  const parsed = ask.parseChatCompletion({
    model: "qwen3-30b-a3b-fp8",
    choices: [{ message: { role: "assistant", content: "Red, yellow and blue." } }],
    idemcore: {
      receipt: {
        receipt_id: "rcpt_0123456789abcdef01234567",
        model: "qwen3-30b-a3b-fp8",
        issued_at: "2026-11-26T00:00:00.000Z",
      },
    },
  });
  assert.equal(parsed.text, "Red, yellow and blue.");
  assert.equal(parsed.receiptId, "rcpt_0123456789abcdef01234567");
  const share = ask.parseShareResponse({ share_id: shareId });
  assert.equal(share.verifyUrl, "https://idemcore.net/r/" + shareId);
  assert.equal(ask.siteShareUrl(shareId), share.verifyUrl);
  assert.equal(ask.parseShareResponse({}).verifyUrl, null);
  assert.throws(() => ask.parseChatCompletion({ choices: [{ message: { content: "  " } }] }), /empty answer/);
  assert.throws(() => ask.parseChatCompletion({ choices: [{ message: { content: "Hi" } }] }), /receipt/);
});

test("site share URLs and stamp.js agree on the public verify link", () => {
  const shareId = "rshare_" + "cd".repeat(16);
  assert.equal(publicShareUrl(shareId), "https://idemcore.net/r/" + shareId);
  assert.equal(
    publicShareUrl("https://api.idemcore.net/v1/public/receipts/" + shareId),
    "https://idemcore.net/r/" + shareId,
  );
  assert.equal(publicShareUrl("https://idemcore.net/r/" + shareId), "https://idemcore.net/r/" + shareId);
});

test("manifest name and scopes are unchanged; console links are allowed", () => {
  assert.equal(manifest.addOns.common.name, "Idemcore Receipt Stamp");
  assert.deepEqual(manifest.oauthScopes, [
    "https://www.googleapis.com/auth/documents.currentonly",
    "https://www.googleapis.com/auth/script.external_request",
    "https://www.googleapis.com/auth/script.locale",
  ]);
  assert.ok(manifest.addOns.common.openLinkUrlPrefixes.includes("https://console.idemcore.net/"));
  assert.ok(manifest.addOns.common.openLinkUrlPrefixes.includes("https://idemcore.net/"));
  assert.deepEqual(manifest.urlFetchWhitelist, ["https://api.idemcore.net/"]);
});

test("Code.gs only links to idemcore.net hosts", () => {
  const urls = [...code.matchAll(/https:\/\/[^\s'"`]+/g)].map((m) => m[0]);
  assert.ok(urls.length > 0);
  for (const url of urls) {
    assert.match(
      url,
      /^https:\/\/((api|console)\.)?idemcore\.net(\/|$)/,
      `unexpected URL in Code.gs: ${url}`,
    );
  }
});

test("insertion prefers a selection, then the cursor, then the end of the document", () => {
  assert.equal(ask.insertionMode(true, true), "after-selection");
  assert.equal(ask.insertionMode(true, false), "after-selection");
  assert.equal(ask.insertionMode(false, true), "after-cursor");
  assert.equal(ask.insertionMode(false, false), "end");
  assert.match(code, /function insertionMode_/);
  assert.match(code, /function getLastSelectedParagraph_/);
  assert.match(code, /getLastSelectedParagraph_\(doc\) \|\| getCursorParagraph_\(doc\)/);
  assert.match(code, /parent\.insertParagraph\(index \+ 2, ''\)/);
});

test("the receipt stamp is its own smaller grey italic paragraph after a blank line", () => {
  assert.match(code, /function styleStampParagraph_/);
  assert.equal(code.includes("setFontSize(STAMP_FONT_SIZE)") || code.includes("setFontSize(9)"), true);
  assert.match(code, /STAMP_COLOR = '#5f6368'/);
  assert.match(code, /STAMP_FONT_SIZE = 9/);
  assert.match(code, /setItalic\(true\)/);
  assert.match(code, /styleStampParagraph_\(inserted\.stampPara\)/);
  assert.doesNotMatch(code, /inserted\.stampPara\.setForegroundColor\('#1a1a1a'\)/);
});

test("Ask sidebar includes the receipt meaning note in English and Vietnamese", () => {
  assert.equal(
    ask.askReceiptNote("en"),
    ask.ASK_RECEIPT_NOTE_EN,
  );
  assert.equal(ask.askReceiptNote("vi"), ask.ASK_RECEIPT_NOTE_VI);
  assert.equal(ask.askReceiptNote("vi-VN"), ask.ASK_RECEIPT_NOTE_VI);
  assert.equal(ask.isVietnameseLocale("vi"), true);
  assert.equal(ask.isVietnameseLocale("en"), false);
  assert.match(code, /function addAskReceiptNote_/);
  assert.equal(code.includes(ask.ASK_RECEIPT_NOTE_EN), true);
  assert.equal(code.includes(ask.ASK_RECEIPT_NOTE_VI), true);
  assert.match(code, /right after the selected paragraph/);
});
