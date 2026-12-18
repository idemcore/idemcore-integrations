import assert from "node:assert/strict";
import { test } from "node:test";
import { parseReceiptLink } from "@idemcore/verify-lib";
import { evaluateInput } from "../src/evaluate.js";
import { vectors, vectorsR1, vectorsR2 } from "../../verify-lib/tests/fixtures.js";

test("pasted r2 receipt JSON is valid with the official public JWK", async () => {
  const report = await evaluateInput(JSON.stringify({ receipt: vectorsR2.receipt, log: vectorsR1.log }), {
    keysText: JSON.stringify(vectorsR2.public_jwk),
  });
  assert.equal(report.ok, true);
  assert.equal(report.headline.valid, true);
  assert.equal(report.headline.model, vectorsR2.receipt.model_id);
  assert.equal(report.headline.key_id, vectorsR2.receipt.key_id);
  assert.equal(report.headline.issued_at, vectorsR2.receipt.issued_at);
  assert.equal(report.headline.receipt_id, vectorsR2.receipt.receipt_id);
});

test("pasted tampered receipt is invalid", async () => {
  const report = await evaluateInput(JSON.stringify(vectors.receipts.tampered), {
    keysText: JSON.stringify({ keys: vectors.keys }),
  });
  assert.equal(report.ok, false);
  assert.equal(report.headline.valid, false);
  assert.ok(report.headline.errors.length > 0);
  assert.equal(report.headline.model, vectors.receipts.tampered.model_id);
  assert.ok(report.headline.issued_at);
  assert.ok(report.headline.key_id);
});

test("empty input asks for JSON or a link", async () => {
  const report = await evaluateInput("  ");
  assert.equal(report.ok, false);
  assert.match(report.error, /Paste a receipt/);
});

test("receipt link fetch: 401 tells the user to paste JSON", async () => {
  const id = "rcpt_0123456789abcdef01234567";
  const report = await evaluateInput(`https://api.idemcore.net/v1/receipts/${id}`, {
    fetchImpl: async () => ({ ok: false, status: 401, json: async () => ({}) }),
  });
  assert.equal(report.ok, false);
  assert.match(report.error, /Paste the receipt JSON/);
});

test("receipt link fetch: returns a wrapped receipt and checks it", async () => {
  const id = vectorsR2.receipt.receipt_id;
  const report = await evaluateInput(`https://api.idemcore.net/v1/receipts/${id}`, {
    keysText: JSON.stringify(vectorsR2.public_jwk),
    fetchImpl: async (url) => {
      assert.equal(url, `https://api.idemcore.net/v1/receipts/${id}`);
      return { ok: true, status: 200, json: async () => ({ receipt: vectorsR2.receipt, log_text: vectorsR1.log }) };
    },
  });
  assert.equal(report.ok, true);
  assert.equal(report.headline.receipt_id, id);
  assert.equal(report.headline.model, vectorsR2.receipt.model_id);
});

test("parseReceiptLink used by the popup covers /log URLs", () => {
  const parsed = parseReceiptLink("https://api.idemcore.net/v1/receipts/rcpt_0123456789abcdef01234567/log");
  assert.equal(parsed.includeLog, true);
});

test("public share fetch: mocked 200 verifies the receipt", async () => {
  const shareId = "rshare_" + "cd".repeat(16);
  const report = await evaluateInput(`https://api.idemcore.net/v1/public/receipts/${shareId}`, {
    keysText: JSON.stringify(vectorsR2.public_jwk),
    fetchImpl: async (url) => {
      assert.equal(url, `https://api.idemcore.net/v1/public/receipts/${shareId}`);
      return {
        ok: true,
        status: 200,
        json: async () => ({ public: true, receipt: vectorsR2.receipt, log_text: vectorsR1.log }),
      };
    },
  });
  assert.equal(report.ok, true);
  assert.equal(report.headline.receipt_id, vectorsR2.receipt.receipt_id);
  assert.equal(report.headline.model, vectorsR2.receipt.model_id);
});

test("public share fetch: 404 tells the user to paste JSON (no API key asked)", async () => {
  const shareId = "rshare_" + "ef".repeat(16);
  const report = await evaluateInput(`https://idemcore.net/r/${shareId}`, {
    fetchImpl: async () => ({ ok: false, status: 404, json: async () => ({}) }),
  });
  assert.equal(report.ok, false);
  assert.match(report.error, /public share was not found/);
  assert.doesNotMatch(report.error, /receipts:read/);
});

test("pretty public share URL is rewritten to the API public path", () => {
  const shareId = "rshare_" + "aa".repeat(16);
  const parsed = parseReceiptLink(`https://www.idemcore.net/r/${shareId}`);
  assert.equal(parsed.ok, true);
  assert.equal(parsed.kind, "public-share");
  assert.equal(parsed.url, `https://api.idemcore.net/v1/public/receipts/${shareId}`);
});
