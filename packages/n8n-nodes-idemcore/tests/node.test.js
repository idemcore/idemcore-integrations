const assert = require("node:assert/strict");
const { test } = require("node:test");
const { runOperation } = require("../nodes/Idemcore/Idemcore.node.js");

test("chat returns text and a receipt from the SDK client", async () => {
  const receipt = { receipt_id: "rcpt_0123456789abcdef01234567", model_id: "demo" };
  class FakeClient {
    constructor(opts) { this.opts = opts; }
    async chat(messages, options) {
      assert.equal(this.opts.apiKey, "ick_test");
      assert.equal(messages[0].content, "hello");
      assert.equal(options.privacy, "hash_only");
      return {
        text: "hi",
        receiptId: receipt.receipt_id,
        receipt,
        model: "demo",
        finishReason: "stop",
        usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
        privacy: "hash_only",
      };
    }
  }
  const out = await runOperation({
    operation: "chat",
    messages: "hello",
    credentials: { apiKey: "ick_test" },
  }, { Idemcore: FakeClient });
  assert.equal(out.text, "hi");
  assert.equal(out.receipt_id, receipt.receipt_id);
  assert.equal(out.receipt, receipt);
});

test("verify uses offline verifyReceipt and needs no API key", async () => {
  const receipt = {
    receipt_id: "rcpt_0123456789abcdef01234567",
    model_id: "demo",
    key_id: "ed25519:abcd",
    issued_at: "2026-01-01T00:00:00.000Z",
  };
  const out = await runOperation({
    operation: "verify",
    receipt: { receipt },
  }, {
    verifyReceipt: async (r) => {
      assert.equal(r.receipt_id, receipt.receipt_id);
      return { ok: true, errors: [] };
    },
  });
  assert.equal(out.ok, true);
  assert.equal(out.model, "demo");
  assert.equal(out.key_id, "ed25519:abcd");
});
