const assert = require("node:assert/strict");
const { test } = require("node:test");
const app = require("../index.js");
const { operation: { perform: chat } } = require("../creates/chat.js");
const { normalizeMessages } = require("../creates/messages.js");
const { assertSafeBaseUrl } = require("../auth_url.js");
const { operation: { perform: verify } } = require("../creates/verify_receipt.js");

test("app registers chat and verify_receipt actions", () => {
  assert.equal(app.creates.chat.key, "chat");
  assert.equal(app.creates.verify_receipt.key, "verify_receipt");
  assert.equal(app.creates.chat.display.label, "Chat With Receipt");
  assert.equal(app.creates.verify_receipt.display.label, "Verify Receipt");
  assert.equal(app.authentication.type, "custom");
});

test("chat action returns receipt fields from a mocked SDK", async () => {
  class FakeClient {
    async chat() {
      return {
        text: "ok",
        receiptId: "rcpt_0123456789abcdef01234567",
        receipt: { receipt_id: "rcpt_0123456789abcdef01234567" },
        model: "demo",
        finishReason: "stop",
        usage: null,
        privacy: "hash_only",
      };
    }
  }
  const out = await chat({}, { authData: { apiKey: "ick_x" }, inputData: { messages: "hi" } }, { Idemcore: FakeClient });
  assert.equal(out.text, "ok");
  assert.equal(out.receipt_id, "rcpt_0123456789abcdef01234567");
});

test("verify action is offline", async () => {
  const receipt = { receipt_id: "rcpt_0123456789abcdef01234567", model_id: "demo", key_id: "k", issued_at: "t" };
  const out = await verify({}, { authData: {}, inputData: { receipt } }, {
    verifyReceipt: async () => ({ ok: true, errors: [] }),
  });
  assert.equal(out.ok, true);
  assert.equal(out.model, "demo");
});

test("chat wraps a plain prompt as a user message", () => {
  assert.deepEqual(normalizeMessages("hi"), [{ role: "user", content: "hi" }]);
  assert.deepEqual(normalizeMessages('[{"role":"user","content":"hi"}]'), [{ role: "user", content: "hi" }]);
});

test("assertSafeBaseUrl accepts the public API host and rejects other URLs", () => {
  assert.equal(assertSafeBaseUrl(""), "https://api.idemcore.net");
  assert.equal(assertSafeBaseUrl("https://api.idemcore.net"), "https://api.idemcore.net");
  assert.throws(() => assertSafeBaseUrl("http://api.idemcore.net"), /HTTPS/);
  assert.throws(() => assertSafeBaseUrl("https://example.com"), /api\.idemcore\.net/);
});

const zapierCore = require("zapier-platform-core");
const chatModule = require("../creates/chat.js");
const fakeZ = { errors: zapierCore.errors };

test("chat sends a default model, a max_tokens cap, a short timeout and no retries", async () => {
  let seenOpts; let seenCtor;
  class FakeClient {
    constructor(o) { seenCtor = o; }
    async chat(_m, o) { seenOpts = o; return { text: "ok", receiptId: "rcpt_0123456789abcdef01234567", receipt: {}, model: o.model, finishReason: "stop", usage: null, privacy: "hash_only" }; }
  }
  await chat(fakeZ, { authData: { apiKey: "idc_live_x" }, inputData: { messages: "hi", model: "" } }, { Idemcore: FakeClient });
  assert.equal(seenOpts.model, chatModule._internals.DEFAULT_MODEL);
  assert.equal(seenOpts.maxTokens, 512);
  assert.ok(seenCtor.timeout < 30000);
  assert.equal(seenCtor.maxRetries, 0);
  assert.equal(seenCtor.baseURL, "https://api.idemcore.net");
  await chat(fakeZ, { authData: { apiKey: "idc_live_x" }, inputData: { messages: "hi", model: "gpt-oss-120b", maxTokens: "100" } }, { Idemcore: FakeClient });
  assert.equal(seenOpts.model, "gpt-oss-120b");
  assert.equal(seenOpts.maxTokens, 100);
});

test("chat turns a client timeout into a retryable Zapier error", async () => {
  class SlowClient { async chat() { const e = new Error("connection failed: This operation was aborted"); e.name = "APIConnectionError"; throw e; } }
  await assert.rejects(
    chat(fakeZ, { authData: { apiKey: "idc_live_x" }, inputData: { messages: "hi" } }, { Idemcore: SlowClient }),
    (e) => e.name === "ThrottledError" && /starting up/.test(e.message),
  );
});

test("chat maps 503 warming_up with retry-after to ThrottledError with that delay", async () => {
  class WarmClient { async chat() { const e = new Error("model is warming up"); e.name = "ServiceUnavailableError"; e.status = 503; e.type = "warming_up"; e.headers = { "retry-after": "120" }; throw e; } }
  await assert.rejects(
    chat(fakeZ, { authData: { apiKey: "idc_live_x" }, inputData: { messages: "hi" } }, { Idemcore: WarmClient }),
    (e) => e.name === "ThrottledError" && JSON.parse(e.message).delay === 120,
  );
});

test("chat rejects an out-of-range maxTokens with a clear message", async () => {
  class C { async chat() { throw new Error("should not be called"); } }
  await assert.rejects(
    chat(fakeZ, { authData: { apiKey: "idc_live_x" }, inputData: { messages: "hi", maxTokens: "5000" } }, { Idemcore: C }),
    (e) => /1 to 2048/.test(e.message),
  );
  assert.ok(zapierCore.version);
});

const fs = require("node:fs");
const path = require("node:path");

test("chat model list uses current commercial models and no retired ids", () => {
  const chatDef = require("../creates/chat.js");
  const modelField = chatDef.operation.inputFields.find((f) => f.key === "model");
  assert.equal(chatModule._internals.DEFAULT_MODEL, "qwen3-30b-a3b-fp8");
  assert.equal(modelField.default, "qwen3-30b-a3b-fp8");
  assert.deepEqual(Object.keys(modelField.choices), [
    "qwen3-30b-a3b-fp8",
    "qwen3-coder-30b-a3b-fp8",
    "qwen3-vl-30b-a3b-fp8",
    "gpt-oss-120b",
  ]);
  assert.equal(chatDef.operation.sample.model, "qwen3-30b-a3b-fp8");
  const root = path.join(__dirname, "..");
  const retired = ["qwen3.8-" + "27b-idna", "qwen2.5-" + "7b-instruct-q4", "qwen3.6-" + "35b-a3b-idna", "mistral-" + "5-nano", "glm-" + "5.3-flash"];
  const files = [];
  const walk = (dir) => {
    for (const ent of fs.readdirSync(dir, { withFileTypes: true })) {
      if (ent.name === "node_modules" || ent.name === "build") continue;
      const full = path.join(dir, ent.name);
      if (ent.isDirectory()) walk(full);
      else files.push(full);
    }
  };
  walk(root);
  for (const file of files) {
    if (file.endsWith(".png")) continue;
    const text = fs.readFileSync(file, "utf8");
    assert.equal(retired.some((id) => text.includes(id)), false, file);
  }
});
