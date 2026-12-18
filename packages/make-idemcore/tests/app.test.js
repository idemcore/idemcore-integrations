const assert = require("node:assert/strict");
const { test } = require("node:test");
const { readFileSync } = require("node:fs");
const { join } = require("node:path");
const { wrapMessages } = require("../functions/wrapMessages.js");
const { buildMessages } = require("../functions/buildMessages.js");
const { unwrapReceipt } = require("../functions/unwrapReceipt.js");
const { safeApiPath } = require("../functions/safeApiPath.js");

const app = JSON.parse(readFileSync(join(__dirname, "..", "make-app.json"), "utf8"));

test("defines chat, verify, public share, and universal modules", () => {
  const names = app.modules.map((m) => m.name).sort();
  assert.deepEqual(names, ["chat", "getPublicShare", "makeApiCall", "verifyReceipt"]);
});

test("base holds authorization, error handling, and log sanitization", () => {
  assert.equal(app.base.baseUrl, "https://api.idemcore.net");
  assert.equal(app.base.headers.authorization, "Bearer {{connection.apiKey}}");
  assert.match(app.base.response.error.message, /\[\{\{statusCode\}\}\]/);
  assert.match(app.base.response.error.message, /body\.error\.message/);
  assert.deepEqual(app.base.log.sanitize, ["request.headers.authorization"]);
});

test("connection has error handling, no editable Base URL, and API key help text", () => {
  const c = app.connections[0];
  assert.equal(c.parameters.length, 1);
  assert.equal(c.parameters[0].name, "apiKey");
  assert.equal(c.parameters[0].label, "API key");
  assert.ok(c.parameters[0].help);
  assert.match(c.api.response.error.message, /\[\{\{statusCode\}\}\]/);
  assert.equal(c.api.url, "https://api.idemcore.net/v1/models");
});

test("all module inputs sit in expect (mappable) and static parameters are empty", () => {
  for (const m of app.modules) {
    assert.deepEqual(m.parameters, [], m.name);
    assert.ok(Array.isArray(m.expect) && m.expect.length > 0, m.name);
    const names = m.expect.map((p) => p.name);
    assert.ok(!names.includes("baseUrl"), m.name);
  }
});

test("module labels, descriptions, crud, and groups follow the review", () => {
  const byName = Object.fromEntries(app.modules.map((m) => [m.name, m]));
  assert.equal(byName.chat.label, "Create a chat completion");
  assert.equal(byName.verifyReceipt.label, "Verify a receipt");
  assert.equal(byName.getPublicShare.label, "Get a public share");
  assert.equal(byName.makeApiCall.label, "Make an API call");
  assert.match(byName.chat.description, /^Sends a chat request/);
  assert.match(byName.verifyReceipt.description, /^Verifies a signed receipt/);
  assert.match(byName.getPublicShare.description, /^Retrieves an opt-in public receipt share/);
  assert.equal(byName.chat.crud, "create");
  assert.equal(byName.getPublicShare.crud, "read");
  const other = app.groups.find((g) => g.label === "Other");
  assert.deepEqual(other.modules, ["makeApiCall"]);
});

test("chat uses a relative URL, model RPC, uinteger max tokens, and returns the full body plus text", () => {
  const chat = app.modules.find((m) => m.name === "chat");
  assert.equal(chat.communication.url, "/v1/chat/completions");
  assert.equal(chat.communication.method, "POST");
  assert.equal(chat.communication.timeout, 180000);
  assert.ok(!chat.communication.headers.Authorization);
  const model = chat.expect.find((p) => p.name === "model");
  assert.equal(model.type, "select");
  assert.equal(model.options, "rpc://listModels");
  assert.equal(chat.expect.find((p) => p.name === "max_tokens").type, "uinteger");
  assert.equal(chat.communication.body.messages, "{{buildMessages(parameters.prompt, parameters.messages)}}");
  const out = chat.communication.response.output;
  assert.equal(out["{{...}}"], "{{body}}");
  assert.equal(out.text, "{{body.choices[1].message.content}}");
  assert.match(out.idemcore.receipt.issued_at, /parseDate/);
  assert.ok(chat.interface.some((i) => i.name === "text"));
  assert.equal(chat.interface.find((i) => i.name === "idemcore").spec.find((s) => s.name === "receipt").type, "collection");
});

test("listModels RPC iterates GET /v1/models with a limit", () => {
  const rpc = app.rpcs.find((r) => r.name === "listModels");
  assert.equal(rpc.api.url, "/v1/models");
  assert.equal(rpc.api.response.limit, 100);
  assert.equal(rpc.api.response.iterate, "{{body.data}}");
  assert.equal(rpc.api.response.output.value, "{{item.id}}");
});

test("buildMessages prefers a messages array and wraps a prompt", () => {
  assert.deepEqual(buildMessages("hi", null), [{ role: "user", content: "hi" }]);
  assert.deepEqual(buildMessages("ignored", [{ role: "user", content: "hi" }]), [{ role: "user", content: "hi" }]);
  assert.deepEqual(buildMessages("", '[{"role":"user","content":"hi"}]'), [{ role: "user", content: "hi" }]);
  assert.throws(() => buildMessages("", null));
});

test("wrapMessages still wraps a prompt and parses a JSON array", () => {
  assert.deepEqual(wrapMessages("hi"), [{ role: "user", content: "hi" }]);
  assert.deepEqual(wrapMessages('[{"role":"user","content":"hi"}]'), [{ role: "user", content: "hi" }]);
  assert.deepEqual(wrapMessages([{ role: "user", content: "hi" }]), [{ role: "user", content: "hi" }]);
});

test("verifyReceipt returns the API body and unwraps a mapped receipt", () => {
  const v = app.modules.find((m) => m.name === "verifyReceipt");
  assert.equal(v.communication.url, "/v1/receipts/verify");
  assert.equal(v.communication.body.receipt, "{{unwrapReceipt(parameters.receipt)}}");
  assert.equal(v.communication.response.output, "{{body}}");
  assert.ok(!v.communication.headers.Authorization);
  const levels = v.interface.find((i) => i.name === "levels");
  assert.equal(levels.type, "collection");
  const receipt = { receipt_id: "rcpt_x", receipt_version: "r2", signature: "s" };
  assert.deepEqual(unwrapReceipt(receipt), receipt);
  assert.deepEqual(unwrapReceipt({ idemcore: { receipt } }), receipt);
  assert.deepEqual(unwrapReceipt({ receipt }), receipt);
  assert.deepEqual(unwrapReceipt(JSON.stringify(receipt)), receipt);
});

test("public share has no connection, a relative URL, and returns the full body", () => {
  const pub = app.modules.find((m) => m.name === "getPublicShare");
  assert.equal(pub.connection, null);
  assert.equal(pub.communication.url, "/v1/public/receipts/{{parameters.share_id}}");
  assert.ok(!pub.communication.headers || !pub.communication.headers.Authorization);
  assert.equal(pub.communication.response.output["{{...}}"], "{{body}}");
  assert.equal(pub.expect[0].label, "Public share ID");
  assert.equal(pub.interface.find((i) => i.name === "receipt").type, "collection");
  const shareOut = pub.communication.response.output.share;
  assert.equal(shareOut["{{...}}"], "{{body.share}}");
  assert.match(shareOut.expires_at, /parseDate\(body\.share\.expires_at;/);
  assert.match(shareOut.expires_at, /if\(body\.share\.expires_at;/);
  const expires = pub.interface.find((i) => i.name === "share").spec.find((s) => s.name === "expires_at");
  assert.equal(expires.type, "date");
  assert.equal(expires.label, "Expires at");
});

test("user-facing text uses US English and completion ID is labeled", () => {
  const raw = JSON.stringify(app);
  assert.equal(raw.includes("organisation"), false);
  assert.equal(raw.includes("Organisation"), false);
  const v = app.modules.find((m) => m.name === "verifyReceipt");
  const help = v.expect.find((p) => p.name === "log_text").help;
  assert.match(help, /organization/);
  const chat = app.modules.find((m) => m.name === "chat");
  assert.equal(chat.interface.find((i) => i.name === "id").label, "Completion ID");
});

test("makeApiCall is a universal module on the shared host with GET and POST only", () => {
  const m = app.modules.find((mod) => mod.name === "makeApiCall");
  assert.equal(m.type, "universal");
  assert.equal(m.communication.url, "{{safeApiPath(parameters.url)}}");
  assert.ok(!String(m.communication.url).includes("connection.baseUrl"));
  assert.ok(!m.communication.headers.Authorization);
  assert.ok(!m.communication.log);
  const methods = m.expect.find((x) => x.name === "method").options.map((o) => o.value);
  assert.deepEqual(methods, ["GET", "POST"]);
  assert.equal(m.expect.find((x) => x.name === "qs").label, "Query string");
});

test("no module repeats authorization or log.sanitize", () => {
  for (const m of app.modules) {
    const headers = (m.communication && m.communication.headers) || {};
    assert.ok(!headers.Authorization, m.name);
    assert.ok(!headers.authorization, m.name);
    assert.ok(!m.communication.log, m.name);
  }
});

test("safeApiPath accepts /v1/ paths and rejects other hosts or prefixes", () => {
  assert.equal(safeApiPath("/v1/models"), "/v1/models");
  assert.equal(safeApiPath("v1/models"), "/v1/models");
  assert.equal(safeApiPath("https://api.idemcore.net/v1/models"), "/v1/models");
  assert.throws(() => safeApiPath("/v2/models"));
  assert.throws(() => safeApiPath("https://example.com/v1/models"));
  assert.throws(() => safeApiPath("//evil.example/v1/models"));
  assert.throws(() => safeApiPath("/v1/../secret"));
});
