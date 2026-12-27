import { afterEach, describe, expect, it } from "vitest";
import { generateKeyPairSync, sign as cryptoSign } from "node:crypto";
import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

import {
  FallbackPortkeyLogger,
  PortkeyFeedbackClient,
  IdemcoreAPIError,
  IdemcoreConfigError,
  IdemcorePortkeyClient,
  IdemcoreReceiptError,
  ReceiptLedger,
  buildFeedback,
  canonicalPayloadPath,
  canonicalReceiptBytes,
  classifyTarget,
  computeReceiptSha256,
  createIdemcorePortkeyClient,
  metadataHeaderValue,
  newTraceId,
  recordReceiptInPortkey,
  redactedReceipt,
  sanitizeMetadata,
  verifyReceipt,
  IDEMCORE_MODELS,
} from "../src/index.js";
import createDefault from "../src/index.js";

const TEST_KEY = "test-idemcore-placeholder-value";
const TEST_PK = "test-portkey-placeholder-value";
const UUID_RE = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/;
type Call = { url: string; init: RequestInit; headers: Record<string, string>; body: Record<string, any> };
const tmpDirs: string[] = [];
const savedEnv: Record<string, string | undefined> = {};

function setEnv(name: string, value: string | undefined) {
  if (!(name in savedEnv)) savedEnv[name] = process.env[name];
  if (value === undefined) delete process.env[name];
  else process.env[name] = value;
}

afterEach(async () => {
  while (tmpDirs.length) await rm(tmpDirs.pop()!, { recursive: true, force: true });
  for (const [k, v] of Object.entries(savedEnv)) {
    if (v === undefined) delete process.env[k];
    else process.env[k] = v;
    delete savedEnv[k];
  }
});

async function tmpFile(name = "receipts.jsonl") {
  const d = await mkdtemp(join(tmpdir(), "idemcore-portkey-js-"));
  tmpDirs.push(d);
  return join(d, name);
}

function makeSignedReceipt(extra: Record<string, unknown> = {}) {
  const { privateKey, publicKey } = generateKeyPairSync("ed25519");
  const rawPub = publicKey.export({ format: "der", type: "spki" }).subarray(-32);
  const receipt: Record<string, unknown> = {
    schema_version: "r1",
    key_id: "ed25519-test-key",
    request_id: "req_001",
    model: "qwen3-30b-a3b-fp8",
    output_preview: "xin chao",
    public_key: rawPub.toString("base64url"),
    ...extra,
  };
  receipt.signature = cryptoSign(null, canonicalReceiptBytes(receipt), privateKey).toString("base64url");
  return { receipt, privateKey, publicKey, rawPub };
}

function completion(
  content: string | null,
  receipt?: Record<string, unknown> | null,
  id = "chatcmpl-1",
  model = "qwen3-30b-a3b-fp8",
) {
  const body: Record<string, unknown> = {
    id,
    object: "chat.completion",
    model,
    choices: [{ index: 0, message: { role: "assistant", content }, finish_reason: "stop" }],
    usage: { prompt_tokens: 11, completion_tokens: 7, total_tokens: 18 },
  };
  if (receipt) body.idemcore_receipt = receipt;
  return body;
}

function headerMap(init?: RequestInit): Record<string, string> {
  const out: Record<string, string> = {};
  const h = init?.headers;
  if (!h) return out;
  if (h instanceof Headers) h.forEach((v, k) => (out[k.toLowerCase()] = v));
  else if (Array.isArray(h)) for (const [k, v] of h) out[k.toLowerCase()] = v;
  else for (const [k, v] of Object.entries(h)) out[k.toLowerCase()] = String(v);
  return out;
}

/** Mock fetch: chat responses come from `responses`; Portkey feedback posts are recorded separately. */
function jsonFetch(
  responses: Array<{ body?: unknown; status?: number; headers?: Record<string, string>; raw?: string }>,
  feedbackStatus = 200,
) {
  const calls: Call[] = [];
  const logs: Call[] = [];
  const queue = [...responses];
  const fetchImpl = async (url: string, init?: RequestInit) => {
    const call: Call = { url, init: init ?? {}, headers: headerMap(init), body: JSON.parse(String(init?.body ?? "{}")) };
    if (!url.endsWith("/chat/completions")) {
      logs.push(call);
      return new Response("{}", { status: feedbackStatus, headers: { "content-type": "application/json" } });
    }
    calls.push(call);
    const next = queue.length > 1 ? queue.shift()! : (queue[0] ?? { body: completion("ok") });
    return new Response(next.raw ?? JSON.stringify(next.body), {
      status: next.status ?? 200,
      headers: { "content-type": "application/json", ...(next.headers ?? {}) },
    });
  };
  return { calls, logs, fetchImpl };
}

function noEnvKeys() {
  setEnv("IDEMCORE_API_KEY", undefined);
  setEnv("PORTKEY_API_KEY", undefined);
}

describe("package exports", () => {
  it("exports the factory as default", () => {
    expect(createDefault).toBe(createIdemcorePortkeyClient);
  });

  it("lists the 3 hosted models", () => {
    expect([...IDEMCORE_MODELS]).toEqual(["qwen3-30b-a3b-fp8", "qwen3-coder-30b-a3b-fp8", "qwen3-vl-30b-a3b-fp8"]);
  });

  it("generates random trace ids", () => {
    const a = newTraceId();
    expect(a).toMatch(UUID_RE);
    expect(newTraceId()).not.toBe(a);
  });
});

describe("configuration", () => {
  it("requires an Idemcore API key at request time and reads it from IDEMCORE_API_KEY", async () => {
    noEnvKeys();
    const { fetchImpl } = jsonFetch([{ body: completion("hi") }]);
    const missing = new IdemcorePortkeyClient({ fetch: fetchImpl });
    await expect(missing.chat("hi")).rejects.toBeInstanceOf(IdemcoreConfigError);
    setEnv("IDEMCORE_API_KEY", TEST_KEY);
    const { calls, fetchImpl: f2 } = jsonFetch([{ body: completion("hi") }]);
    await new IdemcorePortkeyClient({ fetch: f2 }).chat("hi");
    expect(calls[0]!.headers.authorization).toBe("Bearer " + TEST_KEY);
  });

  it("rejects unsupported models, modes, and non-zero temperature", () => {
    expect(() => new IdemcorePortkeyClient({ apiKey: TEST_KEY, model: "other-model" })).toThrow(IdemcoreConfigError);
    expect(() => new IdemcorePortkeyClient({ apiKey: TEST_KEY, mode: "sideways" })).toThrow(IdemcoreConfigError);
    const c = new IdemcorePortkeyClient({ apiKey: TEST_KEY });
    expect(() => c.buildPayload("hi", { temperature: 0.7 })).toThrow(IdemcoreConfigError);
    expect(() => c.buildPayload("hi", { extraBody: { temperature: 1 } })).toThrow(IdemcoreConfigError);
    expect(() => new IdemcorePortkeyClient({ apiKey: TEST_KEY, extraBody: { temperature: 0.5 } })).toThrow(
      IdemcoreConfigError,
    );
    expect(c.buildPayload("hi", { temperature: 0 }).temperature).toBe(0);
    expect(c.temperature).toBe(0);
  });

  it("requires a Portkey API key in proxy mode", () => {
    setEnv("PORTKEY_API_KEY", undefined);
    expect(() => new IdemcorePortkeyClient({ apiKey: TEST_KEY, mode: "proxy" })).toThrow(IdemcoreConfigError);
    setEnv("PORTKEY_API_KEY", TEST_PK);
    const c = new IdemcorePortkeyClient({ apiKey: TEST_KEY, useProxy: true });
    expect(c.mode).toBe("proxy");
  });
});

describe("direct mode (manual / async feedback recording)", () => {
  it("sends directly to the Idemcore API and records receipt metadata and feedback value 1", async () => {
    noEnvKeys();
    const { receipt } = makeSignedReceipt();
    const { calls, fetchImpl } = jsonFetch([{ body: completion("Hello", receipt) }]);
    const logger = new FallbackPortkeyLogger();
    const client = new IdemcorePortkeyClient({ apiKey: TEST_KEY, fetch: fetchImpl, portkeyLogger: logger });
    const r = await client.chat("Hi");
    expect(r.content).toBe("Hello");
    expect(r.mode).toBe("direct");
    expect(r.receiptVerified).toBe(true);
    expect(r.scoreValue).toBe(1);
    expect(r.logged).toBe(true);
    expect(calls[0]!.url).toBe("https://api.idemcore.net/v1/chat/completions");
    expect(calls[0]!.headers["x-portkey-api-key"]).toBeUndefined();
    expect(calls[0]!.headers["x-portkey-provider"]).toBeUndefined();
    expect(calls[0]!.body.temperature).toBe(0);
    expect(calls[0]!.body.model).toBe("qwen3-30b-a3b-fp8");
    expect(logger.entries).toHaveLength(1);
    const meta = logger.metadata[0]!;
    expect(meta["idemcore.receipt.present"]).toBe(true);
    expect(meta["idemcore.receipt.sha256"]).toBe(computeReceiptSha256(receipt));
    expect(meta["idemcore.receipt.verified"]).toBe(true);
    expect(meta["idemcore.receipt.key_id"]).toBe("ed25519-test-key");
    expect(meta["idemcore.receipt.reason"]).toBeUndefined();
    expect(meta["idemcore.temperature"]).toBe(0);
    expect(meta["idemcore.mode"]).toBe("direct");
    expect(meta.idemcore_receipt_verified).toBe(1);
    const fb = logger.feedbacks[0]!;
    expect(fb.value).toBe(1);
    expect(fb.weight).toBe(1.0);
    expect(fb.metadata).toEqual(meta);
    expect(r.feedback).toEqual(fb);
    expect(r.logId).toBe(logger.entries[0]!.id);
    expect(client.ledger.receipts).toHaveLength(1);
  });

  it("enforces temperature 0 in the request body", async () => {
    const { fetchImpl, calls } = jsonFetch([{ body: completion("x") }]);
    const c = new IdemcorePortkeyClient({ apiKey: TEST_KEY, fetch: fetchImpl, temperature: 0.9 });
    await c.chat([{ role: "user", content: "a" }], { extraBody: { top_p: 1, model: "ignored" } });
    expect(calls[0]!.body.temperature).toBe(0);
    expect(calls[0]!.body.model).toBe("qwen3-30b-a3b-fp8");
    expect(calls[0]!.body.top_p).toBe(1);
  });

  it("supports all 3 hosted models and per-call model override", async () => {
    for (const model of IDEMCORE_MODELS) {
      const { calls, fetchImpl } = jsonFetch([{ body: completion("x", null, "id", model) }]);
      const c = new IdemcorePortkeyClient({ apiKey: TEST_KEY, fetch: fetchImpl, model });
      await c.chat("hi");
      expect(calls[0]!.body.model).toBe(model);
    }
    const { calls, fetchImpl } = jsonFetch([{ body: completion("x") }]);
    const c = new IdemcorePortkeyClient({ apiKey: TEST_KEY, fetch: fetchImpl });
    await c.chat("hi", { model: "qwen3-vl-30b-a3b-fp8" });
    expect(calls[0]!.body.model).toBe("qwen3-vl-30b-a3b-fp8");
    await expect(c.chat("hi", { model: "nope" })).rejects.toBeInstanceOf(IdemcoreConfigError);
  });

  it("uses a custom baseUrl", async () => {
    const { calls, fetchImpl } = jsonFetch([{ body: completion("x") }]);
    await new IdemcorePortkeyClient({ apiKey: TEST_KEY, fetch: fetchImpl, baseUrl: "https://api.example.test/v1/" }).chat("hi");
    expect(calls[0]!.url).toBe("https://api.example.test/v1/chat/completions");
  });

  it("extracts a receipt delivered in the x-idemcore-receipt header", async () => {
    const { receipt } = makeSignedReceipt();
    const { fetchImpl } = jsonFetch([
      { body: completion("x"), headers: { "x-idemcore-receipt": Buffer.from(JSON.stringify(receipt)).toString("base64") } },
    ]);
    const logger = new FallbackPortkeyLogger();
    const r = await new IdemcorePortkeyClient({ apiKey: TEST_KEY, fetch: fetchImpl, portkeyLogger: logger }).chat("hi");
    expect(r.receipt).not.toBeNull();
    expect(r.receiptVerified).toBe(true);
  });

  it("retries transient HTTP errors and raises IdemcoreAPIError on failures", async () => {
    const { calls, fetchImpl } = jsonFetch([{ status: 503, body: {} }, { body: completion("ok") }]);
    const r = await new IdemcorePortkeyClient({ apiKey: TEST_KEY, fetch: fetchImpl }).chat("hi");
    expect(r.content).toBe("ok");
    expect(calls).toHaveLength(2);
    const bad = jsonFetch([{ status: 401, body: { error: { message: "bad key " + TEST_KEY } } }]);
    const err = await new IdemcorePortkeyClient({ apiKey: TEST_KEY, fetch: bad.fetchImpl })
      .chat("hi")
      .catch((e: unknown) => e);
    expect(err).toBeInstanceOf(IdemcoreAPIError);
    expect((err as Error).message).not.toContain(TEST_KEY);
    const invalid = jsonFetch([{ raw: "not json" }]);
    await expect(new IdemcorePortkeyClient({ apiKey: TEST_KEY, fetch: invalid.fetchImpl }).chat("hi")).rejects.toBeInstanceOf(
      IdemcoreAPIError,
    );
  });

  it("uses the HTTP PortkeyFeedbackClient when PORTKEY_API_KEY is set, sending the key in the header", async () => {
    setEnv("PORTKEY_API_KEY", TEST_PK);
    const { receipt } = makeSignedReceipt();
    const { logs, fetchImpl } = jsonFetch([{ body: completion("x", receipt) }]);
    const c = new IdemcorePortkeyClient({ apiKey: TEST_KEY, fetch: fetchImpl });
    expect(c.portkeyLogger).toBeInstanceOf(PortkeyFeedbackClient);
    const r = await c.chat("hi");
    expect(r.logged).toBe(true);
    expect(logs).toHaveLength(1);
    expect(logs[0]!.url).toBe("https://api.portkey.ai/v1/feedback");
    expect(logs[0]!.headers["x-portkey-api-key"]).toBe(TEST_PK);
    expect(logs[0]!.body.value).toBe(1);
    expect(logs[0]!.body.weight).toBe(1.0);
    expect(logs[0]!.body.metadata["idemcore.receipt.verified"]).toBe(true);
    expect(JSON.stringify(logs[0]!.body)).not.toContain(TEST_PK);
    expect(JSON.stringify(logs[0]!.body)).not.toContain(TEST_KEY);
  });

  it("uses the HTTP PortkeyFeedbackClient when portkeyFeedbackUrl is set, and survives feedback failures", async () => {
    noEnvKeys();
    const { logs, fetchImpl } = jsonFetch([{ body: completion("x") }], 500);
    const c = new IdemcorePortkeyClient({
      apiKey: TEST_KEY,
      fetch: fetchImpl,
      portkeyFeedbackUrl: "https://portkey.example.test/v1/feedback",
    });
    expect((c.portkeyLogger as PortkeyFeedbackClient).feedbackUrl).toBe("https://portkey.example.test/v1/feedback");
    const r = await c.chat("hi");
    expect(r.content).toBe("x");
    expect(r.logged).toBe(false);
    expect(logs).toHaveLength(1);
    expect((c.portkeyLogger as PortkeyFeedbackClient).failures).toBe(1);
  });

  it("records a caller-provided trace id for post-call correlation", async () => {
    const { receipt } = makeSignedReceipt();
    const logger = new FallbackPortkeyLogger();
    const { fetchImpl } = jsonFetch([{ body: completion("x", receipt) }]);
    const r = await new IdemcorePortkeyClient({
      apiKey: TEST_KEY,
      fetch: fetchImpl,
      portkeyLogger: logger,
      traceId: "trace-direct",
    }).chat("hi");
    expect(r.traceId).toBe("trace-direct");
    expect(logger.entries[0]!.trace_id).toBe("trace-direct");
    expect(logger.feedbacks[0]!.trace_id).toBe("trace-direct");
  });
});

describe("proxy header mode", () => {
  it("routes through the Portkey gateway with x-portkey-* headers and captures the response trace id", async () => {
    const { receipt } = makeSignedReceipt();
    const { calls, fetchImpl } = jsonFetch([
      { body: completion("Proxied", receipt), headers: { "x-portkey-trace-id": "trace-from-gateway" } },
    ]);
    const logger = new FallbackPortkeyLogger();
    const client = new IdemcorePortkeyClient({
      apiKey: TEST_KEY,
      portkeyApiKey: TEST_PK,
      mode: "proxy",
      fetch: fetchImpl,
      portkeyLogger: logger,
      metadata: { team: "evals", api_key: "should-drop", note: "contains " + TEST_PK },
      portkeyConfig: { retry: { attempts: 2 }, authorization: "drop-me" },
    });
    const r = await client.chat("Hi", { metadata: { region: "vn" } });
    expect(calls[0]!.url).toBe("https://api.portkey.ai/v1/chat/completions");
    const h = calls[0]!.headers;
    expect(h["x-portkey-api-key"]).toBe(TEST_PK);
    expect(h["x-portkey-provider"]).toBe("custom");
    expect(h["x-portkey-custom-host"]).toBe("https://api.idemcore.net/v1");
    expect(h.authorization).toBe("Bearer " + TEST_KEY);
    expect(h["x-portkey-trace-id"]).toMatch(UUID_RE);
    const sentMeta = JSON.parse(h["x-portkey-metadata"]!);
    expect(sentMeta.team).toBe("evals");
    expect(sentMeta.region).toBe("vn");
    expect(sentMeta.api_key).toBeUndefined();
    expect(sentMeta.note).toBe("contains [redacted]");
    expect(sentMeta["idemcore.temperature"]).toBe(0);
    expect(JSON.parse(h["x-portkey-config"]!)).toEqual({ retry: { attempts: 2 } });
    expect(calls[0]!.body.temperature).toBe(0);
    expect(r.traceId).toBe("trace-from-gateway");
    expect(r.mode).toBe("proxy");
    expect(logger.entries).toHaveLength(1);
    expect(logger.entries[0]!.trace_id).toBe("trace-from-gateway");
    expect(logger.feedbacks[0]!.trace_id).toBe("trace-from-gateway");
    expect(logger.metadata[0]!["idemcore.receipt.verified"]).toBe(true);
    expect(logger.metadata[0]!["idemcore.mode"]).toBe("proxy");
  });

  it("uses the caller trace id, then the client default, when the gateway returns none", async () => {
    const a = jsonFetch([{ body: completion("x") }]);
    const logger = new FallbackPortkeyLogger();
    const c = new IdemcorePortkeyClient({
      apiKey: TEST_KEY,
      portkeyApiKey: TEST_PK,
      mode: "proxy",
      fetch: a.fetchImpl,
      portkeyLogger: logger,
      traceId: "client-trace",
      portkeyConfig: "{\"strategy\":{\"mode\":\"fallback\"}}",
    });
    const r1 = await c.chat("hi");
    expect(a.calls[0]!.headers["x-portkey-trace-id"]).toBe("client-trace");
    expect(a.calls[0]!.headers["x-portkey-config"]).toBe('{"strategy":{"mode":"fallback"}}');
    expect(r1.traceId).toBe("client-trace");
    const r2 = await c.chat("hi", { traceId: "call-trace" });
    expect(a.calls[1]!.headers["x-portkey-trace-id"]).toBe("call-trace");
    expect(r2.traceId).toBe("call-trace");
    expect(logger.entries.map((e) => e.trace_id)).toEqual(["client-trace", "call-trace"]);
  });

  it("supports a custom gateway URL, which selects proxy mode", async () => {
    noEnvKeys();
    setEnv("PORTKEY_API_KEY", TEST_PK);
    const { calls, fetchImpl } = jsonFetch([{ body: completion("x") }]);
    const c = new IdemcorePortkeyClient({
      apiKey: TEST_KEY,
      portkeyGatewayUrl: "https://gateway.example.test/v1/",
      fetch: fetchImpl,
    });
    expect(c.mode).toBe("proxy");
    const r = await c.chat("hi");
    expect(calls[0]!.url).toBe("https://gateway.example.test/v1/chat/completions");
    expect(calls[0]!.headers["x-portkey-config"]).toBeUndefined();
    expect(r.traceId).toBe(calls[0]!.headers["x-portkey-trace-id"]);
    expect(c.portkeyLogger).toBeInstanceOf(FallbackPortkeyLogger);
  });

  it("records a receipt post-call after proxy mode, correlated by trace id, through PortkeyFeedbackClient", async () => {
    const { receipt } = makeSignedReceipt();
    const { logs, fetchImpl } = jsonFetch([
      { body: completion("x", receipt), headers: { "x-portkey-trace-id": "trace-9" } },
    ]);
    const client = new IdemcorePortkeyClient({
      apiKey: TEST_KEY,
      portkeyApiKey: TEST_PK,
      mode: "proxy",
      fetch: fetchImpl,
      portkeyLogger: null,
    });
    const r = await client.chat("hi");
    expect(r.logged).toBe(false);
    expect(logs).toHaveLength(0);
    const http = new PortkeyFeedbackClient(TEST_PK, { fetch: fetchImpl });
    const rec = await client.recordReceipt(r.receipt, { target: http, traceId: r.traceId, attachReceipt: true });
    expect(rec.valid).toBe(true);
    expect(rec.recorded).toBe(true);
    expect(logs).toHaveLength(1);
    expect(logs[0]!.body.trace_id).toBe("trace-9");
    expect(logs[0]!.body.value).toBe(1);
    expect(logs[0]!.headers["x-portkey-api-key"]).toBe(TEST_PK);
    expect(Object.keys(rec.entry.payloads as object)[0]).toBe("receipts/" + computeReceiptSha256(receipt) + ".json");
  });

  it("sanitizes the x-portkey-metadata header value", () => {
    const text = metadataHeaderValue(
      { ok: true, token: "x", nested: { b: 2, a: 1, password: "p" }, authorization: "Bearer abc", note: "k " + TEST_KEY },
      { secrets: [TEST_KEY] },
    );
    expect(JSON.parse(text)).toEqual({ nested: { a: 1, b: 2 }, note: "k [redacted]", ok: true });
    expect(text).not.toContain("\n");
    expect(buildFeedback({ a: 1 }, 1, { traceId: "t" })).toEqual({ trace_id: "t", value: 1, weight: 1.0, metadata: { a: 1 } });
  });
});

describe("receipt failures", () => {
  it("records feedback value 0 with a reason when the receipt is missing", async () => {
    const logger = new FallbackPortkeyLogger();
    const { fetchImpl } = jsonFetch([{ body: completion("x") }]);
    const r = await new IdemcorePortkeyClient({ apiKey: TEST_KEY, fetch: fetchImpl, portkeyLogger: logger }).chat("hi");
    expect(r.receiptVerified).toBe(false);
    expect(r.scoreValue).toBe(0);
    const p = logger.metadata[0]!;
    expect(p["idemcore.receipt.present"]).toBe(false);
    expect(p["idemcore.receipt.verified"]).toBe(false);
    expect(p["idemcore.receipt.reason"]).toBe("missing_receipt");
    expect(p.idemcore_receipt_verified).toBe(0);
    expect(logger.feedbacks[0]!.value).toBe(0);
    expect(logger.entries[0]!.feedback_reason).toBe("missing_receipt");
  });

  it("records feedback value 0 for a tampered receipt", async () => {
    const { receipt } = makeSignedReceipt();
    const tampered = { ...receipt, output_preview: "changed" };
    const logger = new FallbackPortkeyLogger();
    const { fetchImpl } = jsonFetch([{ body: completion("x", tampered) }]);
    const r = await new IdemcorePortkeyClient({ apiKey: TEST_KEY, fetch: fetchImpl, portkeyLogger: logger }).chat("hi");
    expect(r.receiptVerified).toBe(false);
    expect(r.scoreValue).toBe(0);
    expect(logger.metadata[0]!["idemcore.receipt.reason"]).toBe("invalid_signature");
    expect(logger.feedbacks[0]).toMatchObject({ value: 0, weight: 1.0 });
  });

  it("records feedback value 0 for a malformed receipt", async () => {
    const rec = await recordReceiptInPortkey(null, { signature: 12345, public_key: {} } as never, {
      receiptSha256: "not-a-digest",
    });
    expect(rec.valid).toBe(false);
    expect(rec.scoreValue).toBe(0);
    expect(rec.feedback.value).toBe(0);
  });

  it("fails with a wrong public key", () => {
    const { receipt } = makeSignedReceipt();
    const other = generateKeyPairSync("ed25519").publicKey.export({ format: "der", type: "spki" }).subarray(-32);
    expect(verifyReceipt(receipt, { publicKey: other }).valid).toBe(false);
  });

  it("strictReceipts records the failed metadata and 0 feedback value, then throws (fail-closed)", async () => {
    const logger = new FallbackPortkeyLogger();
    const { fetchImpl } = jsonFetch([{ body: completion("x") }]);
    const c = new IdemcorePortkeyClient({ apiKey: TEST_KEY, fetch: fetchImpl, portkeyLogger: logger, strictReceipts: true });
    const err = await c.chat("hi").catch((e: unknown) => e);
    expect(err).toBeInstanceOf(IdemcoreReceiptError);
    expect(logger.entries).toHaveLength(1);
    expect(logger.feedbacks[0]).toMatchObject({ value: 0, weight: 1.0 });
    expect(logger.metadata[0]!["idemcore.receipt.reason"]).toBe("missing_receipt");
  });

  it("strictReceipts does not throw for a valid receipt, and strict proxy mode records then throws", async () => {
    const { receipt } = makeSignedReceipt();
    const ok = jsonFetch([{ body: completion("x", receipt) }]);
    const r = await new IdemcorePortkeyClient({ apiKey: TEST_KEY, fetch: ok.fetchImpl, strictReceipts: true }).chat("hi");
    expect(r.receiptVerified).toBe(true);

    const logger = new FallbackPortkeyLogger();
    const bad = jsonFetch([{ body: completion("x"), headers: { "x-portkey-trace-id": "trace-s" } }]);
    const c = new IdemcorePortkeyClient({
      apiKey: TEST_KEY,
      portkeyApiKey: TEST_PK,
      mode: "proxy",
      fetch: bad.fetchImpl,
      portkeyLogger: logger,
      strictReceipts: true,
    });
    await expect(c.chat("hi")).rejects.toBeInstanceOf(IdemcoreReceiptError);
    expect(logger.entries[0]!.trace_id).toBe("trace-s");
    expect(logger.feedbacks[0]!.value).toBe(0);
  });

  it("recordReceiptInPortkey with strictReceipts throws IdemcoreReceiptError after recording", async () => {
    const logger = new FallbackPortkeyLogger();
    const err = await recordReceiptInPortkey(logger, null, { strictReceipts: true }).catch((e: unknown) => e);
    expect(err).toBeInstanceOf(IdemcoreReceiptError);
    expect((err as IdemcoreReceiptError).record?.feedback.value).toBe(0);
    expect(logger.entries).toHaveLength(1);
  });

  it("records unverified metadata when verification is disabled", async () => {
    const { receipt } = makeSignedReceipt();
    const logger = new FallbackPortkeyLogger();
    const { fetchImpl } = jsonFetch([{ body: completion("x", receipt) }]);
    const r = await new IdemcorePortkeyClient({
      apiKey: TEST_KEY,
      fetch: fetchImpl,
      portkeyLogger: logger,
      verifyReceipts: false,
    }).chat("hi");
    expect(r.scoreValue).toBeNull();
    expect(logger.metadata[0]!["idemcore.receipt.verified"]).toBe(false);
    expect(logger.feedbacks[0]!.value).toBe(0);
  });
});

describe("payloads and redaction", () => {
  it("includes the redacted canonical receipt as receipts/<sha256>.json when requested", async () => {
    const { receipt } = makeSignedReceipt({ compute_device: "internal-device", authorization: "Bearer zzz" });
    const logger = new FallbackPortkeyLogger();
    const { fetchImpl } = jsonFetch([{ body: completion("x", receipt) }]);
    await new IdemcorePortkeyClient({ apiKey: TEST_KEY, fetch: fetchImpl, portkeyLogger: logger, attachReceipts: true }).chat("hi");
    const payloads = logger.payloads();
    const key = Object.keys(payloads)[0]!;
    expect(key.endsWith("receipts/" + computeReceiptSha256(receipt) + ".json")).toBe(true);
    const content = payloads[key] as Record<string, unknown>;
    expect(content.signature).toBeUndefined();
    expect(content.public_key).toBeUndefined();
    expect(content.compute_device).toBeUndefined();
    expect(content.authorization).toBeUndefined();
    expect(content.key_id).toBe("ed25519-test-key");
  });

  it("does not include a payload by default", async () => {
    const { receipt } = makeSignedReceipt();
    const logger = new FallbackPortkeyLogger();
    const { fetchImpl } = jsonFetch([{ body: completion("x", receipt) }]);
    const r = await new IdemcorePortkeyClient({ apiKey: TEST_KEY, fetch: fetchImpl, portkeyLogger: logger }).chat("hi");
    expect(r.payloadPath).toBeNull();
    expect(logger.entries[0]!.payloads).toBeUndefined();
  });

  it("redactedReceipt and sanitizeMetadata strip secrets and signatures", () => {
    const { receipt } = makeSignedReceipt();
    const red = redactedReceipt(receipt);
    expect(red.signature).toBeUndefined();
    expect(red.public_key).toBeUndefined();
    expect(JSON.stringify(red)).not.toContain(String(receipt.signature));
    const clean = sanitizeMetadata({ token: "a", password: "b", keep: "c", nested: { apiKey: "d", e: "Bearer abcdef" } });
    expect(clean).toEqual({ keep: "c", nested: { e: "[redacted]" } });
    expect(canonicalPayloadPath("XYZ")).toBeNull();
    expect(canonicalPayloadPath("A".repeat(64))).toBe("receipts/" + "a".repeat(64) + ".json");
  });

  it("dedicated no-API-key/secret/compute leakage check over metadata, feedback, headers, logs, and payloads", async () => {
    setEnv("IDEMCORE_API_KEY", TEST_KEY);
    setEnv("PORTKEY_API_KEY", TEST_PK);
    const { receipt } = makeSignedReceipt({
      compute_backend: "internal-compute-value",
      internal_node: "node-secret",
      api_key: TEST_KEY,
    });
    const userMeta = {
      team: "evals",
      token: "leak-token",
      api_key: TEST_KEY,
      password: "pw",
      authorization: "Bearer " + TEST_PK,
      echo: "keys " + TEST_KEY + " and " + TEST_PK,
      "x-portkey-api-key": TEST_PK,
    };
    const seen: string[] = [];

    // Proxy mode with in-memory logger.
    const proxyLogger = new FallbackPortkeyLogger();
    const p = jsonFetch([{ body: completion("answer " + TEST_KEY, receipt), headers: { "x-portkey-trace-id": "trace-1" } }]);
    const pc = new IdemcorePortkeyClient({
      fetch: p.fetchImpl,
      mode: "proxy",
      portkeyLogger: proxyLogger,
      metadata: userMeta,
      portkeyConfig: { key_echo: TEST_PK, secret: "cfg" },
      attachReceipts: true,
    });
    const pr = await pc.chat("hi " + TEST_PK, { metadata: userMeta });
    seen.push(
      JSON.stringify(proxyLogger.toJSON()),
      JSON.stringify(pr.portkeyMetadata),
      JSON.stringify(pr.metadata),
      JSON.stringify(pr.feedback),
      JSON.stringify(pr.entry),
    );
    const sentHeaders = { ...p.calls[0]!.headers };
    delete sentHeaders.authorization;
    delete sentHeaders["x-portkey-api-key"];
    seen.push(JSON.stringify(sentHeaders));

    // Direct mode with HTTP feedback.
    const d = jsonFetch([{ body: completion("answer", receipt) }]);
    const dc = new IdemcorePortkeyClient({ fetch: d.fetchImpl, metadata: userMeta, attachReceipts: true });
    const dr = await dc.chat("hi");
    expect(d.logs[0]!.headers["x-portkey-api-key"]).toBe(TEST_PK);
    seen.push(JSON.stringify(d.logs.map((l) => l.body)), JSON.stringify(dr.entry), JSON.stringify(dc.portkeyLogger));

    // Failure paths: missing and tampered receipts, strict mode.
    const m = jsonFetch([{ body: completion("x") }]);
    const ml = new FallbackPortkeyLogger();
    await new IdemcorePortkeyClient({ apiKey: TEST_KEY, portkeyApiKey: TEST_PK, fetch: m.fetchImpl, portkeyLogger: ml, metadata: userMeta }).chat("hi");
    const t = jsonFetch([{ body: completion("x", { ...receipt, output_preview: "tampered" }) }]);
    await new IdemcorePortkeyClient({ apiKey: TEST_KEY, portkeyApiKey: TEST_PK, fetch: t.fetchImpl, portkeyLogger: ml, attachReceipts: true }).chat("hi");
    await new IdemcorePortkeyClient({ apiKey: TEST_KEY, portkeyApiKey: TEST_PK, fetch: m.fetchImpl, portkeyLogger: ml, strictReceipts: true })
      .chat("hi")
      .catch((e: unknown) => seen.push(String((e as Error).message)));
    seen.push(JSON.stringify(ml.toJSON()));

    // Helper on other targets.
    const dict: Record<string, unknown> = {};
    const list: unknown[] = [];
    await recordReceiptInPortkey(dict, receipt, { attachReceipt: true, extraMetadata: userMeta, secrets: [TEST_KEY, TEST_PK] });
    await recordReceiptInPortkey(list, receipt, { attachReceipt: true, extraMetadata: userMeta, secrets: [TEST_KEY, TEST_PK] });
    seen.push(JSON.stringify(dict), JSON.stringify(list), JSON.stringify(redactedReceipt(receipt)));

    const all = seen.join("\n");
    for (const secret of [
      TEST_KEY,
      TEST_PK,
      "Bearer ",
      String(receipt.signature),
      String(receipt.public_key),
      "internal-compute-value",
      "node-secret",
      "leak-token",
    ]) {
      expect(all).not.toContain(secret);
    }
  });
});

describe("recordReceiptInPortkey targets", () => {
  it("classifies loggers, HTTP clients, collectors, and metadata objects", () => {
    expect(classifyTarget(new FallbackPortkeyLogger())).toBe("logger");
    expect(classifyTarget(new PortkeyFeedbackClient("k"))).toBe("http");
    expect(classifyTarget([])).toBe("list");
    expect(classifyTarget({})).toBe("dict");
    expect(classifyTarget({ metadata: {} })).toBe("properties");
    expect(classifyTarget(() => undefined)).toBe("callable");
    expect(classifyTarget(null)).toBeNull();
  });

  it("supports duck-typed loggers with log, record, addFeedback, async log, and functions", async () => {
    const { receipt } = makeSignedReceipt();
    const got: unknown[] = [];
    const a = { log: (e: unknown) => (got.push(e), "log-1") };
    const b = { record: (e: unknown) => void got.push(e) };
    const c = { addFeedback: async (e: unknown) => void got.push(e) };
    const d = (e: unknown) => void got.push(e);
    const ra = await recordReceiptInPortkey(a, receipt);
    await recordReceiptInPortkey(b, receipt);
    const rc = await recordReceiptInPortkey(c, receipt);
    const rd = await recordReceiptInPortkey(d, receipt);
    expect(ra.logId).toBe("log-1");
    expect(rc.recorded).toBe(true);
    expect(rd.recorded).toBe(true);
    expect(got).toHaveLength(4);
    const failing = { log: () => { throw new Error("boom"); } };
    expect((await recordReceiptInPortkey(failing, receipt)).recorded).toBe(false);
  });

  it("records into dict, list, and metadata-object targets", async () => {
    const { receipt } = makeSignedReceipt();
    const dict: Record<string, unknown> = {};
    const list: unknown[] = [];
    const obj = { metadata: { existing: 1 } as Record<string, unknown> };
    expect((await recordReceiptInPortkey(dict, receipt)).recorded).toBe(true);
    expect((await recordReceiptInPortkey(list, receipt)).recorded).toBe(true);
    expect((await recordReceiptInPortkey(obj, receipt)).recorded).toBe(true);
    expect((dict.logs as unknown[]).length).toBe(1);
    expect((dict.metadata as Record<string, unknown>)["idemcore.receipt.verified"]).toBe(true);
    expect(list).toHaveLength(1);
    expect(obj.metadata.existing).toBe(1);
    expect(obj.metadata.idemcore_receipt_verified).toBe(1);
  });

  it("posts through PortkeyFeedbackClient with the key in the x-portkey-api-key header", async () => {
    const { receipt } = makeSignedReceipt();
    const { logs, fetchImpl } = jsonFetch([]);
    const http = new PortkeyFeedbackClient(TEST_PK, { fetch: fetchImpl });
    const rec = await recordReceiptInPortkey(http, receipt, { attachReceipt: true, traceId: "trace-http" });
    expect(rec.recorded).toBe(true);
    expect(rec.targetKind).toBe("http");
    expect(logs[0]!.url).toBe("https://api.portkey.ai/v1/feedback");
    expect(logs[0]!.headers["x-portkey-api-key"]).toBe(TEST_PK);
    expect(logs[0]!.body).toMatchObject({ trace_id: "trace-http", value: 1, weight: 1.0 });
    expect(logs[0]!.body.payloads).toBeUndefined();
    expect(JSON.stringify(logs[0]!.body)).not.toContain(TEST_PK);
    expect(String(http)).not.toContain(TEST_PK);
    expect(http.posted).toHaveLength(1);
    const custom = new PortkeyFeedbackClient(TEST_PK, { gatewayUrl: "https://pk.example.test/v1/" });
    expect(custom.feedbackUrl).toBe("https://pk.example.test/v1/feedback");
  });

  it("PortkeyFeedbackClient reports failures and builds a fallback body without an entry feedback", async () => {
    const http = new PortkeyFeedbackClient(TEST_PK, { fetch: async () => { throw new Error("offline"); } });
    expect(await http.log({ metadata: { a: 1 }, trace_id: "t" })).toBe(false);
    expect(http.failures).toBe(1);
    expect(PortkeyFeedbackClient.feedbackPayload({ metadata: { a: 1 }, trace_id: "t", "x-portkey-api-key": TEST_PK })).toEqual({
      value: 0,
      weight: 1.0,
      metadata: { a: 1 },
      trace_id: "t",
    });
  });

  it("FallbackPortkeyLogger stores, lists, and clears entries", () => {
    const l = new FallbackPortkeyLogger();
    const id = l.record({ metadata: { a: 1 }, feedback: { value: 1 } });
    l.addFeedback({ metadata: { b: 2 } });
    l.feedback({ metadata: { c: 3 } });
    expect(id).toMatch(/^portkey-log-/);
    expect(l.length).toBe(3);
    expect(l.logs).toHaveLength(3);
    expect(l.metadata[0]).toEqual({ a: 1 });
    expect(l.feedbacks[0]).toEqual({ value: 1 });
    expect(l.payloads()).toEqual({});
    l.clear();
    expect(l.length).toBe(0);
  });
});

describe("ledger, JSONL log, and offline verification", () => {
  it("writes one JSONL line per call to receiptLogPath", async () => {
    const { receipt } = makeSignedReceipt();
    const path = await tmpFile();
    const { fetchImpl } = jsonFetch([{ body: completion("x", receipt) }]);
    await new IdemcorePortkeyClient({ apiKey: TEST_KEY, fetch: fetchImpl, receiptLogPath: path }).chat("hi");
    const lines = (await readFile(path, "utf8")).trim().split("\n");
    expect(lines).toHaveLength(1);
    const line = JSON.parse(lines[0]!);
    expect(line.receipt_sha256).toBe(computeReceiptSha256(receipt));
    expect(verifyReceipt(line.receipt).valid).toBe(true);
  });

  it("ReceiptLedger records entries and verifies offline", async () => {
    const { receipt } = makeSignedReceipt();
    const path = await tmpFile();
    const ledger = new ReceiptLedger({ receiptLogPath: path });
    const { fetchImpl } = jsonFetch([{ body: completion("x", receipt) }]);
    const c = new IdemcorePortkeyClient({ apiKey: TEST_KEY, fetch: fetchImpl, receiptLedger: ledger });
    await Promise.all([c.chat("a"), c.chat("b"), c.chat("c")]);
    expect(ledger.receipts).toHaveLength(3);
    for (const r of ledger.receipts) expect(verifyReceipt(r).valid).toBe(true);
    expect((await readFile(path, "utf8")).trim().split("\n")).toHaveLength(3);
    const copy = ledger.receipts;
    copy.pop();
    expect(ledger.receipts).toHaveLength(3);
  });

  it("verifyReceipt fails for a tampered receipt and a missing receipt", () => {
    const { receipt } = makeSignedReceipt();
    expect(verifyReceipt(receipt).valid).toBe(true);
    expect(verifyReceipt({ ...receipt, model: "qwen3-vl-30b-a3b-fp8" }).valid).toBe(false);
    expect(verifyReceipt(null).reason).toBe("missing_receipt");
  });
});
