import { afterEach, describe, expect, it } from "vitest";
import { generateKeyPairSync, sign as cryptoSign } from "node:crypto";
import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

import {
  FallbackPostHogRecorder,
  PostHogCaptureClient,
  IdemcoreAPIError,
  IdemcoreConfigError,
  IdemcorePostHogClient,
  IdemcoreReceiptError,
  ReceiptLedger,
  buildAiGenerationEvent,
  canonicalPayloadPath,
  canonicalReceiptBytes,
  computeReceiptSha256,
  createIdemcorePostHogClient,
  readReceiptLog,
  recordReceiptInPostHog,
  redactedReceipt,
  sanitizeMetadata,
  verifyReceipt,
  IDEMCORE_MODELS,
} from "../src/index.js";
import createDefault from "../src/index.js";

const TEST_KEY = "test-idemcore-placeholder-value";
const TEST_PH = "test-posthog-placeholder-value";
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
  const d = await mkdtemp(join(tmpdir(), "idemcore-posthog-js-"));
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

function mockFetch(handler: (call: Call) => { status?: number; body?: unknown; headers?: Record<string, string> }) {
  const calls: Call[] = [];
  const fn = async (url: string, init?: RequestInit) => {
    const headers: Record<string, string> = {};
    for (const [k, v] of Object.entries((init?.headers ?? {}) as Record<string, string>)) headers[k.toLowerCase()] = v;
    const body = init?.body ? JSON.parse(String(init.body)) : {};
    const call = { url, init: init ?? {}, headers, body };
    calls.push(call);
    const out = handler(call);
    return new Response(typeof out.body === "string" ? out.body : JSON.stringify(out.body ?? {}), {
      status: out.status ?? 200,
      headers: { "content-type": "application/json", ...(out.headers ?? {}) },
    });
  };
  return { fn: fn as any, calls };
}

function idemcoreFetch(receipt?: Record<string, unknown> | null, content = "xin chao") {
  return mockFetch((call) => {
    if (call.url.includes("/capture")) return { status: 200, body: { status: 1 } };
    return { status: 200, body: completion(content, receipt, "chatcmpl-1", String(call.body.model)) };
  });
}

describe("verifyReceipt", () => {
  it("verifies a valid signed receipt offline", () => {
    const { receipt } = makeSignedReceipt();
    const v = verifyReceipt(receipt);
    expect(v.valid).toBe(true);
    expect(v.reason).toBe("ok");
    expect(v.receiptSha256).toBe(computeReceiptSha256(receipt));
    expect(v.keyId).toBe("ed25519-test-key");
  });

  it("rejects tampered, missing, and malformed receipts", () => {
    const { receipt } = makeSignedReceipt();
    expect(verifyReceipt({ ...receipt, output_preview: "changed" }).valid).toBe(false);
    expect(verifyReceipt(null).reason).toBe("missing_receipt");
    expect(verifyReceipt({ ...receipt, signature: "!!" }).valid).toBe(false);
    const { public_key: _pk, ...noKey } = receipt;
    expect(verifyReceipt(noKey).valid).toBe(false);
  });

  it("checks the expected canonical sha256", () => {
    const { receipt } = makeSignedReceipt();
    expect(verifyReceipt(receipt, { expectedSha256: "0".repeat(64) }).reason).toBe("sha256_mismatch");
    expect(verifyReceipt(receipt, { expectedSha256: computeReceiptSha256(receipt) }).valid).toBe(true);
  });
});

describe("client configuration", () => {
  it("supports the three hosted models and defaults to qwen3-30b-a3b-fp8", () => {
    expect([...IDEMCORE_MODELS]).toEqual(["qwen3-30b-a3b-fp8", "qwen3-coder-30b-a3b-fp8", "qwen3-vl-30b-a3b-fp8"]);
    const c = createIdemcorePostHogClient({ apiKey: TEST_KEY, fetch: idemcoreFetch().fn });
    expect(c.model).toBe("qwen3-30b-a3b-fp8");
    for (const m of IDEMCORE_MODELS) {
      expect(new IdemcorePostHogClient({ apiKey: TEST_KEY, model: m, fetch: idemcoreFetch().fn }).model).toBe(m);
    }
    expect(() => new IdemcorePostHogClient({ apiKey: TEST_KEY, model: "other", fetch: idemcoreFetch().fn })).toThrow(
      IdemcoreConfigError,
    );
    expect(typeof createDefault).toBe("function");
  });

  it("enforces temperature 0", () => {
    const c = createIdemcorePostHogClient({ apiKey: TEST_KEY, fetch: idemcoreFetch().fn });
    expect(c.temperature).toBe(0);
    expect(c.buildPayload("hi").temperature).toBe(0);
    expect(() => c.buildPayload("hi", { temperature: 0.7 })).toThrow(IdemcoreConfigError);
    expect(() => c.buildPayload("hi", { extraBody: { temperature: 1 } })).toThrow(IdemcoreConfigError);
    expect(() => new IdemcorePostHogClient({ apiKey: TEST_KEY, extraBody: { temperature: 0.5 } })).toThrow(
      IdemcoreConfigError,
    );
    expect(() => new IdemcorePostHogClient({ apiKey: TEST_KEY, maxTokens: 1.5 })).toThrow(/whole number/);
  });

  it("sends temperature 0 and the bearer key to the Idemcore endpoint", async () => {
    const { receipt } = makeSignedReceipt();
    const f = idemcoreFetch(receipt);
    const c = createIdemcorePostHogClient({ apiKey: TEST_KEY, fetch: f.fn });
    await c.chat([{ role: "user", content: "hello" }], { temperature: 0 });
    expect(f.calls[0]!.url).toBe("https://api.idemcore.net/v1/chat/completions");
    expect(f.calls[0]!.body.temperature).toBe(0);
    expect(f.calls[0]!.body.stream).toBe(false);
    expect(f.calls[0]!.headers.authorization).toBe("Bearer " + TEST_KEY);
  });

  it("raises IdemcoreAPIError on HTTP errors with keys scrubbed", async () => {
    const f = mockFetch(() => ({ status: 401, body: { error: { message: "bad key " + TEST_KEY } } }));
    const c = createIdemcorePostHogClient({ apiKey: TEST_KEY, fetch: f.fn, maxRetries: 0 });
    await expect(c.chat("hi")).rejects.toBeInstanceOf(IdemcoreAPIError);
    await c.chat("hi").catch((e: Error) => expect(e.message).not.toContain(TEST_KEY));
  });

  it("requires an API key at call time", async () => {
    setEnv("IDEMCORE_API_KEY", undefined);
    const c = createIdemcorePostHogClient({ fetch: idemcoreFetch().fn });
    await expect(c.chat("hi")).rejects.toThrow(IdemcoreConfigError);
  });
});

describe("chat and $ai_generation events", () => {
  it("emits a $ai_generation event with standard and receipt properties to the fallback recorder", async () => {
    const { receipt } = makeSignedReceipt();
    const rec = new FallbackPostHogRecorder();
    const c = createIdemcorePostHogClient({ apiKey: TEST_KEY, fetch: idemcoreFetch(receipt).fn, posthogClient: rec });
    const res = await c.chat("hello", { traceId: "trace-1", parentId: "parent-1", distinctId: "user-9" });
    expect(res.content).toBe("xin chao");
    expect(res.receiptVerified).toBe(true);
    expect(rec.length).toBe(1);
    const ev = rec.events[0]!;
    expect(ev.event).toBe("$ai_generation");
    expect(ev.distinct_id).toBe("user-9");
    const p = ev.properties as Record<string, any>;
    expect(p.$ai_trace_id).toBe("trace-1");
    expect(p.$ai_span_id).toMatch(UUID_RE);
    expect(p.$ai_parent_id).toBe("parent-1");
    expect(p.$ai_model).toBe("qwen3-30b-a3b-fp8");
    expect(p.$ai_provider).toBe("idemcore");
    expect(p.$ai_input).toEqual([{ role: "user", content: "hello" }]);
    expect(p.$ai_output_choices).toEqual([{ role: "assistant", content: "xin chao" }]);
    expect(p.$ai_http_status).toBe(200);
    expect(p["idemcore.receipt.present"]).toBe(true);
    expect(p["idemcore.receipt.sha256"]).toBe(computeReceiptSha256(receipt));
    expect(p["idemcore.receipt.verified"]).toBe(true);
    expect(p["idemcore.receipt.key_id"]).toBe("ed25519-test-key");
    expect(p["idemcore.receipt.reason"]).toBeUndefined();
    expect(p.idemcore_receipt_verified).toBe(1.0);
    expect(res.traceId).toBe("trace-1");
    expect(res.written).toEqual(["FallbackPostHogRecorder"]);
    expect(c.ledger.size).toBe(1);
    expect(verifyReceipt(c.lastReceipt).valid).toBe(true);
  });

  it("generates random trace and span ids and uses distinct id idemcore by default", async () => {
    const { receipt } = makeSignedReceipt();
    const c = createIdemcorePostHogClient({ apiKey: TEST_KEY, fetch: idemcoreFetch(receipt).fn });
    const res = await c.chat("hello");
    expect(res.traceId).toMatch(UUID_RE);
    expect(res.spanId).toMatch(UUID_RE);
    expect(c.posthogClient).toBeInstanceOf(FallbackPostHogRecorder);
    expect((c.posthogClient as FallbackPostHogRecorder).events[0]!.distinct_id).toBe("idemcore");
  });

  it("works for each hosted model", async () => {
    for (const m of IDEMCORE_MODELS) {
      const { receipt } = makeSignedReceipt({ model: m });
      const f = idemcoreFetch(receipt);
      const c = createIdemcorePostHogClient({ apiKey: TEST_KEY, model: m, fetch: f.fn });
      const res = await c.chat("hi");
      expect(f.calls[0]!.body.model).toBe(m);
      expect(res.properties.$ai_model).toBe(m);
    }
  });

  it("records missing receipts with reason and score 0.0", async () => {
    const rec = new FallbackPostHogRecorder();
    const c = createIdemcorePostHogClient({ apiKey: TEST_KEY, fetch: idemcoreFetch(null).fn, posthogClient: rec });
    const res = await c.chat("hi");
    expect(res.receiptVerified).toBe(false);
    const p = rec.properties[0]!;
    expect(p["idemcore.receipt.present"]).toBe(false);
    expect(p["idemcore.receipt.verified"]).toBe(false);
    expect(p["idemcore.receipt.reason"]).toBe("missing_receipt");
    expect(p.idemcore_receipt_verified).toBe(0.0);
  });

  it("records tampered receipts as unverified", async () => {
    const { receipt } = makeSignedReceipt();
    const rec = new FallbackPostHogRecorder();
    const c = createIdemcorePostHogClient({
      apiKey: TEST_KEY,
      fetch: idemcoreFetch({ ...receipt, output_preview: "tampered" }).fn,
      posthogClient: rec,
    });
    const res = await c.chat("hi");
    expect(res.receiptVerified).toBe(false);
    expect(rec.properties[0]!.idemcore_receipt_verified).toBe(0.0);
    expect(rec.properties[0]!["idemcore.receipt.reason"]).toBeTruthy();
  });

  it("strictReceipts emits the failed event then throws IdemcoreReceiptError", async () => {
    const rec = new FallbackPostHogRecorder();
    const c = createIdemcorePostHogClient({
      apiKey: TEST_KEY,
      fetch: idemcoreFetch(null).fn,
      posthogClient: rec,
      strictReceipts: true,
      recordEvents: false,
    });
    let caught: unknown;
    try {
      await c.chat("hi");
    } catch (e) {
      caught = e;
    }
    expect(caught).toBeInstanceOf(IdemcoreReceiptError);
    expect((caught as IdemcoreReceiptError).verification.reason).toBe("missing_receipt");
    expect(rec.length).toBe(1);
    expect(rec.properties[0]!["idemcore.receipt.verified"]).toBe(false);
    expect(rec.properties[0]!.idemcore_receipt_verified).toBe(0.0);
  });

  it("strictReceipts passes verified receipts", async () => {
    const { receipt } = makeSignedReceipt();
    const c = createIdemcorePostHogClient({ apiKey: TEST_KEY, fetch: idemcoreFetch(receipt).fn, strictReceipts: true });
    expect((await c.chat("hi")).receiptVerified).toBe(true);
  });

  it("attaches the redacted canonical receipt payload receipts/<sha256>.json", async () => {
    const { receipt } = makeSignedReceipt();
    const rec = new FallbackPostHogRecorder();
    const c = createIdemcorePostHogClient({
      apiKey: TEST_KEY,
      fetch: idemcoreFetch(receipt).fn,
      posthogClient: rec,
      attachReceipts: true,
    });
    await c.chat("hi");
    const path = "receipts/" + computeReceiptSha256(receipt) + ".json";
    expect(canonicalPayloadPath(computeReceiptSha256(receipt))).toBe(path);
    const payload = rec.properties[0]![path] as Record<string, unknown>;
    expect(payload).toBeTruthy();
    expect(payload.signature).toBeUndefined();
    expect(payload.public_key).toBeUndefined();
    expect(payload.request_id).toBe("req_001");
    expect(Object.keys(rec.payloads())[0]).toContain(path);
    const red = JSON.stringify(redactedReceipt(receipt));
    expect(red).not.toContain(String(receipt.signature));
    expect(red).not.toContain(String(receipt.public_key));
  });

  it("privacyMode omits inputs and outputs but keeps receipt proofs", async () => {
    const { receipt } = makeSignedReceipt();
    const rec = new FallbackPostHogRecorder();
    const c = createIdemcorePostHogClient({
      apiKey: TEST_KEY,
      fetch: idemcoreFetch(receipt).fn,
      posthogClient: rec,
      privacyMode: true,
      attachReceipts: true,
    });
    await c.chat("secret prompt", { traceId: "t-priv" });
    const p = rec.properties[0]!;
    expect(p.$ai_input).toBeUndefined();
    expect(p.$ai_output_choices).toBeUndefined();
    expect(JSON.stringify(p)).not.toContain("secret prompt");
    expect(JSON.stringify({ ...p, ["receipts/" + computeReceiptSha256(receipt) + ".json"]: undefined })).not.toContain(
      "xin chao",
    );
    expect(p.$ai_trace_id).toBe("t-priv");
    expect(p.$ai_span_id).toMatch(UUID_RE);
    expect(p.$ai_model).toBe("qwen3-30b-a3b-fp8");
    expect(p.$ai_provider).toBe("idemcore");
    expect(p.$ai_http_status).toBe(200);
    expect(p["idemcore.receipt.sha256"]).toBe(computeReceiptSha256(receipt));
    expect(p["idemcore.receipt.verified"]).toBe(true);
    expect(p.idemcore_receipt_verified).toBe(1.0);
    expect(p["receipts/" + computeReceiptSha256(receipt) + ".json"]).toBeTruthy();

    const rec2 = new FallbackPostHogRecorder();
    const c2 = createIdemcorePostHogClient({ apiKey: TEST_KEY, fetch: idemcoreFetch(receipt).fn, posthogClient: rec2 });
    await c2.chat("per call", { privacyMode: true });
    expect(rec2.properties[0]!.$ai_input).toBeUndefined();
  });

  it("writes receipts to the JSONL receiptLogPath", async () => {
    const { receipt } = makeSignedReceipt();
    const path = await tmpFile();
    const c = createIdemcorePostHogClient({ apiKey: TEST_KEY, fetch: idemcoreFetch(receipt).fn, receiptLogPath: path });
    await c.chat("hi");
    await c.chat("hi again");
    const lines = readReceiptLog(path);
    expect(lines.length).toBe(2);
    expect(verifyReceipt(lines[0]!.receipt).valid).toBe(true);
    const ledger = new ReceiptLedger(path);
    expect(ledger.receiptLogPath).toBe(path);
  });

  it("recordReceipt re-emits the last completion to another target", async () => {
    const { receipt } = makeSignedReceipt();
    const c = createIdemcorePostHogClient({ apiKey: TEST_KEY, fetch: idemcoreFetch(receipt).fn, recordEvents: false });
    await c.chat("hi");
    const list: unknown[] = [];
    const out = await c.recordReceipt({ target: list, attachReceipt: true });
    expect(out.written).toEqual(["list"]);
    expect(list.length).toBe(1);
    await expect(createIdemcorePostHogClient({ apiKey: TEST_KEY }).recordReceipt()).rejects.toThrow(IdemcoreConfigError);
  });
});

describe("PostHog targets", () => {
  it("supports duck-typed JS SDK object-form capture({ distinctId, event, properties })", async () => {
    const { receipt } = makeSignedReceipt();
    const captured: any[] = [];
    const sdk = {
      capture(msg: any) {
        captured.push(msg);
      },
    };
    const out = await recordReceiptInPostHog(sdk, receipt, { distinctId: "u1", model: "qwen3-30b-a3b-fp8" });
    expect(out.written).toEqual(["capture"]);
    expect(captured[0].distinctId).toBe("u1");
    expect(captured[0].event).toBe("$ai_generation");
    expect(captured[0].properties["idemcore.receipt.verified"]).toBe(true);
  });

  it("supports positional capture(distinctId, event, properties)", async () => {
    const { receipt } = makeSignedReceipt();
    const captured: any[] = [];
    const sdk = {
      capture(distinctId: any, event: any, properties: any) {
        captured.push([distinctId, event, properties]);
      },
    };
    await recordReceiptInPostHog(sdk, receipt, { distinctId: "u2" });
    expect(captured[0][0]).toBe("u2");
    expect(captured[0][1]).toBe("$ai_generation");
    expect(captured[0][2].idemcore_receipt_verified).toBe(1.0);
  });

  it("awaits async capture and supports collectors and functions", async () => {
    const { receipt } = makeSignedReceipt();
    const captured: any[] = [];
    const sdk = { async capture(msg: any) { captured.push(msg); } };
    expect((await recordReceiptInPostHog(sdk, receipt)).written).toEqual(["capture"]);
    const dict: Record<string, unknown> = {};
    expect((await recordReceiptInPostHog(dict, receipt)).written).toEqual(["dict"]);
    expect((dict.events as unknown[]).length).toBe(1);
    const fns: any[] = [];
    expect((await recordReceiptInPostHog((e: any) => fns.push(e), receipt)).written).toEqual(["callable"]);
    expect((await recordReceiptInPostHog(null, receipt)).written).toEqual([]);
  });

  it("FallbackPostHogRecorder accepts object, positional, and whole-event forms", () => {
    const rec = new FallbackPostHogRecorder();
    rec.capture({ distinctId: "a", event: "$ai_generation", properties: { x: 1 } });
    rec.capture("b", "$ai_generation", { y: 2 });
    rec.capture({ event: "$ai_generation", distinct_id: "c", properties: {} });
    expect(rec.events.map((e) => e.distinct_id)).toEqual(["a", "b", "c"]);
    expect(rec.length).toBe(3);
    rec.clear();
    expect(rec.length).toBe(0);
  });

  it("PostHogCaptureClient posts to /capture/ with api_key as top-level auth field", async () => {
    const { receipt } = makeSignedReceipt();
    const f = mockFetch(() => ({ status: 200, body: { status: 1 } }));
    const client = new PostHogCaptureClient(TEST_PH, { fetch: f.fn });
    expect(client.captureUrl).toBe("https://us.i.posthog.com/capture/");
    const out = await recordReceiptInPostHog(client, receipt, { distinctId: "u3" });
    expect(out.written).toEqual(["PostHogCaptureClient"]);
    expect(f.calls[0]!.url).toBe("https://us.i.posthog.com/capture/");
    expect(f.calls[0]!.body.api_key).toBe(TEST_PH);
    expect(f.calls[0]!.body.event).toBe("$ai_generation");
    expect(f.calls[0]!.body.distinct_id).toBe("u3");
    expect(f.calls[0]!.body.properties.distinct_id).toBe("u3");
    expect(JSON.stringify(f.calls[0]!.body.properties)).not.toContain(TEST_PH);
    const eu = new PostHogCaptureClient(TEST_PH, { host: "https://eu.i.posthog.com/", fetch: f.fn });
    expect(eu.captureUrl).toBe("https://eu.i.posthog.com/capture/");
    const custom = new PostHogCaptureClient(TEST_PH, { captureUrl: "https://ph.example.test/capture/", fetch: f.fn });
    expect(custom.captureUrl).toBe("https://ph.example.test/capture/");
  });

  it("PostHogCaptureClient reports failures without throwing", async () => {
    const f = mockFetch(() => ({ status: 500, body: {} }));
    const client = new PostHogCaptureClient(TEST_PH, { fetch: f.fn });
    expect(await client.captureEvent({ event: "$ai_generation", properties: {} })).toBe(false);
    expect(client.failures).toBe(1);
    expect(client.lastStatus).toBe(500);
  });

  it("client uses PostHogCaptureClient when a PostHog key is configured", async () => {
    const { receipt } = makeSignedReceipt();
    setEnv("POSTHOG_API_KEY", TEST_PH);
    setEnv("POSTHOG_HOST", undefined);
    const f = idemcoreFetch(receipt);
    const c = createIdemcorePostHogClient({ apiKey: TEST_KEY, fetch: f.fn });
    expect(c.posthogClient).toBeInstanceOf(PostHogCaptureClient);
    const res = await c.chat("hi");
    expect(res.written).toEqual(["PostHogCaptureClient"]);
    const cap = f.calls.find((x) => x.url.endsWith("/capture/"))!;
    expect(cap.url).toBe("https://us.i.posthog.com/capture/");
    expect(cap.body.api_key).toBe(TEST_PH);
  });
});

describe("recordReceiptInPostHog options", () => {
  it("builds events directly and strict mode throws after emitting", async () => {
    const { receipt } = makeSignedReceipt();
    const ev = buildAiGenerationEvent(receipt, verifyReceipt(receipt), { model: "qwen3-vl-30b-a3b-fp8" });
    expect(ev.event).toBe("$ai_generation");
    const rec = new FallbackPostHogRecorder();
    await expect(recordReceiptInPostHog(rec, null, { strictReceipts: true })).rejects.toBeInstanceOf(
      IdemcoreReceiptError,
    );
    expect(rec.length).toBe(1);
    const ok = await recordReceiptInPostHog(rec, receipt, { expectedSha256: computeReceiptSha256(receipt) });
    expect(ok.valid).toBe(true);
  });

  it("sanitizes custom properties", () => {
    const out = sanitizeMetadata({ api_key: "x", nested: { Authorization: "Bearer abc" }, keep: "ok" }) as any;
    expect(out.api_key).toBeUndefined();
    expect(out.nested.Authorization).toBeUndefined();
    expect(out.keep).toBe("ok");
  });
});

describe("no secret leakage", () => {
  it("never leaks IDEMCORE_API_KEY or POSTHOG_API_KEY", async () => {
    const { receipt } = makeSignedReceipt({ note: "echo " + TEST_KEY + " and " + TEST_PH });
    const path = await tmpFile();
    const f = idemcoreFetch(receipt, "answer " + TEST_KEY);
    const c = createIdemcorePostHogClient({
      apiKey: TEST_KEY,
      posthogApiKey: TEST_PH,
      fetch: f.fn,
      attachReceipts: true,
      receiptLogPath: path,
      properties: { api_key: TEST_KEY, posthog_api_key: TEST_PH, note: "has " + TEST_PH, authorization: "Bearer x" },
    });
    expect(c.posthogClient).toBeInstanceOf(PostHogCaptureClient);
    const res = await c.chat("prompt " + TEST_KEY, { properties: { secret: TEST_PH, token: TEST_KEY } });
    const serializedClient = JSON.stringify(c);
    expect(serializedClient).not.toContain(TEST_KEY);
    expect(serializedClient).not.toContain(TEST_PH);
    expect(JSON.stringify(c.posthogClient)).not.toContain(TEST_PH);
    expect(String(c.posthogClient)).not.toContain(TEST_PH);
    expect(JSON.stringify(res.event)).not.toContain(TEST_KEY);
    expect(JSON.stringify(res.event)).not.toContain(TEST_PH);
    const cap = f.calls.find((x) => x.url.endsWith("/capture/"))!;
    expect(cap.body.api_key).toBe(TEST_PH);
    const { api_key: _a, ...rest } = cap.body;
    expect(JSON.stringify(rest)).not.toContain(TEST_PH);
    expect(JSON.stringify(cap.body)).not.toContain(TEST_KEY);
    expect(JSON.stringify((c.posthogClient as PostHogCaptureClient).posted)).not.toContain(TEST_PH);
    expect(JSON.stringify(c.ledger.receiptEntries)).not.toContain(TEST_KEY);
    expect(JSON.stringify(c.ledger.receiptEntries)).not.toContain(TEST_PH);
    const log = await readFile(path, "utf8");
    expect(log).not.toContain(TEST_KEY);
    expect(log).not.toContain(TEST_PH);
    expect(verifyReceipt(c.lastReceipt).valid).toBe(false); // echoed key scrubbed in stored copy
    const props = res.properties;
    expect(props.api_key).toBeUndefined();
    expect(props.posthog_api_key).toBeUndefined();
    expect(props.authorization).toBeUndefined();
    expect(props.secret).toBeUndefined();
    expect(props.token).toBeUndefined();

    const rec = new FallbackPostHogRecorder();
    await recordReceiptInPostHog(rec, receipt, { secrets: [TEST_KEY, TEST_PH], attachReceipt: true });
    expect(JSON.stringify(rec.toJSON())).not.toContain(TEST_KEY);
    expect(JSON.stringify(rec.toJSON())).not.toContain(TEST_PH);
    expect(JSON.stringify(redactedReceipt(receipt))).not.toContain(String(receipt.signature));
  });
});
