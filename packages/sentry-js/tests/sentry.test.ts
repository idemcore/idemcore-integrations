import { afterEach, describe, expect, it } from "vitest";
import { generateKeyPairSync, sign as cryptoSign } from "node:crypto";
import { inspect } from "node:util";
import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

import {
  FallbackSentryHub,
  FallbackSentrySpan,
  NoOpSentryHub,
  IdemcoreAPIError,
  IdemcoreConfigError,
  IdemcoreSentryClient,
  IdemcoreReceiptError,
  ReceiptLedger,
  buildSpanRecord,
  canonicalPayloadPath,
  canonicalReceiptBytes,
  classifyTarget,
  computeReceiptSha256,
  createIdemcoreSentryClient,
  readReceiptLog,
  recordReceiptInSentry,
  redactedReceipt,
  sanitizeMetadata,
  verifyReceipt,
  IDEMCORE_MODELS,
} from "../src/index.js";
import createDefault from "../src/index.js";

const TEST_KEY = "test-idemcore-placeholder-value";
const TEST_DSN = "https://placeholder-public@sentry.invalid/42";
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
  const d = await mkdtemp(join(tmpdir(), "idemcore-sentry-js-"));
  tmpDirs.push(d);
  return join(d, name);
}

function makeSignedReceipt(extra: Record<string, unknown> = {}) {
  const { privateKey, publicKey } = generateKeyPairSync("ed25519");
  const rawPub = publicKey.export({ format: "der", type: "spki" }).subarray(-32);
  const receipt: Record<string, unknown> = {
    schema_version: "r1",
    key_id: "ed25519-test-key",
    receipt_id: "rcpt_001",
    chain_digest: "c".repeat(64),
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

function mockFetch(handler: (call: Call) => { status?: number; body?: unknown; headers?: Record<string, string> } | Error) {
  const calls: Call[] = [];
  const fn = async (url: string, init?: RequestInit) => {
    const headers: Record<string, string> = {};
    for (const [k, v] of Object.entries((init?.headers ?? {}) as Record<string, string>)) headers[k.toLowerCase()] = v;
    const body = init?.body ? JSON.parse(String(init.body)) : {};
    const call = { url, init: init ?? {}, headers, body };
    calls.push(call);
    const out = handler(call);
    if (out instanceof Error) throw out;
    return new Response(typeof out.body === "string" ? out.body : JSON.stringify(out.body ?? {}), {
      status: out.status ?? 200,
      headers: { "content-type": "application/json", ...(out.headers ?? {}) },
    });
  };
  return { fn: fn as any, calls };
}

function idemcoreFetch(receipt?: Record<string, unknown> | null, content = "xin chao") {
  return mockFetch((call) => ({ status: 200, body: completion(content, receipt, "chatcmpl-1", String(call.body.model)) }));
}

/** Duck-typed @sentry/node v8+ lookalike: startSpan(options, callback). */
class FakeSentryV8 {
  spans: Array<{ options: any; span: FakeV8Span; ended: boolean }> = [];
  breadcrumbs: any[] = [];
  contexts: Record<string, unknown> = {};
  tags: Record<string, unknown> = {};
  captured: any[] = [];
  async startSpan(options: any, callback: (span: FakeV8Span) => any) {
    const span = new FakeV8Span();
    const entry = { options, span, ended: false };
    this.spans.push(entry);
    try {
      return await callback(span);
    } finally {
      entry.ended = true;
    }
  }
  addBreadcrumb(crumb: any) {
    this.breadcrumbs.push(crumb);
  }
  setContext(name: string, ctx: unknown) {
    this.contexts[name] = ctx;
  }
  setTag(k: string, v: unknown) {
    this.tags[k] = v;
  }
  captureException(e: unknown) {
    this.captured.push({ kind: "exception", e });
  }
  captureMessage(m: string, level?: string) {
    this.captured.push({ kind: "message", m, level });
  }
}

class FakeV8Span {
  attributes: Record<string, unknown> = {};
  status: unknown = null;
  setAttribute(k: string, v: unknown) {
    this.attributes[k] = v;
    return this;
  }
  setAttributes(a: Record<string, unknown>) {
    Object.assign(this.attributes, a);
    return this;
  }
  setStatus(s: unknown) {
    this.status = s;
    return this;
  }
}

/** Older Sentry-style span: setData / setTag / setStatus. */
class FakeV7Span {
  data: Record<string, unknown> = {};
  tags: Record<string, unknown> = {};
  status: unknown = null;
  setData(k: string, v: unknown) {
    this.data[k] = v;
  }
  setTag(k: string, v: unknown) {
    this.tags[k] = v;
  }
  setStatus(s: unknown) {
    this.status = s;
  }
}

/** Scope-like object without startSpan: uses getActiveSpan. */
class FakeScope {
  span = new FakeV7Span();
  breadcrumbs: any[] = [];
  contexts: Record<string, unknown> = {};
  getActiveSpan() {
    return this.span;
  }
  addBreadcrumb(b: any) {
    this.breadcrumbs.push(b);
  }
  setContext(n: string, c: unknown) {
    this.contexts[n] = c;
  }
}

/** Hub whose methods throw: observability must never break inference. */
class BrokenSentry {
  startSpan(): any {
    throw new Error("sentry down");
  }
  addBreadcrumb() {
    throw new Error("sentry down");
  }
  setContext() {
    throw new Error("sentry down");
  }
  setTag() {
    throw new Error("sentry down");
  }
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
    expect(verifyReceipt({ ...receipt, output_preview: "changed" }).reason).toBe("invalid_signature");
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
    const c = createIdemcoreSentryClient({ apiKey: TEST_KEY, fetch: idemcoreFetch().fn });
    expect(c.model).toBe("qwen3-30b-a3b-fp8");
    for (const m of IDEMCORE_MODELS) {
      expect(new IdemcoreSentryClient({ apiKey: TEST_KEY, model: m, fetch: idemcoreFetch().fn }).model).toBe(m);
    }
    expect(() => new IdemcoreSentryClient({ apiKey: TEST_KEY, model: "other", fetch: idemcoreFetch().fn })).toThrow(
      IdemcoreConfigError,
    );
    expect(typeof createDefault).toBe("function");
    expect(c.sentry).toBeInstanceOf(FallbackSentryHub);
  });

  it("enforces temperature 0", () => {
    const c = createIdemcoreSentryClient({ apiKey: TEST_KEY, fetch: idemcoreFetch().fn });
    expect(c.temperature).toBe(0);
    expect(c.buildPayload("hi").temperature).toBe(0);
    expect(() => c.buildPayload("hi", { temperature: 0.7 })).toThrow(IdemcoreConfigError);
    expect(() => c.buildPayload("hi", { extraBody: { temperature: 1 } })).toThrow(IdemcoreConfigError);
    expect(() => new IdemcoreSentryClient({ apiKey: TEST_KEY, temperature: 0.5 })).toThrow(IdemcoreConfigError);
    expect(() => new IdemcoreSentryClient({ apiKey: TEST_KEY, extraBody: { temperature: 0.5 } })).toThrow(
      IdemcoreConfigError,
    );
    expect(() => new IdemcoreSentryClient({ apiKey: TEST_KEY, maxTokens: 1.5 })).toThrow(/whole number/);
  });

  it("sends temperature 0 and the bearer key to the Idemcore endpoint", async () => {
    const { receipt } = makeSignedReceipt();
    const f = idemcoreFetch(receipt);
    const c = createIdemcoreSentryClient({ apiKey: TEST_KEY, fetch: f.fn });
    const res = await c.chat([{ role: "user", content: "hello" }], { temperature: 0, model: "qwen3-vl-30b-a3b-fp8" });
    expect(f.calls[0]!.url).toBe("https://api.idemcore.net/v1/chat/completions");
    expect(f.calls[0]!.body.temperature).toBe(0);
    expect(f.calls[0]!.body.stream).toBe(false);
    expect(f.calls[0]!.body.model).toBe("qwen3-vl-30b-a3b-fp8");
    expect(f.calls[0]!.headers.authorization).toBe("Bearer " + TEST_KEY);
    expect(res.content).toBe("xin chao");
    expect(res.requestModel).toBe("qwen3-vl-30b-a3b-fp8");
  });

  it("reads the API key from IDEMCORE_API_KEY and requires one at call time", async () => {
    setEnv("IDEMCORE_API_KEY", TEST_KEY);
    const f = idemcoreFetch(makeSignedReceipt().receipt);
    await createIdemcoreSentryClient({ fetch: f.fn }).chat("hi");
    expect(f.calls[0]!.headers.authorization).toBe("Bearer " + TEST_KEY);
    setEnv("IDEMCORE_API_KEY", undefined);
    const c = createIdemcoreSentryClient({ fetch: idemcoreFetch().fn });
    await expect(c.chat("hi")).rejects.toThrow(IdemcoreConfigError);
  });
});

describe("error paths", () => {
  it("raises IdemcoreAPIError on HTTP errors with keys scrubbed", async () => {
    const f = mockFetch(() => ({ status: 401, body: { error: { message: "bad key " + TEST_KEY } } }));
    const c = createIdemcoreSentryClient({ apiKey: TEST_KEY, fetch: f.fn, maxRetries: 0 });
    const err = await c.chat("hi").catch((e: Error) => e);
    expect(err).toBeInstanceOf(IdemcoreAPIError);
    expect((err as IdemcoreAPIError).status).toBe(401);
    expect((err as Error).message).not.toContain(TEST_KEY);
  });

  it("retries transient errors and then succeeds", async () => {
    const { receipt } = makeSignedReceipt();
    let n = 0;
    const f = mockFetch((call) => {
      n += 1;
      if (n === 1) return { status: 503, body: { error: "busy" } };
      return { status: 200, body: completion("ok", receipt, "x", String(call.body.model)) };
    });
    const c = createIdemcoreSentryClient({ apiKey: TEST_KEY, fetch: f.fn, maxRetries: 1 });
    const res = await c.chat("hi");
    expect(res.verified).toBe(true);
    expect(f.calls.length).toBe(2);
  });

  it("raises IdemcoreAPIError on network failures, non-JSON, and empty choices", async () => {
    const net = mockFetch(() => new Error("socket hang up " + TEST_KEY));
    const c1 = createIdemcoreSentryClient({ apiKey: TEST_KEY, fetch: net.fn, maxRetries: 0 });
    const e1 = await c1.chat("hi").catch((e: Error) => e);
    expect(e1).toBeInstanceOf(IdemcoreAPIError);
    expect((e1 as Error).message).not.toContain(TEST_KEY);

    const bad = mockFetch(() => ({ status: 200, body: "not json" }));
    await expect(createIdemcoreSentryClient({ apiKey: TEST_KEY, fetch: bad.fn }).chat("hi")).rejects.toThrow(/non-JSON/);
    const empty = mockFetch(() => ({ status: 200, body: { choices: [] } }));
    await expect(createIdemcoreSentryClient({ apiKey: TEST_KEY, fetch: empty.fn }).chat("hi")).rejects.toThrow(
      /no choices/,
    );
    await expect(createIdemcoreSentryClient({ apiKey: TEST_KEY }).recordReceipt()).rejects.toThrow(IdemcoreConfigError);
  });

  it("tolerates failing Sentry targets without breaking inference", async () => {
    const { receipt } = makeSignedReceipt();
    const c = createIdemcoreSentryClient({ apiKey: TEST_KEY, fetch: idemcoreFetch(receipt).fn, sentry: new BrokenSentry() });
    const res = await c.chat("hello");
    expect(res.content).toBe("xin chao");
    expect(res.verified).toBe(true);
  });
});

describe("chat and Sentry GenAI spans", () => {
  it("records a GenAI span, breadcrumb, and context with receipt metadata in the fallback hub", async () => {
    const { receipt } = makeSignedReceipt();
    const hub = new FallbackSentryHub();
    const c = createIdemcoreSentryClient({ apiKey: TEST_KEY, fetch: idemcoreFetch(receipt).fn, sentry: hub });
    const res = await c.chat("hello", { tags: { team: "qa" } });
    expect(res.receiptVerified).toBe(true);
    expect(hub.spans.length).toBe(1);
    const span = hub.lastSpan!;
    expect(span).toBeInstanceOf(FallbackSentrySpan);
    expect(span.op).toBe("gen_ai.chat");
    expect(span.name).toBe("chat qwen3-30b-a3b-fp8");
    expect(span.finished).toBe(true);
    expect(span.attributes["gen_ai.system"]).toBe("idemcore");
    expect(span.attributes["gen_ai.operation.name"]).toBe("chat");
    expect(span.attributes["gen_ai.request.model"]).toBe("qwen3-30b-a3b-fp8");
    expect(span.attributes["gen_ai.response.model"]).toBe("qwen3-30b-a3b-fp8");
    expect(span.attributes["gen_ai.usage.input_tokens"]).toBe(11);
    expect(span.attributes["gen_ai.usage.output_tokens"]).toBe(7);
    expect(span.attributes["gen_ai.usage.total_tokens"]).toBe(18);
    expect(span.attributes["idemcore.receipt.present"]).toBe(true);
    expect(span.attributes["idemcore.receipt.sha256"]).toBe(computeReceiptSha256(receipt));
    expect(span.attributes["idemcore.receipt.verified"]).toBe(true);
    expect(span.attributes["idemcore.receipt.key_id"]).toBe("ed25519-test-key");
    expect(span.attributes["idemcore.receipt.id"]).toBe("rcpt_001");
    expect(span.attributes["receipt_id"]).toBe("rcpt_001");
    expect(span.attributes["chain_digest"]).toBe("c".repeat(64));
    expect(span.attributes["model"]).toBe("qwen3-30b-a3b-fp8");
    expect(span.attributes["verified"]).toBe(true);
    expect(span.attributes["idemcore.receipt.reason"]).toBeUndefined();
    expect(span.status).toBe("ok");
    expect(span.tags["idemcore.receipt.verified"]).toBe("true");
    expect(span.tags["idemcore.model"]).toBe("qwen3-30b-a3b-fp8");
    expect(span.tags["team"]).toBe("qa");
    expect(String(span.attributes["idemcore.input"])).toContain("hello");
    expect(String(span.attributes["idemcore.output"])).toContain("xin chao");

    const crumb = hub.lastBreadcrumb!;
    expect(crumb.category).toBe("gen_ai.idemcore");
    expect(crumb.level).toBe("info");
    expect(crumb.data!["idemcore.receipt.verified"]).toBe(true);
    expect(crumb.data!["idemcore.input"]).toBeUndefined();

    const ctx = hub.contexts["idemcore_receipt"] as Record<string, unknown>;
    expect(ctx["receipt_id"]).toBe("rcpt_001");
    expect(ctx["chain_digest"]).toBe("c".repeat(64));
    expect(ctx["verified"]).toBe(true);
    expect(ctx["status"]).toBe("ok");
    expect(hub.tags["idemcore.receipt.sha256"]).toBe(computeReceiptSha256(receipt));
    expect(res.written).toEqual(expect.arrayContaining(["startSpan", "span_data", "addBreadcrumb", "setContext"]));
    expect(res.metadata["idemcore.receipt.verified"]).toBe(true);
  });

  it("uses a duck-typed @sentry/node v8 startSpan callback with attributes", async () => {
    const { receipt } = makeSignedReceipt();
    const sentry = new FakeSentryV8();
    const c = createIdemcoreSentryClient({ apiKey: TEST_KEY, fetch: idemcoreFetch(receipt).fn, sentry });
    const res = await c.chat("hello");
    expect(sentry.spans.length).toBe(1);
    const entry = sentry.spans[0]!;
    expect(entry.options.op).toBe("gen_ai.chat");
    expect(entry.options.attributes["gen_ai.system"]).toBe("idemcore");
    expect(entry.ended).toBe(true);
    expect(entry.span.attributes["idemcore.receipt.verified"]).toBe(true);
    expect(entry.span.attributes["gen_ai.usage.total_tokens"]).toBe(18);
    expect(entry.span.status).toBe("ok");
    expect(sentry.breadcrumbs[0].category).toBe("gen_ai.idemcore");
    expect((sentry.contexts["idemcore_receipt"] as any)["receipt_id"]).toBe("rcpt_001");
    expect(sentry.tags["idemcore.verified"]).toBe("true");
    expect(res.span.targetKind).toBe("hub");
  });

  it("writes plain Sentry-style spans via setData / setTag / setStatus", async () => {
    const { receipt } = makeSignedReceipt();
    const span = new FakeV7Span();
    const c = createIdemcoreSentryClient({ apiKey: TEST_KEY, fetch: idemcoreFetch(receipt).fn, sentry: span });
    const res = await c.chat("hello");
    expect(span.data["idemcore.receipt.sha256"]).toBe(computeReceiptSha256(receipt));
    expect(span.data["gen_ai.system"]).toBe("idemcore");
    expect(span.tags["idemcore.receipt.verified"]).toBe("true");
    expect(span.status).toBe("ok");
    expect(res.written).toContain("span_data");
  });

  it("writes an existing span passed per call and uses scope-like targets", async () => {
    const { receipt } = makeSignedReceipt();
    const hub = new FallbackSentryHub();
    const span = new FakeV7Span();
    const c = createIdemcoreSentryClient({ apiKey: TEST_KEY, fetch: idemcoreFetch(receipt).fn, sentry: hub });
    await c.chat("hello", { span });
    expect(hub.spans.length).toBe(0);
    expect(span.data["idemcore.receipt.verified"]).toBe(true);
    expect(hub.breadcrumbs.length).toBe(1);

    const scope = new FakeScope();
    await c.chat("hello", { sentry: scope });
    expect(scope.span.data["receipt_id"]).toBe("rcpt_001");
    expect(scope.breadcrumbs.length).toBe(1);
    expect(scope.contexts["idemcore_receipt"]).toBeDefined();
  });

  it("marks missing receipts as unverified with reason and warning breadcrumb", async () => {
    const hub = new FallbackSentryHub();
    const c = createIdemcoreSentryClient({ apiKey: TEST_KEY, fetch: idemcoreFetch(null).fn, sentry: hub });
    const res = await c.chat("hello");
    expect(res.verified).toBe(false);
    expect(res.span.metadata["idemcore.receipt.present"]).toBe(false);
    expect(res.span.metadata["idemcore.receipt.reason"]).toBe("missing_receipt");
    expect(hub.lastSpan!.status).toBe("internal_error");
    expect(hub.lastBreadcrumb!.level).toBe("warning");
    expect((hub.contexts["idemcore_receipt"] as any)["idemcore.receipt.reason"]).toBe("missing_receipt");
  });

  it("marks tampered and malformed receipts as unverified", async () => {
    const { receipt } = makeSignedReceipt();
    const hub = new FallbackSentryHub();
    const c = createIdemcoreSentryClient({
      apiKey: TEST_KEY,
      fetch: idemcoreFetch({ ...receipt, output_preview: "changed" }).fn,
      sentry: hub,
    });
    const res = await c.chat("hello");
    expect(res.verified).toBe(false);
    expect(res.span.metadata["idemcore.receipt.present"]).toBe(true);
    expect(res.span.metadata["idemcore.receipt.verified"]).toBe(false);
    expect(res.span.metadata["idemcore.receipt.reason"]).toBe("invalid_signature");
    expect(hub.lastSpan!.status).toBe("data_loss");

    const c2 = createIdemcoreSentryClient({
      apiKey: TEST_KEY,
      fetch: idemcoreFetch({ ...receipt, signature: "!!" }).fn,
      sentry: hub,
    });
    expect((await c2.chat("hello")).verified).toBe(false);
  });

  it("records unverified when verification is disabled", async () => {
    const { receipt } = makeSignedReceipt();
    const hub = new FallbackSentryHub();
    const c = createIdemcoreSentryClient({
      apiKey: TEST_KEY,
      fetch: idemcoreFetch(receipt).fn,
      sentry: hub,
      verifyReceipts: false,
    });
    const res = await c.chat("hello");
    expect(res.verified).toBe(false);
    expect(res.span.metadata["idemcore.receipt.verified"]).toBe(false);
  });

  it("captures unverified receipts when captureErrors is requested", async () => {
    const hub = new FallbackSentryHub();
    await recordReceiptInSentry(hub, null, { captureErrors: true });
    expect(hub.captured.length).toBe(1);
    expect(hub.captured[0]!.kind).toBe("message");
    const ok = makeSignedReceipt().receipt;
    await recordReceiptInSentry(hub, ok, { captureErrors: true });
    expect(hub.captured.length).toBe(1);
  });
});

describe("disabled and no-op mode", () => {
  it("disabled client still runs inference and verification without spans or Sentry", async () => {
    const { receipt } = makeSignedReceipt();
    const hub = new FallbackSentryHub();
    const c = createIdemcoreSentryClient({
      apiKey: TEST_KEY,
      fetch: idemcoreFetch(receipt).fn,
      enabled: false,
      sentry: hub,
    });
    const res = await c.chat("hello");
    expect(res.content).toBe("xin chao");
    expect(res.verified).toBe(true);
    expect(c.sentry).toBeInstanceOf(NoOpSentryHub);
    expect(hub.spans.length).toBe(0);
    expect(hub.breadcrumbs.length).toBe(0);
    expect(Object.keys(hub.contexts).length).toBe(0);
    expect(res.written).toEqual([]);
    expect(c.ledger.size).toBe(1);
  });

  it("record: false and NoOpSentryHub write nothing", async () => {
    const { receipt } = makeSignedReceipt();
    const hub = new FallbackSentryHub();
    const c = createIdemcoreSentryClient({ apiKey: TEST_KEY, fetch: idemcoreFetch(receipt).fn, sentry: hub });
    const res = await c.chat("hello", { record: false });
    expect(hub.spans.length).toBe(0);
    expect(res.verified).toBe(true);
    const noop = new NoOpSentryHub();
    const rec = await recordReceiptInSentry(noop, receipt);
    expect(rec.written).toEqual([]);
    expect(rec.verified).toBe(true);
    expect(classifyTarget(noop)).toBe("noop");
    expect(classifyTarget(null)).toBe("noop");
    expect(classifyTarget(new FallbackSentryHub())).toBe("fallback");
    expect(classifyTarget(new FakeV7Span())).toBe("span");
  });

  it("disabled client with strictReceipts still fails closed", async () => {
    const c = createIdemcoreSentryClient({ apiKey: TEST_KEY, fetch: idemcoreFetch(null).fn, enabled: false, strictReceipts: true });
    await expect(c.chat("hello")).rejects.toThrow(IdemcoreReceiptError);
  });
});

describe("privacy, payloads, and strict mode", () => {
  it("privacyMode redacts prompt and output while keeping receipt proofs", async () => {
    const { receipt } = makeSignedReceipt();
    const hub = new FallbackSentryHub();
    const c = createIdemcoreSentryClient({
      apiKey: TEST_KEY,
      fetch: idemcoreFetch(receipt, "secret answer").fn,
      sentry: hub,
      privacyMode: true,
    });
    await c.chat("private prompt");
    const span = hub.lastSpan!;
    expect(span.attributes["idemcore.input"]).toBe("[redacted]");
    expect(span.attributes["idemcore.output"]).toBe("[redacted]");
    const view = JSON.stringify(hub.toJSON());
    expect(view).not.toContain("private prompt");
    expect(view).not.toContain("secret answer");
    expect(span.attributes["idemcore.receipt.sha256"]).toBe(computeReceiptSha256(receipt));
    expect(span.attributes["idemcore.receipt.verified"]).toBe(true);
  });

  it("attaches the redacted canonical receipt payload receipts/<sha256>.json", async () => {
    const { receipt } = makeSignedReceipt({ internal_compute: "compute-detail" });
    const hub = new FallbackSentryHub();
    const c = createIdemcoreSentryClient({
      apiKey: TEST_KEY,
      fetch: idemcoreFetch(receipt).fn,
      sentry: hub,
      attachReceipts: true,
    });
    await c.chat("hello");
    const digest = computeReceiptSha256(receipt);
    const path = "receipts/" + digest + ".json";
    expect(canonicalPayloadPath(digest)).toBe(path);
    const rawPayload = hub.lastSpan!.attributes[path];
    const payload = (typeof rawPayload === "string" ? JSON.parse(rawPayload) : rawPayload) as Record<string, unknown>;
    expect(payload).toBeDefined();
    expect(payload.signature).toBeUndefined();
    expect(payload.public_key).toBeUndefined();
    expect(payload.internal_compute).toBeUndefined();
    expect(payload.receipt_id).toBe("rcpt_001");
    const red = redactedReceipt(receipt as any);
    expect(red.signature).toBeUndefined();
    expect((hub.contexts["idemcore_receipt"] as any)[path]).toBeDefined();
  });

  it("strictReceipts records failure span data, breadcrumb, and context, then throws IdemcoreReceiptError", async () => {
    const { receipt } = makeSignedReceipt();
    const hub = new FallbackSentryHub();
    const c = createIdemcoreSentryClient({
      apiKey: TEST_KEY,
      fetch: idemcoreFetch({ ...receipt, output_preview: "x" }).fn,
      sentry: hub,
      strictReceipts: true,
    });
    const err = (await c.chat("hello").catch((e: unknown) => e)) as IdemcoreReceiptError;
    expect(err).toBeInstanceOf(IdemcoreReceiptError);
    expect(err.verification.reason).toBe("invalid_signature");
    expect(hub.spans.length).toBe(1);
    expect(hub.lastSpan!.attributes["idemcore.receipt.verified"]).toBe(false);
    expect(hub.lastSpan!.attributes["idemcore.receipt.reason"]).toBe("invalid_signature");
    expect(hub.lastBreadcrumb!.level).toBe("warning");
    expect((hub.contexts["idemcore_receipt"] as any)["verified"]).toBe(false);
  });

  it("strictReceipts works with a duck-typed v8 target", async () => {
    const sentry = new FakeSentryV8();
    await expect(recordReceiptInSentry(sentry, null, { strictReceipts: true })).rejects.toThrow(IdemcoreReceiptError);
    expect(sentry.spans.length).toBe(1);
    expect(sentry.spans[0]!.ended).toBe(true);
    expect(sentry.breadcrumbs.length).toBe(1);
  });
});

describe("recordReceiptInSentry helper and targets", () => {
  it("verifies offline and builds the span record", async () => {
    const { receipt } = makeSignedReceipt();
    const hub = new FallbackSentryHub();
    const rec = await recordReceiptInSentry(hub, receipt, { usage: { input_tokens: 3, output_tokens: 2 } });
    expect(rec.verified).toBe(true);
    expect(rec.op).toBe("gen_ai.chat");
    expect(rec.data["gen_ai.usage.input_tokens"]).toBe(3);
    expect(rec.metadata["chain_digest"]).toBe("c".repeat(64));
    expect(hub.spans.length).toBe(1);
    const built = buildSpanRecord(receipt as any, verifyReceipt(receipt), { errorType: "TimeoutError" });
    expect(built.status).toBe("internal_error");
    expect(built.breadcrumb.level).toBe("error");
    expect(built.data["idemcore.error.type"]).toBe("TimeoutError");
  });

  it("sanitizes metadata", () => {
    const clean = sanitizeMetadata({
      api_key: "x",
      authorization: "Bearer y",
      dsn: TEST_DSN,
      signature: "s",
      nested: { public_key: "p", ok: 1 },
      text: "Bearer abc",
    }) as any;
    expect(clean.api_key).toBeUndefined();
    expect(clean.authorization).toBeUndefined();
    expect(clean.dsn).toBeUndefined();
    expect(clean.signature).toBeUndefined();
    expect(clean.nested.public_key).toBeUndefined();
    expect(clean.nested.ok).toBe(1);
    expect(clean.text).toBe("[redacted]");
  });

  it("supports startSpan without a callback and startInactiveSpan", async () => {
    const { receipt } = makeSignedReceipt();
    const spans: FakeV7Span[] = [];
    const legacy = {
      startSpan() {
        const s = new FakeV7Span();
        spans.push(s);
        return s;
      },
      breadcrumbs: [] as any[],
      addBreadcrumb(b: any) {
        this.breadcrumbs.push(b);
      },
    };
    const rec = await recordReceiptInSentry(legacy, receipt);
    expect(spans.length).toBe(1);
    expect(spans[0]!.data["idemcore.receipt.verified"]).toBe(true);
    expect(rec.written).toContain("startSpan");

    const inactive: FakeV8Span[] = [];
    let ended = 0;
    const mod = {
      startInactiveSpan() {
        const s = new FakeV8Span() as FakeV8Span & { end(): void };
        s.end = () => {
          ended += 1;
        };
        inactive.push(s);
        return s;
      },
    };
    await recordReceiptInSentry(mod, receipt);
    expect(inactive.length).toBe(1);
    expect(inactive[0]!.attributes["receipt_id"]).toBe("rcpt_001");
    expect(ended).toBe(1);
  });

  it("recordReceipt re-records the last completion on another target", async () => {
    const { receipt } = makeSignedReceipt();
    const c = createIdemcoreSentryClient({ apiKey: TEST_KEY, fetch: idemcoreFetch(receipt).fn });
    await c.chat("hello");
    const other = new FallbackSentryHub();
    const rec = await c.recordReceipt({ target: other });
    expect(rec.verified).toBe(true);
    expect(other.spans.length).toBe(1);
    expect((c.sentry as FallbackSentryHub).spans.length).toBe(1);
  });
});

describe("ledger and JSONL log", () => {
  it("keeps full signed receipts for offline re-verification and writes JSONL", async () => {
    const { receipt } = makeSignedReceipt();
    const path = await tmpFile();
    const c = createIdemcoreSentryClient({ apiKey: TEST_KEY, fetch: idemcoreFetch(receipt).fn, receiptLogPath: path });
    await c.chat("hello");
    expect(c.receipts.length).toBe(1);
    expect(verifyReceipt(c.lastReceipt).valid).toBe(true);
    expect(c.lastReceipt!.signature).toBe(receipt.signature);
    expect(JSON.stringify(c.lastReceipt)).not.toContain(TEST_KEY);
    const lines = (await readFile(path, "utf8")).trim().split("\n");
    expect(lines.length).toBe(1);
    const log = await readReceiptLog(path);
    expect(log.length).toBe(1);
    const ledger = new ReceiptLedger();
    ledger.record(receipt as any);
    expect(ledger.size).toBe(1);
  });
});

describe("no secret leakage", () => {
  it("never leaks API keys, DSNs, auth headers, signatures, public keys, or internal fields", async () => {
    setEnv("SENTRY_DSN", TEST_DSN);
    const { receipt } = makeSignedReceipt({
      internal_compute: "compute-detail",
      hardware_id: "hw-1",
      echoed: "key " + TEST_KEY,
    });
    const hub = new FallbackSentryHub();
    const fake = new FakeSentryV8();
    const c = createIdemcoreSentryClient({
      apiKey: TEST_KEY,
      fetch: idemcoreFetch(receipt).fn,
      sentry: hub,
      attachReceipts: true,
      headers: { "x-extra": "v" },
      metadata: { sentry_dsn: TEST_DSN, team: "qa" },
    });
    const res = await c.chat("hello " + TEST_KEY);
    await c.chat("again", { sentry: fake });
    const secrets = [
      TEST_KEY,
      TEST_DSN,
      "placeholder-public",
      String(receipt.signature),
      String(receipt.public_key),
      "compute-detail",
      "hw-1",
    ];
    const views = [
      JSON.stringify(c),
      inspect(c, { depth: 10, showHidden: false }),
      JSON.stringify(hub.toJSON()),
      JSON.stringify(fake.spans.map((s) => ({ options: s.options, attributes: s.span.attributes, status: s.span.status }))),
      JSON.stringify(fake.breadcrumbs),
      JSON.stringify(fake.contexts),
      JSON.stringify(fake.tags),
      JSON.stringify(res.span),
      JSON.stringify(res.metadata),
    ];
    for (const view of views) {
      for (const s of secrets) expect(view).not.toContain(s);
      expect(view).not.toContain("Bearer");
    }
    expect(Object.keys(c)).not.toContain("apiKey");
    expect(Object.keys(c)).not.toContain("sentryDsn");
    expect(JSON.stringify(res.span.inputData)).toContain("[redacted]");
  });

  it("does not leak secrets on strict failure", async () => {
    setEnv("SENTRY_DSN", TEST_DSN);
    const { receipt } = makeSignedReceipt({ internal_compute: "compute-detail" });
    const tampered = { ...receipt, output_preview: "x" };
    const hub = new FallbackSentryHub();
    const c = createIdemcoreSentryClient({
      apiKey: TEST_KEY,
      fetch: idemcoreFetch(tampered).fn,
      sentry: hub,
      strictReceipts: true,
      attachReceipts: true,
    });
    const err = (await c.chat("hello").catch((e: unknown) => e)) as IdemcoreReceiptError;
    const view = JSON.stringify({ m: err.message, s: err.spanRecord, o: hub.toJSON(), c });
    for (const s of [TEST_KEY, TEST_DSN, String(receipt.signature), String(receipt.public_key), "compute-detail"]) {
      expect(view).not.toContain(s);
    }
  });

  it("does not leak secrets through helper span records", async () => {
    const { receipt } = makeSignedReceipt();
    const rec = await recordReceiptInSentry(null, receipt, {
      attachReceipt: true,
      metadata: { authorization: "Bearer " + TEST_KEY, apiKey: TEST_KEY, dsn: TEST_DSN },
      tags: { token: TEST_KEY },
      secrets: [TEST_KEY, TEST_DSN],
      inputData: { prompt: TEST_KEY },
    });
    const view = JSON.stringify(rec);
    for (const s of [TEST_KEY, TEST_DSN, String(receipt.signature), String(receipt.public_key)]) expect(view).not.toContain(s);
  });
});
