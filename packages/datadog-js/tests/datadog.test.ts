import { afterEach, describe, expect, it } from "vitest";
import { generateKeyPairSync, sign as cryptoSign } from "node:crypto";
import { inspect } from "node:util";
import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

import {
  FallbackDatadogLLMObs,
  FallbackLLMSpan,
  NoOpDatadogLLMObs,
  IdemcoreAPIError,
  IdemcoreConfigError,
  IdemcoreDatadogClient,
  IdemcoreReceiptError,
  ReceiptLedger,
  buildSpanRecord,
  canonicalPayloadPath,
  canonicalReceiptBytes,
  classifyTarget,
  computeReceiptSha256,
  createIdemcoreDatadogClient,
  readReceiptLog,
  recordReceiptInDatadog,
  redactedReceipt,
  sanitizeMetadata,
  verifyReceipt,
  IDEMCORE_MODELS,
} from "../src/index.js";
import createDefault from "../src/index.js";

const TEST_KEY = "test-idemcore-placeholder-value";
const TEST_DD = "test-datadog-placeholder-value";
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
  const d = await mkdtemp(join(tmpdir(), "idemcore-datadog-js-"));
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

/** Duck-typed dd-trace LLMObs lookalike using the Node.js API shape. */
class FakeLLMObs {
  traces: Array<{ options: any; span: FakeSpan }> = [];
  annotations: Array<{ span: any; data: any }> = [];
  evaluations: Array<{ ctx: any; evaluation: any }> = [];
  exports = 0;
  async trace(options: any, fn: (span: FakeSpan) => any) {
    const span = new FakeSpan();
    this.traces.push({ options, span });
    const out = await fn(span);
    span.finished = true;
    return out;
  }
  annotate(span: any, data: any) {
    this.annotations.push({ span, data });
  }
  submitEvaluation(ctx: any, evaluation: any) {
    this.evaluations.push({ ctx, evaluation });
  }
  exportSpan(span: FakeSpan) {
    this.exports += 1;
    return { spanId: span.spanId, traceId: span.traceId };
  }
}

class FakeSpan {
  spanId = "abc123";
  traceId = "def456";
  tags: Record<string, unknown> = {};
  finished = false;
  setTag(k: string, v: unknown) {
    this.tags[k] = v;
    return this;
  }
  addTags(t: Record<string, unknown>) {
    Object.assign(this.tags, t);
    return this;
  }
}

class SetTagOnlySpan {
  tags: Record<string, unknown> = {};
  setTag(k: string, v: unknown) {
    this.tags[k] = v;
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
    const c = createIdemcoreDatadogClient({ apiKey: TEST_KEY, fetch: idemcoreFetch().fn });
    expect(c.model).toBe("qwen3-30b-a3b-fp8");
    for (const m of IDEMCORE_MODELS) {
      expect(new IdemcoreDatadogClient({ apiKey: TEST_KEY, model: m, fetch: idemcoreFetch().fn }).model).toBe(m);
    }
    expect(() => new IdemcoreDatadogClient({ apiKey: TEST_KEY, model: "other", fetch: idemcoreFetch().fn })).toThrow(
      IdemcoreConfigError,
    );
    expect(typeof createDefault).toBe("function");
  });

  it("enforces temperature 0", () => {
    const c = createIdemcoreDatadogClient({ apiKey: TEST_KEY, fetch: idemcoreFetch().fn });
    expect(c.temperature).toBe(0);
    expect(c.buildPayload("hi").temperature).toBe(0);
    expect(() => c.buildPayload("hi", { temperature: 0.7 })).toThrow(IdemcoreConfigError);
    expect(() => c.buildPayload("hi", { extraBody: { temperature: 1 } })).toThrow(IdemcoreConfigError);
    expect(() => new IdemcoreDatadogClient({ apiKey: TEST_KEY, temperature: 0.5 })).toThrow(IdemcoreConfigError);
    expect(() => new IdemcoreDatadogClient({ apiKey: TEST_KEY, extraBody: { temperature: 0.5 } })).toThrow(
      IdemcoreConfigError,
    );
    expect(() => new IdemcoreDatadogClient({ apiKey: TEST_KEY, maxTokens: 1.5 })).toThrow(/whole number/);
  });

  it("sends temperature 0 and the bearer key to the Idemcore endpoint", async () => {
    const { receipt } = makeSignedReceipt();
    const f = idemcoreFetch(receipt);
    const c = createIdemcoreDatadogClient({ apiKey: TEST_KEY, fetch: f.fn });
    const res = await c.chat([{ role: "user", content: "hello" }], { temperature: 0, model: "qwen3-vl-30b-a3b-fp8" });
    expect(f.calls[0]!.url).toBe("https://api.idemcore.net/v1/chat/completions");
    expect(f.calls[0]!.body.temperature).toBe(0);
    expect(f.calls[0]!.body.stream).toBe(false);
    expect(f.calls[0]!.body.model).toBe("qwen3-vl-30b-a3b-fp8");
    expect(f.calls[0]!.headers.authorization).toBe("Bearer " + TEST_KEY);
    expect(res.content).toBe("xin chao");
  });

  it("reads the API key from IDEMCORE_API_KEY and requires one at call time", async () => {
    setEnv("IDEMCORE_API_KEY", TEST_KEY);
    const f = idemcoreFetch(makeSignedReceipt().receipt);
    await createIdemcoreDatadogClient({ fetch: f.fn }).chat("hi");
    expect(f.calls[0]!.headers.authorization).toBe("Bearer " + TEST_KEY);
    setEnv("IDEMCORE_API_KEY", undefined);
    const c = createIdemcoreDatadogClient({ fetch: idemcoreFetch().fn });
    await expect(c.chat("hi")).rejects.toThrow(IdemcoreConfigError);
  });
});

describe("error paths", () => {
  it("raises IdemcoreAPIError on HTTP errors with keys scrubbed", async () => {
    const f = mockFetch(() => ({ status: 401, body: { error: { message: "bad key " + TEST_KEY } } }));
    const c = createIdemcoreDatadogClient({ apiKey: TEST_KEY, fetch: f.fn, maxRetries: 0 });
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
    const c = createIdemcoreDatadogClient({ apiKey: TEST_KEY, fetch: f.fn, maxRetries: 1 });
    const res = await c.chat("hi");
    expect(res.verified).toBe(true);
    expect(f.calls.length).toBe(2);
  });

  it("raises IdemcoreAPIError on network failures, non-JSON, and empty choices", async () => {
    const net = mockFetch(() => new Error("socket hang up " + TEST_KEY));
    const c1 = createIdemcoreDatadogClient({ apiKey: TEST_KEY, fetch: net.fn, maxRetries: 0 });
    const e1 = await c1.chat("hi").catch((e: Error) => e);
    expect(e1).toBeInstanceOf(IdemcoreAPIError);
    expect((e1 as Error).message).not.toContain(TEST_KEY);

    const bad = mockFetch(() => ({ status: 200, body: "not json" }));
    await expect(createIdemcoreDatadogClient({ apiKey: TEST_KEY, fetch: bad.fn }).chat("hi")).rejects.toThrow(
      /non-JSON/,
    );
    const empty = mockFetch(() => ({ status: 200, body: { choices: [] } }));
    await expect(createIdemcoreDatadogClient({ apiKey: TEST_KEY, fetch: empty.fn }).chat("hi")).rejects.toThrow(
      /no choices/,
    );
    await expect(createIdemcoreDatadogClient({ apiKey: TEST_KEY }).recordReceipt()).rejects.toThrow(IdemcoreConfigError);
  });
});

describe("chat and Datadog LLM spans", () => {
  it("records an LLM span with receipt metadata, tags, metrics, and evaluation in the fallback", async () => {
    const { receipt } = makeSignedReceipt();
    const obs = new FallbackDatadogLLMObs({ mlApp: "demo-app" });
    const c = createIdemcoreDatadogClient({ apiKey: TEST_KEY, fetch: idemcoreFetch(receipt).fn, llmobs: obs });
    const res = await c.chat("hello", { tags: { team: "qa" } });
    expect(res.receiptVerified).toBe(true);
    expect(res.written).toEqual(expect.arrayContaining(["trace", "annotate", "submit_evaluation"]));
    expect(obs.spans.length).toBe(1);
    const span = obs.spans[0]!;
    expect(span.modelProvider).toBe("idemcore");
    expect(span.modelName).toBe("qwen3-30b-a3b-fp8");
    expect(span.mlApp).toBe("demo-app");
    expect(span.finished).toBe(true);
    expect(span.metadata["idemcore.receipt.present"]).toBe(true);
    expect(span.metadata["idemcore.receipt.verified"]).toBe(true);
    expect(span.metadata["idemcore.receipt.sha256"]).toBe(computeReceiptSha256(receipt));
    expect(span.metadata["idemcore.receipt.key_id"]).toBe("ed25519-test-key");
    expect(span.metadata["idemcore.receipt.id"]).toBe("rcpt_001");
    expect(span.metadata["receipt_id"]).toBe("rcpt_001");
    expect(span.metadata["chain_digest"]).toBe("c".repeat(64));
    expect(span.metadata["model"]).toBe("qwen3-30b-a3b-fp8");
    expect(span.metadata["verified"]).toBe(true);
    expect(span.metadata["idemcore.receipt.reason"]).toBeUndefined();
    expect(span.metrics["idemcore_receipt_verified"]).toBe(1);
    expect(span.tags["team"]).toBe("qa");
    expect(span.tags["idemcore.receipt.verified"]).toBe("true");
    expect(span.inputData).toEqual([{ role: "user", content: "hello" }]);
    expect(span.outputData).toEqual([{ role: "assistant", content: "xin chao" }]);
    expect(obs.evaluations.length).toBe(1);
    expect(obs.evaluations[0]).toMatchObject({ label: "idemcore_receipt_verified", metricType: "score", value: 1 });
    expect(res.span.spanContext?.spanId).toBe(span.spanId);
    expect(c.lastReceipt).toEqual(receipt);
    expect(c.receipts.length).toBe(1);
  });

  it("uses a duck-typed dd-trace LLMObs (trace/annotate/submitEvaluation/exportSpan)", async () => {
    const { receipt } = makeSignedReceipt();
    const obs = new FakeLLMObs();
    expect(classifyTarget(obs)).toBe("llmobs");
    const c = createIdemcoreDatadogClient({ apiKey: TEST_KEY, fetch: idemcoreFetch(receipt).fn, llmobs: obs, mlApp: "app" });
    const res = await c.chat("hello");
    expect(obs.traces[0]!.options).toMatchObject({ kind: "llm", name: "idemcore.chat", modelProvider: "idemcore", mlApp: "app" });
    expect(obs.annotations[0]!.span).toBe(obs.traces[0]!.span);
    expect(obs.annotations[0]!.data.metadata["idemcore.receipt.verified"]).toBe(true);
    expect(obs.evaluations[0]!.ctx).toEqual({ spanId: "abc123", traceId: "def456" });
    expect(obs.evaluations[0]!.evaluation).toMatchObject({ label: "idemcore_receipt_verified", metricType: "score", value: 1 });
    expect(res.span.spanContext).toEqual({ spanId: "abc123", traceId: "def456" });
    expect(obs.traces[0]!.span.finished).toBe(true);
  });

  it("tags plain dd-trace-style spans via addTags and setTag", async () => {
    const { receipt } = makeSignedReceipt();
    const span = new FakeSpan();
    expect(classifyTarget(span)).toBe("span");
    const c = createIdemcoreDatadogClient({ apiKey: TEST_KEY, fetch: idemcoreFetch(receipt).fn, llmobs: span });
    const res = await c.chat("hello");
    expect(res.written).toEqual(["span_tags"]);
    expect(span.tags["idemcore.receipt.verified"]).toBe("true");
    expect(span.tags["idemcore.model"]).toBe("qwen3-30b-a3b-fp8");
    expect(span.tags["idemcore_receipt_verified"]).toBe("1");
    expect(JSON.parse(String(span.tags["idemcore.input"]))).toEqual([{ role: "user", content: "hello" }]);

    const single = new SetTagOnlySpan();
    await recordReceiptInDatadog(single, receipt);
    expect(single.tags["idemcore.receipt.sha256"]).toBe(computeReceiptSha256(receipt));

    const obs = new FallbackDatadogLLMObs();
    const fb = new FallbackLLMSpan("manual");
    await c.recordReceipt({ target: obs, span: fb });
    expect(fb.metadata["idemcore.receipt.verified"]).toBe(true);
  });

  it("marks missing, tampered, and malformed receipts as unverified with reason and score 0", async () => {
    const { receipt } = makeSignedReceipt();
    const obs = new FallbackDatadogLLMObs();
    const missing = createIdemcoreDatadogClient({ apiKey: TEST_KEY, fetch: idemcoreFetch(null).fn, llmobs: obs });
    const r1 = await missing.chat("hello");
    expect(r1.receiptVerified).toBe(false);
    expect(obs.spans[0]!.metadata["idemcore.receipt.present"]).toBe(false);
    expect(obs.spans[0]!.metadata["idemcore.receipt.reason"]).toBe("missing_receipt");
    expect(obs.evaluations[0]!.value).toBe(0);

    const tampered = { ...receipt, output_preview: "tampered" };
    const t = createIdemcoreDatadogClient({ apiKey: TEST_KEY, fetch: idemcoreFetch(tampered).fn, llmobs: obs });
    await t.chat("hello");
    expect(obs.spans[1]!.metadata["idemcore.receipt.present"]).toBe(true);
    expect(obs.spans[1]!.metadata["idemcore.receipt.verified"]).toBe(false);
    expect(obs.spans[1]!.metadata["idemcore.receipt.reason"]).toBe("invalid_signature");
    expect(obs.evaluations[1]!.value).toBe(0);

    const malformed = { ...receipt, signature: "not-a-signature" };
    const m = createIdemcoreDatadogClient({ apiKey: TEST_KEY, fetch: idemcoreFetch(malformed).fn, llmobs: obs });
    await m.chat("hello");
    expect(obs.spans[2]!.metadata["idemcore.receipt.verified"]).toBe(false);
    expect(obs.evaluations[2]!.value).toBe(0);
  });

  it("records unverified when verification is disabled", async () => {
    const { receipt } = makeSignedReceipt();
    const obs = new FallbackDatadogLLMObs();
    const c = createIdemcoreDatadogClient({ apiKey: TEST_KEY, fetch: idemcoreFetch(receipt).fn, llmobs: obs, verifyReceipts: false });
    const res = await c.chat("hello");
    expect(res.receiptVerified).toBe(false);
    expect(res.metadata["idemcore.receipt.verified"]).toBe(false);
  });
});

describe("disabled and no-op mode", () => {
  it("disabled client still runs inference and verification without spans or dd-trace", async () => {
    const { receipt } = makeSignedReceipt();
    const obs = new FallbackDatadogLLMObs();
    const c = createIdemcoreDatadogClient({ apiKey: TEST_KEY, fetch: idemcoreFetch(receipt).fn, llmobs: obs, enabled: false });
    expect(c.llmobs).toBeInstanceOf(NoOpDatadogLLMObs);
    const res = await c.chat("hello");
    expect(res.content).toBe("xin chao");
    expect(res.receiptVerified).toBe(true);
    expect(res.written).toEqual([]);
    expect(res.metadata["idemcore.receipt.verified"]).toBe(true);
    expect(obs.spans.length).toBe(0);
    await c.recordReceipt({ target: obs });
    expect(obs.spans.length).toBe(0);
    expect(c.ledger.size).toBe(1);
  });

  it("record: false and NoOpDatadogLLMObs write nothing", async () => {
    const { receipt } = makeSignedReceipt();
    const obs = new FallbackDatadogLLMObs();
    const c = createIdemcoreDatadogClient({ apiKey: TEST_KEY, fetch: idemcoreFetch(receipt).fn, llmobs: obs });
    const res = await c.chat("hello", { record: false });
    expect(res.written).toEqual([]);
    expect(obs.spans.length).toBe(0);
    const noop = new NoOpDatadogLLMObs();
    expect(classifyTarget(noop)).toBe("noop");
    const rec = await recordReceiptInDatadog(noop, receipt);
    expect(rec.written).toEqual([]);
    expect(rec.verified).toBe(true);
    const none = await recordReceiptInDatadog(null, receipt);
    expect(none.written).toEqual([]);
    obs.clear();
    expect(obs.spans.length).toBe(0);
  });

  it("disabled client with strictReceipts still fails closed", async () => {
    const c = createIdemcoreDatadogClient({ apiKey: TEST_KEY, fetch: idemcoreFetch(null).fn, enabled: false, strictReceipts: true });
    await expect(c.chat("hello")).rejects.toBeInstanceOf(IdemcoreReceiptError);
  });
});

describe("privacy, payloads, and strict mode", () => {
  it("privacyMode redacts prompt and output while keeping receipt proofs", async () => {
    const { receipt } = makeSignedReceipt();
    const obs = new FallbackDatadogLLMObs();
    const c = createIdemcoreDatadogClient({ apiKey: TEST_KEY, fetch: idemcoreFetch(receipt).fn, llmobs: obs, privacyMode: true });
    await c.chat("secret prompt text");
    const span = obs.spans[0]!;
    expect(span.inputData).toBe("[redacted]");
    expect(span.outputData).toBe("[redacted]");
    expect(JSON.stringify(span.toJSON())).not.toContain("secret prompt text");
    expect(JSON.stringify(span.toJSON())).not.toContain("xin chao");
    expect(span.metadata["idemcore.receipt.sha256"]).toBe(computeReceiptSha256(receipt));
    expect(obs.evaluations[0]!.value).toBe(1);

    const plainSpan = new FakeSpan();
    await recordReceiptInDatadog(plainSpan, receipt, { inputData: "p", outputData: "o", privacyMode: true });
    expect(plainSpan.tags["idemcore.input"]).toBe("[redacted]");
    expect(plainSpan.tags["idemcore.output"]).toBe("[redacted]");

    const c2 = createIdemcoreDatadogClient({ apiKey: TEST_KEY, fetch: idemcoreFetch(receipt).fn, llmobs: obs });
    await c2.chat("visible", { privacyMode: true });
    expect(obs.spans[1]!.inputData).toBe("[redacted]");
  });

  it("attaches the redacted canonical receipt payload receipts/<sha256>.json", async () => {
    const { receipt } = makeSignedReceipt({ compute_node: "internal-node", api_key: "leak" });
    const digest = computeReceiptSha256(receipt);
    expect(canonicalPayloadPath(digest)).toBe("receipts/" + digest + ".json");
    expect(canonicalPayloadPath("nope")).toBeNull();
    const obs = new FallbackDatadogLLMObs();
    const c = createIdemcoreDatadogClient({ apiKey: TEST_KEY, fetch: idemcoreFetch(receipt).fn, llmobs: obs, attachReceipts: true });
    await c.chat("hello");
    const payload = obs.spans[0]!.metadata["receipts/" + digest + ".json"] as Record<string, unknown>;
    expect(payload).toBeTruthy();
    expect(payload.signature).toBeUndefined();
    expect(payload.public_key).toBeUndefined();
    expect(payload.compute_node).toBeUndefined();
    expect(payload.api_key).toBeUndefined();
    expect(payload.receipt_id).toBe("rcpt_001");
    const red = redactedReceipt(receipt);
    expect(red.signature).toBeUndefined();
    const span = new FakeSpan();
    await recordReceiptInDatadog(span, receipt, { attachReceipt: true });
    expect(JSON.parse(String(span.tags["receipts/" + digest + ".json"])).receipt_id).toBe("rcpt_001");
  });

  it("strictReceipts annotates failure, submits 0, then throws IdemcoreReceiptError", async () => {
    const { receipt } = makeSignedReceipt();
    const obs = new FallbackDatadogLLMObs();
    const tampered = { ...receipt, output_preview: "tampered" };
    const c = createIdemcoreDatadogClient({ apiKey: TEST_KEY, fetch: idemcoreFetch(tampered).fn, llmobs: obs, strictReceipts: true });
    const err = await c.chat("hello").catch((e: unknown) => e);
    expect(err).toBeInstanceOf(IdemcoreReceiptError);
    expect((err as IdemcoreReceiptError).verification.reason).toBe("invalid_signature");
    expect((err as IdemcoreReceiptError).spanRecord?.evaluation.value).toBe(0);
    expect(obs.spans.length).toBe(1);
    expect(obs.spans[0]!.metadata["idemcore.receipt.reason"]).toBe("invalid_signature");
    expect(obs.evaluations[0]!.value).toBe(0);
    expect(c.lastResult).toBeTruthy();

    const missing = createIdemcoreDatadogClient({ apiKey: TEST_KEY, fetch: idemcoreFetch(null).fn, llmobs: obs, strictReceipts: true });
    await expect(missing.chat("hello")).rejects.toThrow(/missing_receipt/);

    await expect(recordReceiptInDatadog(obs, tampered, { strictReceipts: true })).rejects.toBeInstanceOf(IdemcoreReceiptError);
    expect(obs.spans.length).toBe(3);
    const ok = await recordReceiptInDatadog(obs, receipt, { strictReceipts: true });
    expect(ok.verified).toBe(true);

    await expect(c.recordReceipt({ strictReceipts: true })).rejects.toBeInstanceOf(IdemcoreReceiptError);
  });
});

describe("recordReceiptInDatadog helper and targets", () => {
  it("verifies offline and builds the span record", async () => {
    const { receipt } = makeSignedReceipt();
    const obs = new FallbackDatadogLLMObs();
    const rec = await recordReceiptInDatadog(obs, receipt, { inputData: "in", outputData: "out", metadata: { custom: 1 } });
    expect(rec.verified).toBe(true);
    expect(rec.modelProvider).toBe("idemcore");
    expect(rec.metadata.custom).toBe(1);
    expect(rec.evaluation).toMatchObject({ label: "idemcore_receipt_verified", metricType: "score", value: 1 });
    expect(rec.targetKind).toBe("fallback");

    const supplied = await recordReceiptInDatadog(null, receipt, {
      verification: { valid: false, reason: "manual", receiptSha256: null, keyId: null, signatureVerified: false, hashVerified: false },
    });
    expect(supplied.metadata["idemcore.receipt.reason"]).toBe("manual");
    const skipped = await recordReceiptInDatadog(null, receipt, { verify: false });
    expect(skipped.verified).toBe(false);
    const built = buildSpanRecord(receipt, verifyReceipt(receipt), { model: "qwen3-vl-30b-a3b-fp8" });
    expect(built.metadata.model).toBe("qwen3-vl-30b-a3b-fp8");
  });

  it("tolerates failing observability targets without breaking inference", async () => {
    const { receipt } = makeSignedReceipt();
    const broken = {
      trace() {
        throw new Error("trace failed");
      },
      annotate() {
        throw new Error("annotate failed");
      },
    };
    const c = createIdemcoreDatadogClient({ apiKey: TEST_KEY, fetch: idemcoreFetch(receipt).fn, llmobs: broken });
    const res = await c.chat("hello");
    expect(res.receiptVerified).toBe(true);
    expect(res.written).toEqual([]);
    const badSpan = {
      addTags() {
        throw new Error("nope");
      },
    };
    const rec = await recordReceiptInDatadog(badSpan, receipt);
    expect(rec.written).toEqual([]);
  });

  it("sanitizes metadata", () => {
    const out = sanitizeMetadata({ api_key: "x", authorization: "Bearer y", nested: { password: "p", ok: 1 }, list: ["Bearer abc"] }) as any;
    expect(out.api_key).toBeUndefined();
    expect(out.authorization).toBeUndefined();
    expect(out.nested.password).toBeUndefined();
    expect(out.nested.ok).toBe(1);
    expect(out.list[0]).toBe("[redacted]");
  });
});

describe("ledger and JSONL log", () => {
  it("keeps full signed receipts for offline re-verification and writes JSONL", async () => {
    const { receipt } = makeSignedReceipt();
    const path = await tmpFile();
    const c = createIdemcoreDatadogClient({ apiKey: TEST_KEY, fetch: idemcoreFetch(receipt).fn, receiptLogPath: path });
    await c.chat("hello");
    const stored = c.lastReceipt!;
    expect(stored.signature).toBe(receipt.signature);
    expect(stored.public_key).toBe(receipt.public_key);
    expect(JSON.stringify(stored)).not.toContain(TEST_KEY);
    expect(verifyReceipt(stored).valid).toBe(true);
    const lines = readReceiptLog(path);
    expect(lines.length).toBe(1);
    expect(verifyReceipt(lines[0]!.receipt).valid).toBe(true);
    expect(await readFile(path, "utf8")).not.toContain(TEST_KEY);
    expect(readReceiptLog(path + ".missing")).toEqual([]);
    const ledger = new ReceiptLedger();
    ledger.record(receipt);
    expect(ledger.size).toBe(1);
    ledger.clearReceipts();
    expect(ledger.size).toBe(0);
  });
});

describe("no secret leakage", () => {
  it("never leaks API keys, auth headers, signatures, public keys, or internal fields", async () => {
    setEnv("DD_API_KEY", TEST_DD);
    const { receipt } = makeSignedReceipt({
      internal_compute: "compute-detail",
      hardware_id: "hw-1",
      echoed: "key " + TEST_KEY + " dd " + TEST_DD,
    });
    const obs = new FallbackDatadogLLMObs();
    const fake = new FakeLLMObs();
    const c = createIdemcoreDatadogClient({
      apiKey: TEST_KEY,
      fetch: idemcoreFetch(receipt).fn,
      llmobs: obs,
      attachReceipts: true,
      headers: { "x-extra": "v" },
      metadata: { dd_api_key: TEST_DD, team: "qa" },
    });
    const res = await c.chat("hello " + TEST_KEY);
    await c.chat("again", { llmobs: fake });
    const secrets = [TEST_KEY, TEST_DD, String(receipt.signature), String(receipt.public_key), "compute-detail", "hw-1"];
    const views = [
      JSON.stringify(c),
      inspect(c, { depth: 10, showHidden: false }),
      JSON.stringify(obs.spans.map((s) => s.toJSON())),
      JSON.stringify(obs.evaluations),
      JSON.stringify(fake.annotations),
      JSON.stringify(fake.evaluations),
      JSON.stringify(fake.traces.map((t) => t.options)),
      JSON.stringify(res.span),
      JSON.stringify(res.metadata),
    ];
    for (const view of views) {
      for (const s of secrets) expect(view).not.toContain(s);
      expect(view).not.toContain("Bearer");
    }
    expect(Object.keys(c)).not.toContain("apiKey");
    expect(JSON.stringify(res.span.inputData)).toContain("[redacted]");
  });

  it("does not leak secrets on strict failure", async () => {
    setEnv("DD_API_KEY", TEST_DD);
    const { receipt } = makeSignedReceipt({ internal_compute: "compute-detail" });
    const tampered = { ...receipt, output_preview: "x" };
    const obs = new FallbackDatadogLLMObs();
    const c = createIdemcoreDatadogClient({ apiKey: TEST_KEY, fetch: idemcoreFetch(tampered).fn, llmobs: obs, strictReceipts: true, attachReceipts: true });
    const err = (await c.chat("hello").catch((e: unknown) => e)) as IdemcoreReceiptError;
    const view = JSON.stringify({ m: err.message, s: err.spanRecord, o: obs.spans.map((x) => x.toJSON()), e: obs.evaluations, c });
    for (const s of [TEST_KEY, TEST_DD, String(receipt.signature), String(receipt.public_key), "compute-detail"]) {
      expect(view).not.toContain(s);
    }
  });

  it("does not leak secrets through helper span records", async () => {
    const { receipt } = makeSignedReceipt();
    const rec = await recordReceiptInDatadog(null, receipt, {
      attachReceipt: true,
      metadata: { authorization: "Bearer " + TEST_KEY, apiKey: TEST_KEY },
      tags: { token: TEST_KEY },
      secrets: [TEST_KEY],
      inputData: { prompt: TEST_KEY },
    });
    const view = JSON.stringify(rec);
    for (const s of [TEST_KEY, String(receipt.signature), String(receipt.public_key)]) expect(view).not.toContain(s);
  });
});
