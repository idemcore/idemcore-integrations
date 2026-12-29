import { afterEach, describe, expect, it } from "vitest";
import { generateKeyPairSync } from "node:crypto";
import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

import {
  FallbackOpikClient,
  FallbackOpikSpan,
  FallbackOpikTrace,
  IdemcoreAPIError,
  IdemcoreConfigError,
  IdemcoreOpikClient,
  IdemcoreReceiptError,
  IdemcoreReceiptRecordError,
  ReceiptLedger,
  artifactReceipt,
  canonicalArtifactPath,
  classifyTarget,
  computeReceiptSha256,
  createIdemcoreOpikClient,
  recordReceiptInOpik,
  sanitizeMetadata,
  verifyReceipt,
  IDEMCORE_MODELS,
} from "../src/index.js";
import createDefault from "../src/index.js";
import { TEST_KEY_ID, receiptBody, signBody, testKeyPair, useTestKey } from "./receipt-support.js";

useTestKey();

const TEST_KEY = "test-key-placeholder-value";
type Call = { url: string; init: RequestInit; body: Record<string, any> };
const tmpDirs: string[] = [];

afterEach(async () => {
  while (tmpDirs.length) await rm(tmpDirs.pop()!, { recursive: true, force: true });
});

async function tmpFile(name = "receipts.jsonl") {
  const d = await mkdtemp(join(tmpdir(), "idemcore-opik-js-"));
  tmpDirs.push(d);
  return join(d, name);
}

function makeSignedReceipt(extra: Record<string, unknown> = {}) {
  const { privateKey, publicKey } = testKeyPair();
  const rawPub = publicKey.export({ format: "der", type: "spki" }).subarray(-32);
  const receipt: Record<string, unknown> = receiptBody({
    request_id: "req_001",
    model: "qwen3-30b-a3b-fp8",
    finish_reason: "xin chao",
    ...extra,});
  receipt.signature = signBody(privateKey, receipt).toString("base64url");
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

function jsonFetch(
  responses: Array<{ body?: unknown; status?: number; headers?: Record<string, string>; raw?: string }>,
) {
  const calls: Call[] = [];
  const queue = [...responses];
  const fetchImpl = async (url: string, init?: RequestInit) => {
    calls.push({ url, init: init ?? {}, body: JSON.parse(String(init?.body ?? "{}")) });
    const next = queue.length > 1 ? queue.shift()! : queue[0]!;
    return new Response(next.raw ?? JSON.stringify(next.body), {
      status: next.status ?? 200,
      headers: { "content-type": "application/json", ...(next.headers ?? {}) },
    });
  };
  return { calls, fetchImpl };
}

function lastSpan(op: FallbackOpikClient) {
  expect(op.spans.length).toBeGreaterThan(0);
  return op.spans[op.spans.length - 1]!;
}

describe("package exports", () => {
  it("exports the factory as default", () => {
    expect(createDefault).toBe(createIdemcoreOpikClient);
  });

  it("lists the 3 hosted models", () => {
    expect([...IDEMCORE_MODELS]).toEqual(["qwen3-30b-a3b-fp8", "qwen3-coder-30b-a3b-fp8", "qwen3-vl-30b-a3b-fp8"]);
  });
});

describe("IdemcoreOpikClient happy path", () => {
  it("creates a trace and llm span with receipt metadata and feedback 1.0 for a valid signed receipt", async () => {
    const { receipt } = makeSignedReceipt();
    const { calls, fetchImpl } = jsonFetch([{ body: completion("Hello", receipt) }]);
    const op = new FallbackOpikClient();
    const client = new IdemcoreOpikClient({ apiKey: TEST_KEY, fetch: fetchImpl, opik: op });
    const r = await client.chat("Hi");
    expect(r.content).toBe("Hello");
    expect(r.receiptVerified).toBe(true);
    expect(r.scoreValue).toBe(1.0);
    expect(r.receiptSha256).toBe(computeReceiptSha256(receipt));
    expect(calls[0]!.url).toBe("https://api.idemcore.net/v1/chat/completions");
    expect(calls[0]!.body.temperature).toBe(0);
    expect(calls[0]!.body.model).toBe("qwen3-30b-a3b-fp8");
    expect(op.traces).toHaveLength(1);
    expect(op.spans).toHaveLength(1);
    const span = lastSpan(op);
    expect(span.type).toBe("llm");
    expect(span.traceId).toBe(op.traces[0]!.id);
    expect(r.traceId).toBe(op.traces[0]!.id);
    expect(r.spanId).toBe(span.id);
    expect(span.metadata["idemcore.receipt.present"]).toBe(true);
    expect(span.metadata["idemcore.receipt.sha256"]).toBe(computeReceiptSha256(receipt));
    expect(span.metadata["idemcore.receipt.verified"]).toBe(true);
    expect(span.metadata["idemcore.receipt.key_id"]).toBe(TEST_KEY_ID);
    expect(span.metadata["idemcore.receipt.reason"]).toBeUndefined();
    expect(span.metadata["idemcore.temperature"]).toBe(0);
    expect(span.feedbackScores[0]).toMatchObject({ name: "idemcore_receipt_verified", value: 1.0 });
    expect(span.endTime).not.toBeNull();
    expect(op.traces[0]!.endTime).not.toBeNull();
    expect(client.ledger.receipts).toHaveLength(1);
  });

  it("enforces temperature 0 even when a caller passes another temperature", async () => {
    const { receipt } = makeSignedReceipt();
    const { calls, fetchImpl } = jsonFetch([{ body: completion("Hello", receipt) }]);
    const client = createIdemcoreOpikClient({ apiKey: TEST_KEY, fetch: fetchImpl, temperature: 0.9, extraBody: { temperature: 0.7 } });
    await client.chat("Hi", { temperature: 0.5, extraBody: { temperature: 1 } });
    expect(calls[0]!.body.temperature).toBe(0);
    expect(client.temperature).toBe(0);
    expect(client.opik).toBeInstanceOf(FallbackOpikClient);
  });

  it("supports all 3 hosted models and rejects unknown models", async () => {
    for (const model of IDEMCORE_MODELS) {
      const { receipt } = makeSignedReceipt({ model });
      const { calls, fetchImpl } = jsonFetch([{ body: completion("ok", receipt, "id", model) }]);
      const client = new IdemcoreOpikClient({ apiKey: TEST_KEY, fetch: fetchImpl, model });
      const r = await client.chat("Hi");
      expect(calls[0]!.body.model).toBe(model);
      expect(r.model).toBe(model);
    }
    expect(() => new IdemcoreOpikClient({ apiKey: TEST_KEY, model: "unknown-model" })).toThrow(IdemcoreConfigError);
  });

  it("uses a custom baseUrl and sends the authorization header to the API", async () => {
    const { receipt } = makeSignedReceipt();
    const { calls, fetchImpl } = jsonFetch([{ body: completion("Hello", receipt) }]);
    const client = new IdemcoreOpikClient({ apiKey: TEST_KEY, fetch: fetchImpl, baseUrl: "https://example.test/v1/" });
    await client.chat([{ role: "user", content: "Hi" }]);
    expect(calls[0]!.url).toBe("https://example.test/v1/chat/completions");
    expect((calls[0]!.init.headers as Record<string, string>).authorization).toBe("Bearer " + TEST_KEY);
  });

  it("reads the API key from IDEMCORE_API_KEY and fails without one", async () => {
    const prev = process.env.IDEMCORE_API_KEY;
    try {
      process.env.IDEMCORE_API_KEY = TEST_KEY;
      const { receipt } = makeSignedReceipt();
      const { fetchImpl } = jsonFetch([{ body: completion("Hello", receipt) }]);
      const client = new IdemcoreOpikClient({ fetch: fetchImpl });
      expect((await client.chat("Hi")).receiptVerified).toBe(true);
      delete process.env.IDEMCORE_API_KEY;
      const noKey = new IdemcoreOpikClient({ fetch: fetchImpl });
      await expect(noKey.chat("Hi")).rejects.toBeInstanceOf(IdemcoreConfigError);
    } finally {
      if (prev === undefined) delete process.env.IDEMCORE_API_KEY;
      else process.env.IDEMCORE_API_KEY = prev;
    }
  });

  it("raises IdemcoreAPIError on HTTP errors", async () => {
    const { fetchImpl } = jsonFetch([{ status: 401, body: { error: { message: "bad key" } } }]);
    const client = new IdemcoreOpikClient({ apiKey: TEST_KEY, fetch: fetchImpl, maxRetries: 0 });
    await expect(client.chat("Hi")).rejects.toBeInstanceOf(IdemcoreAPIError);
  });
});

describe("receipt failures", () => {
  it("records 0.0 with a reason when the receipt is missing", async () => {
    const { fetchImpl } = jsonFetch([{ body: completion("Hello", null) }]);
    const op = new FallbackOpikClient();
    const client = new IdemcoreOpikClient({ apiKey: TEST_KEY, fetch: fetchImpl, opik: op });
    const r = await client.chat("Hi");
    expect(r.receiptVerified).toBe(false);
    const span = lastSpan(op);
    expect(span.metadata["idemcore.receipt.present"]).toBe(false);
    expect(span.metadata["idemcore.receipt.verified"]).toBe(false);
    expect(span.metadata["idemcore.receipt.reason"]).toBeTruthy();
    expect(span.feedbackScores[0]).toMatchObject({ name: "idemcore_receipt_verified", value: 0.0 });
    expect(span.feedbackScores[0]!.reason).toContain("not verified");
  });

  it("records 0.0 for a tampered receipt", async () => {
    const { receipt } = makeSignedReceipt();
    const tampered = { ...receipt, request_id: "req_changed" };
    const { fetchImpl } = jsonFetch([{ body: completion("Hello", tampered) }]);
    const op = new FallbackOpikClient();
    const client = new IdemcoreOpikClient({ apiKey: TEST_KEY, fetch: fetchImpl, opik: op });
    const r = await client.chat("Hi");
    expect(r.receiptVerified).toBe(false);
    expect(lastSpan(op).feedbackScores[0]!.value).toBe(0.0);
    expect(lastSpan(op).metadata["idemcore.receipt.present"]).toBe(true);
  });

  it("records 0.0 for a malformed receipt digest", () => {
    const op = new FallbackOpikClient();
    const rec = recordReceiptInOpik(op, "not-a-receipt");
    expect(rec.valid).toBe(false);
    expect(op.feedback[0]!.value).toBe(0.0);
  });

  it("strictReceipts records the failed metadata and 0.0 score, then throws (fail-closed)", async () => {
    const { fetchImpl } = jsonFetch([{ body: completion("Hello", null) }]);
    const op = new FallbackOpikClient();
    const client = new IdemcoreOpikClient({ apiKey: TEST_KEY, fetch: fetchImpl, opik: op, strictReceipts: true });
    await expect(client.chat("Hi")).rejects.toBeInstanceOf(IdemcoreReceiptError);
    const span = lastSpan(op);
    expect(span.metadata["idemcore.receipt.verified"]).toBe(false);
    expect(span.feedbackScores[0]!.value).toBe(0.0);
  });

  it("strictReceipts does not throw for a valid receipt", async () => {
    const { receipt } = makeSignedReceipt();
    const { fetchImpl } = jsonFetch([{ body: completion("Hello", receipt) }]);
    const client = new IdemcoreOpikClient({ apiKey: TEST_KEY, fetch: fetchImpl, strictReceipts: true });
    expect((await client.chat("Hi")).receiptVerified).toBe(true);
  });

  it("recordReceiptInOpik with strictReceipts throws IdemcoreReceiptRecordError after recording", () => {
    const op = new FallbackOpikClient();
    const { receipt } = makeSignedReceipt();
    expect(() => recordReceiptInOpik(op, { ...receipt, model: "x" }, { strictReceipts: true })).toThrow(
      IdemcoreReceiptRecordError,
    );
    expect(op.spans).toHaveLength(1);
    expect(op.feedback[0]!.value).toBe(0.0);
  });
});

describe("recordReceiptInOpik targets", () => {
  it("classifies clients, traces, spans, and dicts", () => {
    const op = new FallbackOpikClient();
    const trace = op.trace({ name: "t" });
    const span = trace.span({ name: "s" });
    expect(classifyTarget(op)).toBe("client");
    expect(classifyTarget(trace)).toBe("trace");
    expect(classifyTarget(span)).toBe("span");
    expect(classifyTarget({})).toBe("dict");
    expect(classifyTarget(null)).toBeNull();
  });

  it("records on a trace target by creating a child span", () => {
    const op = new FallbackOpikClient();
    const trace = op.trace({ name: "pipeline" });
    const { receipt } = makeSignedReceipt();
    const rec = recordReceiptInOpik(trace, receipt, { outputs: "Hello" });
    expect(rec.recorded).toBe(true);
    expect(trace.spans).toHaveLength(1);
    expect(trace.spans[0]!.metadata["idemcore.receipt.verified"]).toBe(true);
    expect(trace.spans[0]!.feedbackScores[0]!.value).toBe(1.0);
    expect(rec.spanId).toBe(trace.spans[0]!.id);
  });

  it("records on a trace target itself when createSpan is false", () => {
    const op = new FallbackOpikClient();
    const trace = op.trace({ name: "pipeline", metadata: { keep: 1 } });
    const { receipt } = makeSignedReceipt();
    recordReceiptInOpik(trace, receipt, { createSpan: false, endObservation: false });
    expect(trace.spans).toHaveLength(0);
    expect(trace.metadata.keep).toBe(1);
    expect(trace.metadata["idemcore.receipt.verified"]).toBe(true);
    expect(trace.feedbackScores[0]!.value).toBe(1.0);
    expect(trace.endTime).toBeNull();
  });

  it("records on a span target and keeps existing metadata", async () => {
    const op = new FallbackOpikClient();
    const span = op.trace({ name: "t" }).span({ name: "s", type: "llm", metadata: { existing: "yes" } });
    const { receipt } = makeSignedReceipt();
    const { fetchImpl } = jsonFetch([{ body: completion("Hello", receipt) }]);
    const client = new IdemcoreOpikClient({ apiKey: TEST_KEY, fetch: fetchImpl, span });
    const r = await client.chat("Hi");
    expect(r.spanId).toBe(span.id);
    expect(span.metadata.existing).toBe("yes");
    expect(span.metadata["idemcore.receipt.sha256"]).toBe(computeReceiptSha256(receipt));
    expect(span.feedbackScores[0]!.name).toBe("idemcore_receipt_verified");
    expect(op.traces).toHaveLength(1);
  });

  it("records on the client trace when createSpan is false", async () => {
    const { receipt } = makeSignedReceipt();
    const { fetchImpl } = jsonFetch([{ body: completion("Hello", receipt) }]);
    const op = new FallbackOpikClient();
    const client = new IdemcoreOpikClient({ apiKey: TEST_KEY, fetch: fetchImpl, opik: op, createSpan: false });
    await client.chat("Hi");
    expect(op.spans).toHaveLength(0);
    expect(op.traces[0]!.metadata["idemcore.receipt.verified"]).toBe(true);
    expect(op.traces[0]!.feedbackScores[0]!.value).toBe(1.0);
  });

  it("supports duck-typed Opik JS SDK style objects (score, update, span, end)", () => {
    const calls: string[] = [];
    const mkSpan = () => ({
      id: "span-1",
      traceId: "trace-1",
      data: { metadata: {} as Record<string, unknown> },
      update(u: Record<string, unknown>) {
        calls.push("span.update");
        Object.assign(this.data.metadata, u.metadata as object);
        return this;
      },
      score(s: { name: string; value: number }) {
        calls.push("span.score:" + s.name + ":" + s.value);
      },
      end() {
        calls.push("span.end");
        return this;
      },
    });
    let span = mkSpan();
    const trace = {
      id: "trace-1",
      data: { metadata: {} },
      span: (data: Record<string, unknown>) => {
        span = mkSpan();
        Object.assign(span.data, data);
        return span;
      },
      update: () => trace,
      score: () => undefined,
      end: () => trace,
    };
    const { receipt } = makeSignedReceipt();
    const rec = recordReceiptInOpik(trace, receipt);
    expect(rec.targetKind).toBe("trace");
    expect(span.data.metadata["idemcore.receipt.verified"]).toBe(true);
    expect(calls).toContain("span.score:idemcore_receipt_verified:1");
    expect(calls).toContain("span.end");

    const direct = mkSpan();
    const rec2 = recordReceiptInOpik(direct, receipt, { endObservation: false });
    expect(rec2.targetKind).toBe("span");
    expect(direct.data.metadata["idemcore.receipt.sha256"]).toBe(computeReceiptSha256(receipt));
    expect(rec2.feedbackRecorded).toBe(true);
  });

  it("supports duck-typed log_feedback_score and client batch feedback fallback", () => {
    const scores: unknown[] = [];
    const span = {
      id: "s",
      trace_id: "t",
      metadata: {} as Record<string, unknown>,
      update(u: { metadata: Record<string, unknown> }) {
        Object.assign(this.metadata, u.metadata);
      },
      log_feedback_score(name: string, value: number) {
        scores.push([name, value]);
      },
    };
    const { receipt } = makeSignedReceipt();
    recordReceiptInOpik(span, receipt);
    expect(scores).toEqual([["idemcore_receipt_verified", 1]]);

    const batch: unknown[] = [];
    const plainSpan = { id: "s2", traceId: "t", metadata: {} as Record<string, unknown> };
    const client = {
      logSpansFeedbackScores(items: unknown[]) {
        batch.push(...items);
      },
    };
    const rec = recordReceiptInOpik(plainSpan, receipt, { client });
    expect(rec.feedbackRecorded).toBe(true);
    expect(batch).toHaveLength(1);
  });

  it("records into a plain dict target", () => {
    const d: Record<string, unknown> = {};
    const { receipt } = makeSignedReceipt();
    const rec = recordReceiptInOpik(d, receipt, { attachReceipt: true });
    expect(rec.recorded).toBe(true);
    expect((d.traces as unknown[]).length).toBe(1);
    expect(rec.attachmentWritten).toBe(true);
  });

  it("can skip feedback recording", () => {
    const op = new FallbackOpikClient();
    const { receipt } = makeSignedReceipt();
    const rec = recordReceiptInOpik(op, receipt, { recordFeedback: false });
    expect(rec.scoreValue).toBeNull();
    expect(op.feedback).toHaveLength(0);
  });
});

describe("attachments and redaction", () => {
  it("attaches the redacted canonical receipt as receipts/<sha256>.json when requested", async () => {
    const { receipt } = makeSignedReceipt({ compute_node: "internal-node", api_key: "should-not-appear" });
    const { fetchImpl } = jsonFetch([{ body: completion("Hello", receipt) }]);
    const op = new FallbackOpikClient();
    const client = new IdemcoreOpikClient({ apiKey: TEST_KEY, fetch: fetchImpl, opik: op, attachReceipts: true });
    const r = await client.chat("Hi");
    const path = "receipts/" + computeReceiptSha256(receipt) + ".json";
    expect(r.attachmentPath).toBe(path);
    const span = lastSpan(op);
    expect(Object.keys(span.attachments)).toEqual([path]);
    const text = span.attachments[path]!.data;
    expect(text).not.toContain(String(receipt.signature));
    expect(text).not.toContain("A6EHv_POEL4dcN0Y50vAmWfk1jCbpQ1fHdyGZBJVMbg");
    expect(text).not.toContain("internal-node");
    expect(text).not.toContain("should-not-appear");
    expect(JSON.parse(text).request_id).toBe("req_001");
    expect(Object.keys(op.attachments())).toEqual([span.id + "/" + path]);
  });

  it("does not attach by default", () => {
    const op = new FallbackOpikClient();
    const { receipt } = makeSignedReceipt();
    const rec = recordReceiptInOpik(op, receipt);
    expect(rec.attachmentPath).toBeNull();
    expect(Object.keys(op.attachments())).toHaveLength(0);
  });

  it("canonicalArtifactPath accepts a 64-hex digest", () => {
    const d = "a".repeat(64);
    expect(canonicalArtifactPath(d)).toBe("receipts/" + d + ".json");
    expect(canonicalArtifactPath("../x")).toBeNull();
    expect(canonicalArtifactPath(null)).toBeNull();
  });

  it("artifactReceipt and sanitizeMetadata strip secrets and signatures", () => {
    const { receipt } = makeSignedReceipt();
    const a = artifactReceipt(receipt);
    expect(a.signature).toBeUndefined();
    expect(a.public_key).toBeUndefined();
    const s = sanitizeMetadata({ authorization: "Bearer abc", nested: { password: "x", ok: 1 }, note: "Bearer tok123" }) as Record<string, any>;
    expect(s.authorization).toBeUndefined();
    expect(s.nested.password).toBeUndefined();
    expect(s.nested.ok).toBe(1);
    expect(s.note).toBe("[redacted]");
  });

  it("dedicated no-API-key/secret/compute leakage check over traces, spans, metadata, outputs, feedback, and attachments", async () => {
    const compute = "compute-internal-value-xyz";
    const { receipt } = makeSignedReceipt({ compute_backend: compute, internal_host: "host-secret-value" });
    const { fetchImpl } = jsonFetch([{ body: completion("Hello there", receipt) }]);
    const op = new FallbackOpikClient();
    const logPath = await tmpFile();
    const client = new IdemcoreOpikClient({
      apiKey: TEST_KEY,
      fetch: fetchImpl,
      opik: op,
      attachReceipts: true,
      receiptLogPath: logPath,
      metadata: { api_key: TEST_KEY, authorization: "Bearer " + TEST_KEY, compute_field: compute, team: "eval" },
    });
    await client.chat("Hi", { metadata: { secret: "another-secret-value" } });
    const { receipt: bad } = makeSignedReceipt();
    const { fetchImpl: f2 } = jsonFetch([{ body: completion("Bye", { ...bad, signature: "AAAA" }) }]);
    const strict = new IdemcoreOpikClient({ apiKey: TEST_KEY, fetch: f2, opik: op, attachReceipts: true, strictReceipts: true });
    await expect(strict.chat("Hi")).rejects.toBeInstanceOf(IdemcoreReceiptError);

    const dump = JSON.stringify(op.toDict());
    for (const secret of [
      TEST_KEY,
      String(receipt.signature),
      "A6EHv_POEL4dcN0Y50vAmWfk1jCbpQ1fHdyGZBJVMbg",
      String(bad.signature),
      compute,
      "host-secret-value",
      "another-secret-value",
      "Bearer",
    ]) {
      expect(dump).not.toContain(secret);
    }
    expect(dump).toContain("eval");
    expect(op.spans).toHaveLength(2);
    expect(Object.keys(op.attachments()).length).toBeGreaterThan(0);
  });
});

describe("ledger, JSONL log, and offline verification", () => {
  it("writes one JSONL line per call to receiptLogPath", async () => {
    const path = await tmpFile();
    const { receipt } = makeSignedReceipt();
    const { fetchImpl } = jsonFetch([{ body: completion("Hello", receipt) }]);
    const client = new IdemcoreOpikClient({ apiKey: TEST_KEY, fetch: fetchImpl, receiptLogPath: path });
    await client.chat("Hi");
    await client.chat("Hi");
    const lines = (await readFile(path, "utf8")).trim().split("\n").map((l) => JSON.parse(l) as Record<string, unknown>);
    expect(lines).toHaveLength(2);
    expect(lines[0]!.receipt_sha256).toBe(computeReceiptSha256(receipt));
    expect(lines[0]!.receipt_verified).toBe(true);
  });

  it("ReceiptLedger records entries and verifies offline", async () => {
    const { receipt } = makeSignedReceipt();
    const { fetchImpl } = jsonFetch([{ body: completion("Hello", receipt) }]);
    const client = new IdemcoreOpikClient({ apiKey: TEST_KEY, fetch: fetchImpl });
    await client.chat("Hi");
    await client.chat("Hi");
    expect(client.receipts).toHaveLength(2);
    expect(client.lastReceipt).toEqual(receipt);
    const ledger = new ReceiptLedger();
    ledger.record(receipt, { responseId: "r1", model: "qwen3-30b-a3b-fp8" });
    expect(verifyReceipt(ledger.lastReceipt).valid).toBe(true);
  });

  it("verifyReceipt fails for a tampered receipt and a wrong public key", () => {
    const { receipt } = makeSignedReceipt();
    expect(verifyReceipt({ ...receipt, request_id: "req_002" }).valid).toBe(false);
    const other = { rawPub: generateKeyPairSync("ed25519").publicKey.export({ format: "der", type: "spki" }).subarray(-32) };
    expect(verifyReceipt(receipt, { publicKey: other.rawPub }).valid).toBe(false);
  });

  it("verifies a receipt delivered in the x-idemcore-receipt header", async () => {
    const { receipt } = makeSignedReceipt();
    const header = Buffer.from(JSON.stringify(receipt), "utf8").toString("base64url");
    const { fetchImpl } = jsonFetch([{ body: completion("Hello", null), headers: { "x-idemcore-receipt": header } }]);
    const client = new IdemcoreOpikClient({ apiKey: TEST_KEY, fetch: fetchImpl });
    const r = await client.chat("Hi");
    expect(r.receipt).not.toBeNull();
  });
});

describe("FallbackOpik objects", () => {
  it("supports trace, span, update, end, score, batch scores, and flush", async () => {
    const op = new FallbackOpikClient("proj");
    const t = op.trace({ name: "a", metadata: { k: 1 } });
    const s = t.span("b", { type: "llm" });
    t.update({ metadata: { k2: 2 } });
    expect(t.metadata).toEqual({ k: 1, k2: 2 });
    expect(t.projectName).toBe("proj");
    expect(s.type).toBe("llm");
    expect(s.trace_id).toBe(t.id);
    s.score({ name: "q", value: 0.5, reason: "r" });
    op.logTracesFeedbackScores([{ id: t.id, name: "x", value: 1 }]);
    op.log_spans_feedback_scores([{ id: s.id, name: "y", value: 0 }]);
    expect(op.feedback).toHaveLength(3);
    op.updateTrace(t.id, { tags: ["z"] });
    expect(t.tags).toEqual(["z"]);
    s.end();
    expect(s.endTime).not.toBeNull();
    const loose = op.span({ traceId: t.id, name: "loose" });
    expect(op.getSpan(loose.id)).toBe(loose);
    expect(t.spans).toContain(loose);
    const nested = new FallbackOpikSpan({ traceId: "tt" });
    expect(nested.span({}).parentSpanId).toBe(nested.id);
    expect(new FallbackOpikTrace({})).toBeInstanceOf(FallbackOpikTrace);
    await op.flush();
    expect(op.flushCount).toBe(1);
    await (new IdemcoreOpikClient({ apiKey: TEST_KEY, opik: op })).flush();
    expect(op.flushCount).toBe(2);
  });
});
