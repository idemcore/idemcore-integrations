import { afterEach, describe, expect, it } from "vitest";
import { generateKeyPairSync } from "node:crypto";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { Langfuse } from "langfuse";

import {
  FallbackLangfuseClient,
  FallbackObservation,
  IdemcoreAPIError,
  IdemcoreConfigError,
  IdemcoreLangfuseClient,
  IdemcoreReceiptError,
  ReceiptLedger,
  computeReceiptSha256,
  createIdemcoreLangfuseClient,
  readReceiptLog,
  recordReceiptOnGeneration,
  sanitizeMetadata,
  verifyReceipt,
  IDEMCORE_MODELS,
  META_RECEIPT_PRESENT,
  META_RECEIPT_SHA256,
  META_RECEIPT_VERIFIED,
  META_RECEIPT_KEY_ID,
  META_RECEIPT_REASON,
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
  const d = await mkdtemp(join(tmpdir(), "idemcore-langfuse-js-"));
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
  if (receipt === null) body.idemcore_receipt = "not-an-object";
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

function lfDump(lf: FallbackLangfuseClient): string {
  return JSON.stringify({
    traces: lf.traces.map((t) => t.toJSON()),
    generations: lf.generations.map((g) => g.toJSON()),
    spans: lf.spans.map((s) => s.toJSON()),
    scores: lf.scores,
  });
}

function gen(lf: FallbackLangfuseClient): FallbackObservation {
  expect(lf.generations.length).toBeGreaterThan(0);
  return lf.generations[lf.generations.length - 1]!;
}

describe("package exports", () => {
  it("exports the factory as default", () => {
    expect(createDefault).toBe(createIdemcoreLangfuseClient);
  });
});

describe("IdemcoreLangfuseClient happy path", () => {
  it("logs a generation with receipt metadata and score 1 for a valid signed receipt", async () => {
    const { receipt } = makeSignedReceipt();
    const { calls, fetchImpl } = jsonFetch([{ body: completion("Hello", receipt) }]);
    const lf = new FallbackLangfuseClient();
    const client = new IdemcoreLangfuseClient({ apiKey: TEST_KEY, fetch: fetchImpl, langfuse: lf });
    const result = await client.chat("Hi");

    expect(calls).toHaveLength(1);
    expect(calls[0]!.url).toBe("https://api.idemcore.net/v1/chat/completions");
    expect(calls[0]!.body.model).toBe("qwen3-30b-a3b-fp8");
    expect(calls[0]!.body.temperature).toBe(0);
    expect(result.content).toBe("Hello");
    expect(result.receiptVerified).toBe(true);
    expect(result.receiptSha256).toBe(computeReceiptSha256(receipt));
    expect(client.ledger.size).toBe(1);
    expect(client.lastReceipt).toEqual(receipt);

    expect(lf.traces).toHaveLength(1);
    const g = gen(lf);
    expect(g.ended).toBe(true);
    expect(g.fields.output).toBe("Hello");
    expect(g.fields.model).toBe("qwen3-30b-a3b-fp8");
    expect(g.metadata[META_RECEIPT_PRESENT]).toBe(true);
    expect(g.metadata[META_RECEIPT_SHA256]).toBe(computeReceiptSha256(receipt));
    expect(g.metadata[META_RECEIPT_VERIFIED]).toBe(true);
    expect(g.metadata[META_RECEIPT_KEY_ID]).toBe(TEST_KEY_ID);
    expect(g.metadata[META_RECEIPT_REASON]).toBeUndefined();
    expect(lf.scores).toHaveLength(1);
    expect(lf.scores[0]!.name).toBe("idemcore_receipt_verified");
    expect(lf.scores[0]!.value).toBe(1);
    expect(lf.scores[0]!.observationId).toBe(g.id);
    expect(result.generation).toBe(g);
  });

  it("enforces temperature 0 regardless of the requested temperature", async () => {
    const { receipt } = makeSignedReceipt();
    const { calls, fetchImpl } = jsonFetch([{ body: completion("x", receipt) }]);
    const client = createIdemcoreLangfuseClient({
      apiKey: TEST_KEY,
      fetch: fetchImpl,
      temperature: 0.9,
      extraBody: { temperature: 0.7, top_p: 0.5 },
    });
    expect(client.temperature).toBe(0);
    await client.chat("Hi", { temperature: 1.5, extraBody: { temperature: 2 } });
    expect(calls[0]!.body.temperature).toBe(0);
    expect(calls[0]!.body.top_p).toBe(0.5);
  });

  it.each([...IDEMCORE_MODELS])("supports hosted model %s", async (model) => {
    const { receipt } = makeSignedReceipt();
    const { calls, fetchImpl } = jsonFetch([{ body: completion("x", receipt, "id", model) }]);
    const lf = new FallbackLangfuseClient();
    const client = new IdemcoreLangfuseClient({ apiKey: TEST_KEY, fetch: fetchImpl, langfuse: lf, model });
    const result = await client.chat("Hi");
    expect(calls[0]!.body.model).toBe(model);
    expect(result.model).toBe(model);
  });

  it("rejects unknown models unless allowed", () => {
    expect(() => new IdemcoreLangfuseClient({ apiKey: TEST_KEY, model: "some-other-model" })).toThrow(
      IdemcoreConfigError,
    );
    expect(
      () => new IdemcoreLangfuseClient({ apiKey: TEST_KEY, model: "some-other-model", allowUnknownModel: true }),
    ).not.toThrow();
  });

  it("uses a configurable base URL", async () => {
    const { receipt } = makeSignedReceipt();
    const { calls, fetchImpl } = jsonFetch([{ body: completion("x", receipt) }]);
    const client = new IdemcoreLangfuseClient({
      apiKey: TEST_KEY,
      fetch: fetchImpl,
      baseUrl: "https://api.idemcore.net/v1/",
    });
    await client.chat("Hi");
    expect(calls[0]!.url).toBe("https://api.idemcore.net/v1/chat/completions");
  });

  it("reads the API key from IDEMCORE_API_KEY and fails without a key", async () => {
    const { receipt } = makeSignedReceipt();
    const { calls, fetchImpl } = jsonFetch([{ body: completion("x", receipt) }]);
    const prev = process.env.IDEMCORE_API_KEY;
    try {
      process.env.IDEMCORE_API_KEY = TEST_KEY;
      const client = new IdemcoreLangfuseClient({ fetch: fetchImpl });
      await client.chat("Hi");
      const headers = calls[0]!.init.headers as Record<string, string>;
      expect(headers.authorization).toBe("Bearer " + TEST_KEY);
      delete process.env.IDEMCORE_API_KEY;
      const noKey = new IdemcoreLangfuseClient({ fetch: fetchImpl });
      await expect(noKey.chat("Hi")).rejects.toThrow(IdemcoreConfigError);
    } finally {
      if (prev === undefined) delete process.env.IDEMCORE_API_KEY;
      else process.env.IDEMCORE_API_KEY = prev;
    }
  });

  it("surfaces API errors and marks the generation as error", async () => {
    const { fetchImpl } = jsonFetch([{ status: 401, body: { error: { message: "bad key" } } }]);
    const lf = new FallbackLangfuseClient();
    const client = new IdemcoreLangfuseClient({ apiKey: TEST_KEY, fetch: fetchImpl, langfuse: lf, maxRetries: 0 });
    await expect(client.chat("Hi")).rejects.toThrow(IdemcoreAPIError);
    const g = gen(lf);
    expect(g.fields.level).toBe("ERROR");
    expect(g.ended).toBe(true);
  });

  it("uses an in-memory FallbackLangfuseClient by default", async () => {
    const { receipt } = makeSignedReceipt();
    const { fetchImpl } = jsonFetch([{ body: completion("x", receipt) }]);
    const client = new IdemcoreLangfuseClient({ apiKey: TEST_KEY, fetch: fetchImpl });
    expect(client.langfuse).toBeInstanceOf(FallbackLangfuseClient);
    await client.chat("Hi");
    expect((client.langfuse as FallbackLangfuseClient).generations).toHaveLength(1);
  });

  it("attaches to an existing trace and records on an existing generation", async () => {
    const { receipt } = makeSignedReceipt();
    const { fetchImpl } = jsonFetch([{ body: completion("x", receipt) }]);
    const lf = new FallbackLangfuseClient();
    const client = new IdemcoreLangfuseClient({ apiKey: TEST_KEY, fetch: fetchImpl, langfuse: lf });
    const trace = lf.trace({ name: "pipeline" });
    const r1 = await client.chat("Hi", { trace });
    expect(r1.trace).toBe(trace);
    expect(lf.traces).toHaveLength(1);
    const existing = trace.generation({ name: "manual" });
    const r2 = await client.chat("Hi", { generation: existing });
    expect(r2.generation).toBe(existing);
    expect(existing.metadata[META_RECEIPT_VERIFIED]).toBe(true);
  });
});

describe("failed receipts", () => {
  const cases: Array<[string, (r: Record<string, unknown>) => Record<string, unknown> | null | undefined]> = [
    ["missing", () => undefined],
    ["malformed", () => null],
    [
      "tampered",
      (r) => ({ ...r, finish_reason: "changed" }),
    ],
  ];

  it.each(cases)("%s receipt -> metadata and score 0 (non-strict)", async (_name, mutate) => {
    const { receipt } = makeSignedReceipt();
    const bad = mutate(receipt);
    const { fetchImpl } = jsonFetch([{ body: completion("x", bad as any) }]);
    const lf = new FallbackLangfuseClient();
    const client = new IdemcoreLangfuseClient({ apiKey: TEST_KEY, fetch: fetchImpl, langfuse: lf });
    const result = await client.chat("Hi");
    expect(result.receiptVerified).toBe(false);
    const g = gen(lf);
    expect(g.metadata[META_RECEIPT_VERIFIED]).toBe(false);
    expect(typeof g.metadata[META_RECEIPT_REASON]).toBe("string");
    expect(lf.scores).toHaveLength(1);
    expect(lf.scores[0]!.value).toBe(0);
    expect(String(lf.scores[0]!.comment)).toContain("receipt verification failed");
  });

  it("wrong public key -> score 0", async () => {
    const { receipt } = makeSignedReceipt();
    const other = { rawPub: generateKeyPairSync("ed25519").publicKey.export({ format: "der", type: "spki" }).subarray(-32) };
    const { fetchImpl } = jsonFetch([{ body: completion("x", receipt) }]);
    const lf = new FallbackLangfuseClient();
    const client = new IdemcoreLangfuseClient({
      apiKey: TEST_KEY,
      fetch: fetchImpl,
      langfuse: lf,
      publicKey: other.rawPub,
    });
    const result = await client.chat("Hi");
    expect(result.receiptVerified).toBe(false);
    expect(result.verification.reason).toBe("missing_public_key");
    expect(lf.scores[0]!.value).toBe(0);
  });

  it("accepts a pinned matching public key", async () => {
    const { receipt, rawPub } = makeSignedReceipt();
    const { fetchImpl } = jsonFetch([{ body: completion("x", receipt) }]);
    const client = new IdemcoreLangfuseClient({ apiKey: TEST_KEY, fetch: fetchImpl, publicKey: rawPub });
    expect((await client.chat("Hi")).receiptVerified).toBe(true);
  });

  it.each(cases)("%s receipt with strictReceipts -> records then throws IdemcoreReceiptError", async (_n, mutate) => {
    const { receipt } = makeSignedReceipt();
    const bad = mutate(receipt);
    const { fetchImpl } = jsonFetch([{ body: completion("x", bad as any) }]);
    const lf = new FallbackLangfuseClient();
    const client = new IdemcoreLangfuseClient({
      apiKey: TEST_KEY,
      fetch: fetchImpl,
      langfuse: lf,
      strictReceipts: true,
    });
    let caught: unknown;
    try {
      await client.chat("Hi");
    } catch (err) {
      caught = err;
    }
    expect(caught).toBeInstanceOf(IdemcoreReceiptError);
    expect((caught as IdemcoreReceiptError).name).toBe("IdemcoreReceiptError");
    expect((caught as IdemcoreReceiptError).result?.content).toBe("x");
    const g = gen(lf);
    expect(g.metadata[META_RECEIPT_VERIFIED]).toBe(false);
    expect(lf.scores[0]!.value).toBe(0);
    expect(g.fields.level).toBe("ERROR");
    expect(g.fields.statusMessage).toBe("receipt_verification_failed");
  });

  it("strictReceipts passes a valid receipt", async () => {
    const { receipt } = makeSignedReceipt();
    const { fetchImpl } = jsonFetch([{ body: completion("x", receipt) }]);
    const client = new IdemcoreLangfuseClient({ apiKey: TEST_KEY, fetch: fetchImpl, strictReceipts: true });
    expect((await client.chat("Hi")).receiptVerified).toBe(true);
  });

  it("detects a digest mismatch from the response header", async () => {
    const { receipt } = makeSignedReceipt();
    const { fetchImpl } = jsonFetch([
      { body: completion("x", receipt), headers: { "x-idemcore-receipt-sha256": "00".repeat(32) } },
    ]);
    const lf = new FallbackLangfuseClient();
    const client = new IdemcoreLangfuseClient({ apiKey: TEST_KEY, fetch: fetchImpl, langfuse: lf });
    const result = await client.chat("Hi");
    expect(result.receiptVerified).toBe(false);
    expect(result.verification.reason).toBe("sha256_mismatch");
    expect(lf.scores[0]!.value).toBe(0);
  });
});

describe("recordReceiptOnGeneration", () => {
  it("records metadata and score directly on a generation", () => {
    const { receipt } = makeSignedReceipt();
    const lf = new FallbackLangfuseClient();
    const g = lf.trace().generation({ name: "answer" });
    const v = recordReceiptOnGeneration(g, receipt);
    expect(v.valid).toBe(true);
    expect(g.metadata[META_RECEIPT_PRESENT]).toBe(true);
    expect(g.scores[0]!.value).toBe(1);
  });

  it("accepts a plain object target", () => {
    const { receipt } = makeSignedReceipt();
    const target: Record<string, unknown> = { metadata: { keep: 1 } };
    recordReceiptOnGeneration(target, receipt);
    expect((target.metadata as Record<string, unknown>).keep).toBe(1);
    expect((target.metadata as Record<string, unknown>)[META_RECEIPT_VERIFIED]).toBe(true);
    expect((target.scores as Array<Record<string, unknown>>)[0]!.value).toBe(1);
  });

  it("creates a generation on the trace when none is given", () => {
    const { receipt } = makeSignedReceipt();
    const lf = new FallbackLangfuseClient();
    const trace = lf.trace();
    recordReceiptOnGeneration(null, receipt, { trace });
    expect(lf.generations).toHaveLength(1);
    expect(lf.generations[0]!.metadata[META_RECEIPT_VERIFIED]).toBe(true);
  });

  it("marks missing receipts as not present with score 0", () => {
    const lf = new FallbackLangfuseClient();
    const g = lf.trace().generation();
    const v = recordReceiptOnGeneration(g, null);
    expect(v.valid).toBe(false);
    expect(g.metadata[META_RECEIPT_PRESENT]).toBe(false);
    expect(g.metadata[META_RECEIPT_SHA256]).toBeNull();
    expect(g.scores[0]!.value).toBe(0);
  });

  it("strictReceipts throws after recording", () => {
    const { receipt } = makeSignedReceipt();
    const lf = new FallbackLangfuseClient();
    const g = lf.trace().generation();
    let thrown: unknown;
    try {
      recordReceiptOnGeneration(g, { ...receipt, model: "other" }, { strictReceipts: true });
    } catch (err) {
      thrown = err;
    }
    expect(thrown).toBeInstanceOf(Error);
    expect((thrown as Error).name).toBe("IdemcoreReceiptError");
    expect((thrown as IdemcoreReceiptError).verification.valid).toBe(false);
    expect(g.metadata[META_RECEIPT_VERIFIED]).toBe(false);
    expect(g.scores[0]!.value).toBe(0);
  });

  it("verify: false records presence without a score", () => {
    const { receipt } = makeSignedReceipt();
    const lf = new FallbackLangfuseClient();
    const g = lf.trace().generation();
    recordReceiptOnGeneration(g, receipt, { verify: false });
    expect(g.metadata[META_RECEIPT_VERIFIED]).toBeNull();
    expect(g.scores).toHaveLength(0);
  });

  it("sanitizes extra metadata", () => {
    const { receipt } = makeSignedReceipt();
    const lf = new FallbackLangfuseClient();
    const g = lf.trace().generation();
    recordReceiptOnGeneration(g, receipt, {
      extraMetadata: { api_key: "abc", authorization: "Bearer xyz", tenant: "t1", nested: { signature: "s" } },
    });
    expect(g.metadata.tenant).toBe("t1");
    expect(g.metadata.api_key).toBeUndefined();
    expect(g.metadata.authorization).toBeUndefined();
    expect((g.metadata.nested as Record<string, unknown>).signature).toBeUndefined();
    const s = sanitizeMetadata("token Bearer abcdef and ick_" + "A".repeat(16));
    expect(String(s)).not.toContain("abcdef");
    expect(String(s)).not.toContain("ick_" + "A".repeat(16));
  });
});

describe("no secret leakage", () => {
  it("never writes API keys, headers, signatures, public keys or internal compute fields to Langfuse", async () => {
    const secretKey = "secret-api-key-value-123456";
    const { receipt } = makeSignedReceipt({
      compute_node: "node-internal-xyz",
      internal_backend: "backend-internal-abc",
    });
    const { fetchImpl } = jsonFetch([
      { body: { ...completion("x", receipt), compute_backend: "backend-internal-abc" } },
      { body: completion("y", { ...receipt, finish_reason: "tampered" }) },
    ]);
    const lf = new FallbackLangfuseClient();
    const client = new IdemcoreLangfuseClient({
      apiKey: secretKey,
      fetch: fetchImpl,
      langfuse: lf,
      headers: { "x-extra": "header-value" },
      metadata: { apiKey: secretKey, authorization: "Bearer " + secretKey, compute_id: "c-1", app: "demo" },
    });
    await client.chat([{ role: "user", content: "Hi" }], {
      metadata: { secret: "s3", public_key: "pk" },
    });
    await client.chat("Hi again");
    const g = lf.trace().generation();
    recordReceiptOnGeneration(g, receipt, { extraMetadata: { signature: receipt.signature, private_key: "p" } });

    const dump = lfDump(lf);
    expect(dump).not.toContain(secretKey);
    expect(dump.toLowerCase()).not.toContain("bearer ");
    expect(dump).not.toContain(String(receipt.signature));
    expect(dump).not.toContain("A6EHv_POEL4dcN0Y50vAmWfk1jCbpQ1fHdyGZBJVMbg");
    expect(dump).not.toContain("node-internal-xyz");
    expect(dump).not.toContain("backend-internal-abc");
    expect(dump).not.toContain("header-value");
    for (const k of ["api_key", "apiKey", "authorization", "signature", "public_key", "private_key", "compute"]) {
      expect(dump).not.toContain('"' + k + '"');
    }
    expect(dump).toContain('"app":"demo"');
  });
});

describe("duck-typed Langfuse clients", () => {
  it("works with a minimal duck-typed client", async () => {
    const { receipt } = makeSignedReceipt();
    const { fetchImpl } = jsonFetch([{ body: completion("x", receipt) }]);
    const log: Array<Record<string, unknown>> = [];
    const duckGen = {
      id: "gen-1",
      traceId: "tr-1",
      metadata: {} as Record<string, unknown>,
      update(body: Record<string, unknown>) {
        if (body.metadata) Object.assign(this.metadata, body.metadata as object);
        log.push({ op: "update", body });
        return this;
      },
      end(body: Record<string, unknown>) {
        log.push({ op: "end", body });
        return this;
      },
      score(body: Record<string, unknown>) {
        log.push({ op: "score", body });
        return this;
      },
    };
    const duck = {
      trace: () => ({ id: "tr-1", generation: () => duckGen, update: () => undefined }),
      score: () => undefined,
      flush: () => undefined,
    };
    const client = new IdemcoreLangfuseClient({ apiKey: TEST_KEY, fetch: fetchImpl, langfuse: duck });
    const result = await client.chat("Hi");
    expect(result.receiptVerified).toBe(true);
    expect(duckGen.metadata[META_RECEIPT_VERIFIED]).toBe(true);
    expect(log.some((l) => l.op === "score" && (l.body as any).value === 1)).toBe(true);
    await client.flush();
  });

  it("records the score on the client when the observation has no score method", async () => {
    const { receipt } = makeSignedReceipt();
    const { fetchImpl } = jsonFetch([{ body: completion("x", { ...receipt, model: "changed" }) }]);
    const scores: Array<Record<string, unknown>> = [];
    const duckGen = { id: "g1", traceId: "t1", update: () => undefined, end: () => undefined };
    const duck = {
      trace: () => ({ id: "t1", generation: () => duckGen }),
      score: (body: Record<string, unknown>) => scores.push(body),
    };
    const client = new IdemcoreLangfuseClient({ apiKey: TEST_KEY, fetch: fetchImpl, langfuse: duck });
    await client.chat("Hi");
    expect(scores).toHaveLength(1);
    expect(scores[0]!.value).toBe(0);
    expect(scores[0]!.traceId).toBe("t1");
    expect(scores[0]!.observationId).toBe("g1");
  });

  it("works with the real Langfuse JS SDK client without network access", async () => {
    const { receipt } = makeSignedReceipt();
    const { fetchImpl } = jsonFetch([{ body: completion("Hello", receipt) }]);
    const sent: string[] = [];
    const customFetch = async (_url: string, init?: { body?: unknown }) => {
      sent.push(String(init?.body ?? ""));
      return new Response(JSON.stringify({ successes: [], errors: [] }), {
        status: 207,
        headers: { "content-type": "application/json" },
      });
    };
    const langfuse = new Langfuse({
      publicKey: "lf-public-test",
      secretKey: "lf-secret-test",
      baseUrl: "http://127.0.0.1:9",
    } as ConstructorParameters<typeof Langfuse>[0]);
    const realFetch = globalThis.fetch;
    globalThis.fetch = customFetch as unknown as typeof fetch;
    try {
    const client = new IdemcoreLangfuseClient({ apiKey: TEST_KEY, fetch: fetchImpl, langfuse });
    const result = await client.chat("Hi");
    expect(result.receiptVerified).toBe(true);
    const g = result.generation as { id: string; traceId: string; update: unknown };
    expect(typeof g.id).toBe("string");
    expect(typeof g.update).toBe("function");
    await langfuse.flushAsync();
    const queued = sent.join("|");
    expect(queued).toContain("idemcore_receipt_verified");
    expect(queued).toContain('"idemcore_receipt_present":true');
    expect(queued).toContain(computeReceiptSha256(receipt));
    expect(queued).not.toContain(TEST_KEY);
    expect(queued).not.toContain(String(receipt.signature));
    expect(queued).not.toContain("A6EHv_POEL4dcN0Y50vAmWfk1jCbpQ1fHdyGZBJVMbg");
    await langfuse.shutdownAsync();
    } finally {
      globalThis.fetch = realFetch;
    }
  });
});

describe("FallbackLangfuseClient", () => {
  it("supports trace, generation, span, score, update, end and flush", async () => {
    const lf = new FallbackLangfuseClient();
    const t = lf.trace({ name: "t", metadata: { a: 1 } });
    const g = t.generation({ name: "g" });
    const s = t.span({ name: "s" });
    g.update({ metadata: { b: 2 }, output: "o" });
    g.end({ metadata: { c: 3 } });
    g.score({ name: "n", value: 1 });
    lf.score({ name: "top", value: 0, traceId: t.id });
    lf.flush();
    await lf.flushAsync();
    expect(lf.traces).toHaveLength(1);
    expect(lf.generations).toHaveLength(1);
    expect(lf.spans).toHaveLength(1);
    expect(s.traceId).toBe(t.id);
    expect(g.ended).toBe(true);
    expect(g.metadata).toEqual({ b: 2, c: 3 });
    expect(t.metadata).toEqual({ a: 1 });
    expect(lf.scores).toHaveLength(2);
    expect(lf.flushCount).toBe(2);
    expect(g.toJSON().output).toBe("o");
    lf.clear();
    expect(lf.traces).toHaveLength(0);
  });
});

describe("ReceiptLedger, JSONL log and verifyReceipt", () => {
  it("records receipts in memory", () => {
    const { receipt } = makeSignedReceipt();
    const ledger = new ReceiptLedger();
    ledger.record(receipt, { responseId: "r1", model: "qwen3-30b-a3b-fp8" });
    expect(ledger.size).toBe(1);
    expect(ledger.lastReceipt).toEqual(receipt);
    expect(ledger.receiptEntries[0]!.receiptSha256).toBe(computeReceiptSha256(receipt));
    ledger.clearReceipts();
    expect(ledger.size).toBe(0);
  });

  it("persists one JSON line per call to receiptLogPath", async () => {
    const { receipt } = makeSignedReceipt();
    const path = await tmpFile();
    const { fetchImpl } = jsonFetch([
      { body: completion("a", receipt) },
      { body: completion("b", undefined) },
    ]);
    const client = new IdemcoreLangfuseClient({ apiKey: TEST_KEY, fetch: fetchImpl, receiptLogPath: path });
    await client.chat("1");
    await client.chat("2");
    const lines = readReceiptLog(path);
    expect(lines).toHaveLength(2);
    expect((lines[0] as any).receipt_verified).toBe(true);
    expect((lines[1] as any).receipt).toBeNull();
    expect((lines[1] as any).receipt_verified).toBe(false);
    expect(JSON.stringify(lines)).not.toContain(TEST_KEY);
  });

  it("verifies receipts offline with Ed25519 and canonical SHA-256", () => {
    const { receipt } = makeSignedReceipt();
    const ok = verifyReceipt(receipt, { expectedSha256: computeReceiptSha256(receipt) });
    expect(ok.valid).toBe(true);
    expect(ok.signatureVerified).toBe(true);
    expect(ok.hashVerified).toBe(true);
    expect(verifyReceipt({ receipt, receiptSha256: computeReceiptSha256(receipt) }).valid).toBe(true);
    expect(verifyReceipt({ ...receipt, finish_reason: "x" }).reason).toBe("invalid_signature");
    expect(verifyReceipt(null).reason).toBe("missing_receipt");
    const { signature: _sig, ...unsigned } = receipt;
    expect(verifyReceipt(unsigned).reason).toBe("missing_signature");
  });
});
