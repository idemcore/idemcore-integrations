import { afterEach, describe, expect, it } from "vitest";
import { generateKeyPairSync } from "node:crypto";
import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

import {
  FallbackLangsmithClient,
  FallbackRunTree,
  IdemcoreAPIError,
  IdemcoreConfigError,
  IdemcoreLangsmithClient,
  IdemcoreReceiptError,
  IdemcoreReceiptRecordError,
  ReceiptLedger,
  artifactReceipt,
  canonicalArtifactPath,
  computeReceiptSha256,
  createIdemcoreLangsmithClient,
  recordReceiptInLangsmith,
  sanitizeMetadata,
  verifyReceipt,
  IDEMCORE_MODELS,
  KEY_RECEIPT_PRESENT,
  KEY_RECEIPT_SHA256,
  KEY_RECEIPT_VERIFIED,
  KEY_RECEIPT_KEY_ID,
  KEY_RECEIPT_REASON,
  SCORE_RECEIPT_VERIFIED,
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
  const d = await mkdtemp(join(tmpdir(), "idemcore-langsmith-js-"));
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

function lastRun(ls: FallbackLangsmithClient) {
  expect(ls.runs.length).toBeGreaterThan(0);
  return ls.runs[ls.runs.length - 1]!;
}

function metaOf(run: { extra: Record<string, unknown> }): Record<string, unknown> {
  return (run.extra.metadata ?? {}) as Record<string, unknown>;
}

describe("package exports", () => {
  it("exports the factory as default", () => {
    expect(createDefault).toBe(createIdemcoreLangsmithClient);
  });

  it("lists the 3 hosted models", () => {
    expect([...IDEMCORE_MODELS]).toEqual(["qwen3-30b-a3b-fp8", "qwen3-coder-30b-a3b-fp8", "qwen3-vl-30b-a3b-fp8"]);
  });
});

describe("IdemcoreLangsmithClient happy path", () => {
  it("creates a run with receipt metadata and feedback 1.0 for a valid signed receipt", async () => {
    const { receipt } = makeSignedReceipt();
    const { calls, fetchImpl } = jsonFetch([{ body: completion("Hello", receipt) }]);
    const ls = new FallbackLangsmithClient();
    const client = new IdemcoreLangsmithClient({ apiKey: TEST_KEY, fetch: fetchImpl, langsmith: ls });
    const result = await client.chat("Hi");

    expect(result.content).toBe("Hello");
    expect(result.receiptVerified).toBe(true);
    expect(result.scoreValue).toBe(1.0);
    expect(calls[0]!.url).toBe("https://api.idemcore.net/v1/chat/completions");
    expect(calls[0]!.body.temperature).toBe(0);
    expect(calls[0]!.body.model).toBe("qwen3-30b-a3b-fp8");
    expect(calls[0]!.body.stream).toBe(false);

    const run = lastRun(ls);
    expect(run.name).toBe("idemcore.chat");
    expect(run.run_type).toBe("llm");
    expect(result.runId).toBe(run.id);
    const meta = metaOf(run);
    expect(meta[KEY_RECEIPT_PRESENT]).toBe(true);
    expect(meta[KEY_RECEIPT_SHA256]).toBe(computeReceiptSha256(receipt));
    expect(meta[KEY_RECEIPT_VERIFIED]).toBe(true);
    expect(meta[KEY_RECEIPT_KEY_ID]).toBe(TEST_KEY_ID);
    expect(meta[KEY_RECEIPT_REASON]).toBeUndefined();
    expect(meta["idemcore.temperature"]).toBe(0);
    expect(run.inputs.messages).toEqual([{ role: "user", content: "Hi" }]);
    expect(run.outputs).toEqual({ output: "Hello" });

    expect(ls.feedback).toHaveLength(1);
    expect(ls.feedback[0]!.key).toBe(SCORE_RECEIPT_VERIFIED);
    expect(ls.feedback[0]!.score).toBe(1.0);
    expect(ls.feedback[0]!.run_id).toBe(run.id);
    expect(ls.feedback[0]!.comment).toBeNull();
    expect(client.ledger.receipts).toHaveLength(1);
  });

  it("supports the 3 hosted models and a custom baseUrl", async () => {
    for (const model of IDEMCORE_MODELS) {
      const { receipt } = makeSignedReceipt({ model });
      const { calls, fetchImpl } = jsonFetch([{ body: completion("ok", receipt, "id-" + model, model) }]);
      const client = createIdemcoreLangsmithClient({
        apiKey: TEST_KEY,
        fetch: fetchImpl,
        model,
        baseUrl: "https://example.test/v1/",
      });
      const r = await client.chat([{ role: "user", content: "q" }]);
      expect(r.model).toBe(model);
      expect(calls[0]!.url).toBe("https://example.test/v1/chat/completions");
      expect(calls[0]!.body.model).toBe(model);
    }
  });

  it("always sends temperature 0 even when a caller passes another value", async () => {
    const { receipt } = makeSignedReceipt();
    const { calls, fetchImpl } = jsonFetch([{ body: completion("ok", receipt) }]);
    const client = new IdemcoreLangsmithClient({
      apiKey: TEST_KEY,
      fetch: fetchImpl,
      temperature: 0.9,
      extraBody: { temperature: 0.7, top_p: 0.5 },
    });
    await client.chat("Hi", { temperature: 0.4, extraBody: { temperature: 1 } });
    expect(calls[0]!.body.temperature).toBe(0);
    expect(calls[0]!.body.top_p).toBe(0.5);
    expect(client.temperature).toBe(0);
  });

  it("rejects unsupported models and missing API keys", async () => {
    expect(() => new IdemcoreLangsmithClient({ apiKey: TEST_KEY, model: "other-model" })).toThrow(IdemcoreConfigError);
    const { fetchImpl } = jsonFetch([{ body: completion("ok") }]);
    const saved = process.env.IDEMCORE_API_KEY;
    delete process.env.IDEMCORE_API_KEY;
    try {
      const client = new IdemcoreLangsmithClient({ fetch: fetchImpl });
      await expect(client.chat("Hi")).rejects.toThrow(IdemcoreConfigError);
    } finally {
      if (saved !== undefined) process.env.IDEMCORE_API_KEY = saved;
    }
  });

  it("reads the API key from IDEMCORE_API_KEY and sends it as a bearer header", async () => {
    const { receipt } = makeSignedReceipt();
    const { calls, fetchImpl } = jsonFetch([{ body: completion("ok", receipt) }]);
    const saved = process.env.IDEMCORE_API_KEY;
    process.env.IDEMCORE_API_KEY = TEST_KEY;
    try {
      const client = new IdemcoreLangsmithClient({ fetch: fetchImpl });
      await client.chat("Hi");
      const headers = calls[0]!.init.headers as Record<string, string>;
      expect(headers.authorization).toBe("Bearer " + TEST_KEY);
    } finally {
      if (saved === undefined) delete process.env.IDEMCORE_API_KEY;
      else process.env.IDEMCORE_API_KEY = saved;
    }
  });

  it("raises IdemcoreAPIError on non-2xx responses", async () => {
    const { fetchImpl } = jsonFetch([{ status: 401, body: { error: { message: "bad key" } } }]);
    const client = new IdemcoreLangsmithClient({ apiKey: TEST_KEY, fetch: fetchImpl, maxRetries: 0 });
    await expect(client.chat("Hi")).rejects.toThrow(IdemcoreAPIError);
  });

  it("uses a new FallbackLangsmithClient when no target is given", async () => {
    const { receipt } = makeSignedReceipt();
    const { fetchImpl } = jsonFetch([{ body: completion("ok", receipt) }]);
    const client = new IdemcoreLangsmithClient({ apiKey: TEST_KEY, fetch: fetchImpl });
    await client.chat("Hi");
    expect(client.langsmith).toBeInstanceOf(FallbackLangsmithClient);
    expect((client.langsmith as FallbackLangsmithClient).runs).toHaveLength(1);
    await client.flush();
    expect((client.langsmith as FallbackLangsmithClient).flushCount).toBe(1);
  });
});

describe("receipt failures", () => {
  it("records present=false, verified=false, reason and feedback 0.0 when the receipt is missing", async () => {
    const { fetchImpl } = jsonFetch([{ body: completion("Hello", null) }]);
    const ls = new FallbackLangsmithClient();
    const client = new IdemcoreLangsmithClient({ apiKey: TEST_KEY, fetch: fetchImpl, langsmith: ls });
    const r = await client.chat("Hi");
    expect(r.receiptVerified).toBe(false);
    const meta = metaOf(lastRun(ls));
    expect(meta[KEY_RECEIPT_PRESENT]).toBe(false);
    expect(meta[KEY_RECEIPT_VERIFIED]).toBe(false);
    expect(meta[KEY_RECEIPT_REASON]).toBe("missing_receipt");
    expect(ls.feedback[0]!.score).toBe(0.0);
    expect(ls.feedback[0]!.comment).toContain("missing_receipt");
  });

  it("records feedback 0.0 with a reason for a tampered receipt", async () => {
    const { receipt } = makeSignedReceipt();
    const tampered = { ...receipt, finish_reason: "changed" };
    const { fetchImpl } = jsonFetch([{ body: completion("Hello", tampered) }]);
    const ls = new FallbackLangsmithClient();
    const client = new IdemcoreLangsmithClient({ apiKey: TEST_KEY, fetch: fetchImpl, langsmith: ls });
    const r = await client.chat("Hi");
    expect(r.receiptVerified).toBe(false);
    const meta = metaOf(lastRun(ls));
    expect(meta[KEY_RECEIPT_PRESENT]).toBe(true);
    expect(meta[KEY_RECEIPT_VERIFIED]).toBe(false);
    expect(typeof meta[KEY_RECEIPT_REASON]).toBe("string");
    expect(ls.feedback[0]!.score).toBe(0.0);
  });

  it("records feedback 0.0 for a malformed receipt", () => {
    const ls = new FallbackLangsmithClient();
    const rec = recordReceiptInLangsmith(ls, { signature: 12345, key_id: "k" });
    expect(rec.valid).toBe(false);
    expect(ls.feedback[0]!.score).toBe(0.0);
    expect(metaOf(lastRun(ls))[KEY_RECEIPT_VERIFIED]).toBe(false);
  });

  it("strictReceipts records the failed run metadata and 0.0 feedback, then throws", async () => {
    const { fetchImpl } = jsonFetch([{ body: completion("Hello", null) }]);
    const ls = new FallbackLangsmithClient();
    const client = new IdemcoreLangsmithClient({ apiKey: TEST_KEY, fetch: fetchImpl, langsmith: ls, strictReceipts: true });
    let caught: unknown;
    try {
      await client.chat("Hi");
    } catch (err) {
      caught = err;
    }
    expect(caught).toBeInstanceOf(IdemcoreReceiptError);
    expect((caught as IdemcoreReceiptError).result?.content).toBe("Hello");
    expect(ls.runs).toHaveLength(1);
    expect(metaOf(lastRun(ls))[KEY_RECEIPT_VERIFIED]).toBe(false);
    expect(ls.feedback[0]!.score).toBe(0.0);
  });

  it("strictReceipts does not throw for a valid receipt", async () => {
    const { receipt } = makeSignedReceipt();
    const { fetchImpl } = jsonFetch([{ body: completion("Hello", receipt) }]);
    const client = new IdemcoreLangsmithClient({ apiKey: TEST_KEY, fetch: fetchImpl, strictReceipts: true });
    const r = await client.chat("Hi");
    expect(r.receiptVerified).toBe(true);
  });

  it("recordReceiptInLangsmith strictReceipts throws IdemcoreReceiptRecordError after recording", () => {
    const ls = new FallbackLangsmithClient();
    let caught: unknown;
    try {
      recordReceiptInLangsmith(ls, null, { strictReceipts: true });
    } catch (err) {
      caught = err;
    }
    expect(caught).toBeInstanceOf(IdemcoreReceiptRecordError);
    expect(ls.runs).toHaveLength(1);
    expect(ls.feedback[0]!.score).toBe(0.0);
  });
});

describe("run tree targets", () => {
  it("records metadata, outputs and feedback on a FallbackRunTree", async () => {
    const { receipt } = makeSignedReceipt();
    const { fetchImpl } = jsonFetch([{ body: completion("Tree", receipt) }]);
    const tree = new FallbackRunTree("my-run");
    const client = new IdemcoreLangsmithClient({ apiKey: TEST_KEY, fetch: fetchImpl, runTree: tree });
    const r = await client.chat("Hi");
    expect(r.run).toBe(tree);
    expect(r.runId).toBe(tree.id);
    expect(tree.metadata[KEY_RECEIPT_VERIFIED]).toBe(true);
    expect(tree.metadata[KEY_RECEIPT_SHA256]).toBe(computeReceiptSha256(receipt));
    expect(tree.outputs).toEqual({ output: "Tree" });
    expect(tree.feedback[0]!.key).toBe(SCORE_RECEIPT_VERIFIED);
    expect(tree.feedback[0]!.score).toBe(1.0);
    expect(tree.end_time).toBeNull();
  });

  it("ends the run tree when endRun is true", () => {
    const { receipt } = makeSignedReceipt();
    const tree = new FallbackRunTree();
    recordReceiptInLangsmith(tree, receipt, { endRun: true });
    expect(tree.end_time).not.toBeNull();
  });

  it("supports a JS SDK style run tree with a metadata setter and a client for feedback", () => {
    const { receipt } = makeSignedReceipt();
    const ls = new FallbackLangsmithClient();
    const sdkTree = {
      id: "tree-1",
      extra: {} as Record<string, unknown>,
      inputs: {},
      outputs: undefined as unknown,
      attachments: undefined as unknown,
      client: ls,
      end: async () => undefined,
      postRun: async () => undefined,
      patchRun: async () => undefined,
      set metadata(v: Record<string, unknown>) {
        this.extra.metadata = { ...((this.extra.metadata as object) ?? {}), ...v };
      },
      get metadata() {
        return (this.extra.metadata ?? {}) as Record<string, unknown>;
      },
    };
    const rec = recordReceiptInLangsmith(sdkTree, receipt, { attachReceipt: true });
    expect(rec.runRecorded).toBe(true);
    expect(sdkTree.metadata[KEY_RECEIPT_VERIFIED]).toBe(true);
    expect(rec.attachmentWritten).toBe(true);
    const att = (sdkTree.attachments as Record<string, [string, Uint8Array]>)[rec.attachmentPath!];
    expect(att![0]).toBe("application/json");
    expect(att![1]).toBeInstanceOf(Uint8Array);
    expect(ls.feedback).toHaveLength(1);
    expect(ls.feedback[0]!.run_id).toBe("tree-1");
  });
});

describe("client targets", () => {
  it("supports positional create_run / update_run / create_feedback style clients", () => {
    const { receipt } = makeSignedReceipt();
    const runs: Array<Record<string, unknown>> = [];
    const feedback: Array<Record<string, unknown>> = [];
    const positional = {
      create_run(name: string, inputs: Record<string, unknown>, runType: string, options: Record<string, unknown> = {}) {
        runs.push({ name, inputs, run_type: runType, ...options });
        return options.id;
      },
      update_run() {},
      create_feedback(runId: string, key: string, options: Record<string, unknown>) {
        feedback.push({ run_id: runId, key, ...options });
      },
    };
    const rec = recordReceiptInLangsmith(positional, receipt, { projectName: "proj" });
    expect(rec.runRecorded).toBe(true);
    expect(runs).toHaveLength(1);
    expect(runs[0]!.project_name).toBe("proj");
    expect((runs[0]!.extra as { metadata: Record<string, unknown> }).metadata[KEY_RECEIPT_VERIFIED]).toBe(true);
    expect(feedback[0]!.key).toBe(SCORE_RECEIPT_VERIFIED);
    expect(feedback[0]!.score).toBe(1.0);
  });

  it("updates an existing run when runId is given", () => {
    const { receipt } = makeSignedReceipt();
    const ls = new FallbackLangsmithClient();
    const id = ls.createRun({ name: "existing", inputs: {}, run_type: "llm" });
    const rec = recordReceiptInLangsmith(ls, receipt, { runId: id });
    expect(rec.runId).toBe(id);
    expect(ls.runs).toHaveLength(1);
    expect(ls.runMetadata(id)[KEY_RECEIPT_VERIFIED]).toBe(true);
  });

  it("collects rows on a plain object target", () => {
    const { receipt } = makeSignedReceipt();
    const target: Record<string, unknown> = {};
    const rec = recordReceiptInLangsmith(target, receipt);
    expect(rec.runRecorded).toBe(true);
    expect((target.runs as unknown[]).length).toBe(1);
    expect((target.feedback as Array<{ score: number }>)[0]!.score).toBe(1.0);
  });

  it("adds model, response id, and sanitized extra metadata", () => {
    const { receipt } = makeSignedReceipt();
    const ls = new FallbackLangsmithClient();
    recordReceiptInLangsmith(ls, receipt, {
      model: "qwen3-vl-30b-a3b-fp8",
      responseId: "chatcmpl-9",
      extraMetadata: { team: "qa", api_key: "should-not-appear", [KEY_RECEIPT_VERIFIED]: false },
    });
    const meta = ls.runMetadata(lastRun(ls).id);
    expect(meta["idemcore.model"]).toBe("qwen3-vl-30b-a3b-fp8");
    expect(meta["idemcore.response_id"]).toBe("chatcmpl-9");
    expect(meta.team).toBe("qa");
    expect(meta.api_key).toBeUndefined();
    expect(meta[KEY_RECEIPT_VERIFIED]).toBe(true);
  });

  it("can skip feedback", () => {
    const { receipt } = makeSignedReceipt();
    const ls = new FallbackLangsmithClient();
    const rec = recordReceiptInLangsmith(ls, receipt, { recordFeedback: false });
    expect(rec.scoreValue).toBeNull();
    expect(ls.feedback).toHaveLength(0);
  });
});

describe("attachments and redaction", () => {
  it("attaches the redacted canonical receipt as receipts/<sha256>.json when enabled", async () => {
    const { receipt } = makeSignedReceipt({ api_key: "leak-me-please-123", compute_backend: "node-secret" });
    const { fetchImpl } = jsonFetch([{ body: completion("Hello", receipt) }]);
    const ls = new FallbackLangsmithClient();
    const client = new IdemcoreLangsmithClient({ apiKey: TEST_KEY, fetch: fetchImpl, langsmith: ls, attachReceipts: true });
    const r = await client.chat("Hi");
    const digest = computeReceiptSha256(receipt);
    expect(r.attachmentPath).toBe("receipts/" + digest + ".json");
    const att = ls.attachments(r.runId) as Record<string, { content_type: string; data: string }>;
    expect(Object.keys(att)).toEqual(["receipts/" + digest + ".json"]);
    const text = att["receipts/" + digest + ".json"]!.data;
    const parsed = JSON.parse(text) as Record<string, unknown>;
    expect(parsed.request_id).toBe("req_001");
    expect(parsed.signature).toBeUndefined();
    expect(parsed.public_key).toBeUndefined();
    expect(text).not.toContain(String(receipt.signature));
    expect(text).not.toContain("A6EHv_POEL4dcN0Y50vAmWfk1jCbpQ1fHdyGZBJVMbg");
    expect(text).not.toContain("leak-me-please-123");
    expect(text).not.toContain("node-secret");
  });

  it("does not attach receipts by default", async () => {
    const { receipt } = makeSignedReceipt();
    const { fetchImpl } = jsonFetch([{ body: completion("Hello", receipt) }]);
    const ls = new FallbackLangsmithClient();
    const client = new IdemcoreLangsmithClient({ apiKey: TEST_KEY, fetch: fetchImpl, langsmith: ls });
    const r = await client.chat("Hi");
    expect(r.attachmentPath).toBeNull();
    expect(ls.attachments()).toEqual({});
  });

  it("canonicalArtifactPath accepts whole 64-hex digests", () => {
    expect(canonicalArtifactPath("A".repeat(64))).toBe("receipts/" + "a".repeat(64) + ".json");
    expect(canonicalArtifactPath("xyz")).toBeNull();
    expect(canonicalArtifactPath(null)).toBeNull();
  });

  it("artifactReceipt drops signature and public key fields", () => {
    const { receipt } = makeSignedReceipt();
    const red = artifactReceipt(receipt);
    expect(red.signature).toBeUndefined();
    expect(red.public_key).toBeUndefined();
    expect(red.key_id).toBe(TEST_KEY_ID);
  });

  it("sanitizeMetadata removes secret-looking keys and token-looking values", () => {
    const clean = sanitizeMetadata({
      authorization: "Bearer abc",
      nested: { password: "x", note: "Bearer abcdef", ok: 1 },
      list: ["fine"],
    }) as Record<string, any>;
    expect(clean.authorization).toBeUndefined();
    expect(clean.nested.password).toBeUndefined();
    expect(clean.nested.note).toBe("[redacted]");
    expect(clean.nested.ok).toBe(1);
  });
});

describe("no API key, secret, or internal compute leakage", () => {
  it("never writes the API key, authorization, signature, public key, or compute fields to runs, metadata, outputs, feedback, or attachments", async () => {
    const { receipt } = makeSignedReceipt({
      compute_node: "compute-internal-xyz",
      hardware_id: "hw-internal-123",
    });
    const tampered = { ...receipt, model: "tampered" };
    const { fetchImpl } = jsonFetch([
      { body: completion("Hello", receipt) },
      { body: completion("Again", tampered) },
      { body: completion("None", null) },
    ]);
    const ls = new FallbackLangsmithClient();
    const tree = new FallbackRunTree();
    const client = new IdemcoreLangsmithClient({
      apiKey: TEST_KEY,
      fetch: fetchImpl,
      langsmith: ls,
      attachReceipts: true,
      metadata: { authorization: "Bearer " + TEST_KEY, apiKey: TEST_KEY },
    });
    await client.chat("Hi");
    await client.chat("Hi");
    await client.chat("Hi");
    const treeClient = new IdemcoreLangsmithClient({ apiKey: TEST_KEY, fetch: fetchImpl, runTree: tree, attachReceipts: true });
    await treeClient.chat("Hi");

    const dump = JSON.stringify({ all: ls.toJSON(), attachments: ls.attachments(), tree: tree.toJSON() });
    expect(dump).toContain("idemcore.receipt.verified");
    expect(dump).not.toContain(TEST_KEY);
    expect(dump.toLowerCase()).not.toContain("bearer ");
    expect(dump).not.toContain(String(receipt.signature));
    expect(dump).not.toContain("A6EHv_POEL4dcN0Y50vAmWfk1jCbpQ1fHdyGZBJVMbg");
    expect(dump).not.toContain("compute-internal-xyz");
    expect(dump).not.toContain("hw-internal-123");
    expect(dump).not.toContain('"signature"');
    expect(dump).not.toContain('"public_key"');
  });
});

describe("ledger, JSONL log, and offline verification", () => {
  it("writes one JSON line per call to receiptLogPath", async () => {
    const path = await tmpFile();
    const { receipt } = makeSignedReceipt();
    const { fetchImpl } = jsonFetch([{ body: completion("Hello", receipt) }]);
    const client = new IdemcoreLangsmithClient({ apiKey: TEST_KEY, fetch: fetchImpl, receiptLogPath: path });
    await client.chat("Hi");
    await client.chat("Hi");
    const lines = (await readFile(path, "utf8")).trim().split("\n").map((l) => JSON.parse(l) as Record<string, unknown>);
    expect(lines).toHaveLength(2);
    expect(lines[0]!.receipt_sha256).toBe(computeReceiptSha256(receipt));
    expect(lines[0]!.receipt_verified).toBe(true);
  });

  it("ReceiptLedger records entries and verifies offline", () => {
    const { receipt } = makeSignedReceipt();
    const ledger = new ReceiptLedger();
    ledger.record(receipt, { responseId: "r1", model: "qwen3-30b-a3b-fp8" });
    expect(ledger.lastReceipt).toEqual(receipt);
    const v = verifyReceipt(ledger.lastReceipt);
    expect(v.valid).toBe(true);
    expect(v.receiptSha256).toBe(computeReceiptSha256(receipt));
  });

  it("verifyReceipt fails for a tampered receipt and a wrong public key", () => {
    const { receipt } = makeSignedReceipt();
    expect(verifyReceipt({ ...receipt, request_id: "req_002" }).valid).toBe(false);
    const other = { rawPub: generateKeyPairSync("ed25519").publicKey.export({ format: "der", type: "spki" }).subarray(-32) };
    expect(verifyReceipt(receipt, { publicKey: other.rawPub }).valid).toBe(false);
  });
});

describe("FallbackLangsmithClient", () => {
  it("accepts both createRun call styles and merges extra metadata on update", () => {
    const ls = new FallbackLangsmithClient("proj");
    const a = ls.createRun({ name: "a", inputs: { x: 1 }, run_type: "llm", extra: { metadata: { k: 1 } } });
    const b = ls.create_run("b", { y: 2 }, "chain");
    ls.updateRun(a, { extra: { metadata: { k2: 2 } }, outputs: { o: 1 } });
    expect(ls.runs).toHaveLength(2);
    expect(ls.runMetadata(a)).toEqual({ k: 1, k2: 2 });
    expect(ls.getRun(b)!.project_name).toBe("proj");
    ls.clear();
    expect(ls.runs).toHaveLength(0);
  });
});
