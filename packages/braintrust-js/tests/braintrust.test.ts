import { afterEach, describe, expect, it } from "vitest";
import { generateKeyPairSync, sign as cryptoSign } from "node:crypto";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

import {
  FallbackAttachment,
  FallbackBraintrustLogger,
  FallbackSpan,
  IdemcoreAPIError,
  IdemcoreBraintrustClient,
  IdemcoreConfigError,
  IdemcoreReceiptError,
  IdemcoreReceiptRecordError,
  ReceiptLedger,
  artifactReceipt,
  canonicalArtifactPath,
  canonicalReceiptBytes,
  computeReceiptSha256,
  createIdemcoreBraintrustClient,
  readReceiptLog,
  recordReceiptInBraintrust,
  sanitizeMetadata,
  verifyReceipt,
  IDEMCORE_MODELS,
  KEY_RECEIPT_PRESENT,
  KEY_RECEIPT_SHA256,
  KEY_RECEIPT_VERIFIED,
  KEY_RECEIPT_KEY_ID,
  KEY_RECEIPT_REASON,
} from "../src/index.js";
import createDefault from "../src/index.js";

const TEST_KEY = "test-key-placeholder-value";
type Call = { url: string; init: RequestInit; body: Record<string, any> };
const tmpDirs: string[] = [];

afterEach(async () => {
  while (tmpDirs.length) await rm(tmpDirs.pop()!, { recursive: true, force: true });
});

async function tmpFile(name = "receipts.jsonl") {
  const d = await mkdtemp(join(tmpdir(), "idemcore-braintrust-js-"));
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

function dump(bt: FallbackBraintrustLogger): string {
  return JSON.stringify({ rows: bt.rows, spans: bt.spans.map((s) => s.toJSON()) });
}

function lastSpan(bt: FallbackBraintrustLogger): FallbackSpan {
  expect(bt.spans.length).toBeGreaterThan(0);
  return bt.spans[bt.spans.length - 1]!;
}

describe("package exports", () => {
  it("exports the factory as default", () => {
    expect(createDefault).toBe(createIdemcoreBraintrustClient);
  });

  it("lists the 3 hosted models", () => {
    expect([...IDEMCORE_MODELS]).toEqual(["qwen3-30b-a3b-fp8", "qwen3-coder-30b-a3b-fp8", "qwen3-vl-30b-a3b-fp8"]);
  });
});

describe("IdemcoreBraintrustClient happy path", () => {
  it("logs a span with receipt metadata and score 1.0 for a valid signed receipt", async () => {
    const { receipt } = makeSignedReceipt();
    const { calls, fetchImpl } = jsonFetch([{ body: completion("Hello", receipt) }]);
    const bt = new FallbackBraintrustLogger();
    const client = new IdemcoreBraintrustClient({ apiKey: TEST_KEY, fetch: fetchImpl, braintrust: bt });
    const result = await client.chat("Hi");

    expect(result.content).toBe("Hello");
    expect(result.receiptVerified).toBe(true);
    expect(result.scoreValue).toBe(1.0);
    expect(calls[0]!.url).toBe("https://api.idemcore.net/v1/chat/completions");
    expect(calls[0]!.body.temperature).toBe(0);
    expect(calls[0]!.body.model).toBe("qwen3-30b-a3b-fp8");

    const span = lastSpan(bt);
    expect(span.name).toBe("idemcore.chat");
    expect(span.closed).toBe(true);
    const meta = span.row.metadata as Record<string, unknown>;
    expect(meta[KEY_RECEIPT_PRESENT]).toBe(true);
    expect(meta[KEY_RECEIPT_SHA256]).toBe(computeReceiptSha256(receipt));
    expect(meta[KEY_RECEIPT_VERIFIED]).toBe(true);
    expect(meta[KEY_RECEIPT_KEY_ID]).toBe("ed25519-test-key");
    expect(meta[KEY_RECEIPT_REASON]).toBeUndefined();
    expect(meta["idemcore.model"]).toBe("qwen3-30b-a3b-fp8");
    expect(meta["idemcore.temperature"]).toBe(0);
    expect((span.row.scores as unknown as Record<string, unknown>).idemcore_receipt_verified).toBe(1.0);
    expect(span.row.input).toEqual([{ role: "user", content: "Hi" }]);
    expect(span.row.output).toBe("Hello");
    expect(result.spanId).toBe(span.id);
    expect(client.ledger.size).toBe(1);
  });

  it("uses a built-in fallback logger when no Braintrust target is given", async () => {
    const { receipt } = makeSignedReceipt();
    const { fetchImpl } = jsonFetch([{ body: completion("Hi", receipt) }]);
    const client = createIdemcoreBraintrustClient({ apiKey: TEST_KEY, fetch: fetchImpl });
    expect(client.braintrust).toBeInstanceOf(FallbackBraintrustLogger);
    const r = await client.chat([{ role: "user", content: "x" }]);
    expect(r.receiptVerified).toBe(true);
  });

  it.each(["qwen3-30b-a3b-fp8", "qwen3-coder-30b-a3b-fp8", "qwen3-vl-30b-a3b-fp8"])("supports model %s", async (model) => {
    const { fetchImpl, calls } = jsonFetch([{ body: completion("ok", null, "id", model) }]);
    const client = new IdemcoreBraintrustClient({ apiKey: TEST_KEY, fetch: fetchImpl, model });
    await client.chat("q", { temperature: 0 });
    expect(calls[0]!.body.model).toBe(model);
    expect(calls[0]!.body.temperature).toBe(0);
  });

  it("rejects unsupported models and missing API keys", async () => {
    expect(() => new IdemcoreBraintrustClient({ apiKey: TEST_KEY, model: "other-model" })).toThrow(IdemcoreConfigError);
    const { fetchImpl } = jsonFetch([{ body: completion("ok") }]);
    const saved = process.env.IDEMCORE_API_KEY;
    delete process.env.IDEMCORE_API_KEY;
    try {
      const client = new IdemcoreBraintrustClient({ fetch: fetchImpl });
      await expect(client.chat("q")).rejects.toThrow(IdemcoreConfigError);
    } finally {
      if (saved !== undefined) process.env.IDEMCORE_API_KEY = saved;
    }
  });

  it("reads the API key from IDEMCORE_API_KEY and honours a custom baseUrl", async () => {
    const saved = process.env.IDEMCORE_API_KEY;
    process.env.IDEMCORE_API_KEY = TEST_KEY;
    try {
      const { fetchImpl, calls } = jsonFetch([{ body: completion("ok") }]);
      const client = new IdemcoreBraintrustClient({ fetch: fetchImpl, baseUrl: "https://example.test/v1/" });
      await client.chat("q");
      expect(calls[0]!.url).toBe("https://example.test/v1/chat/completions");
      const headers = calls[0]!.init.headers as Record<string, string>;
      expect(headers.authorization).toBe("Bearer " + TEST_KEY);
    } finally {
      if (saved === undefined) delete process.env.IDEMCORE_API_KEY;
      else process.env.IDEMCORE_API_KEY = saved;
    }
  });

  it("enforces temperature 0 even when callers pass another temperature", async () => {
    const { fetchImpl, calls } = jsonFetch([{ body: completion("ok") }]);
    const client = new IdemcoreBraintrustClient({
      apiKey: TEST_KEY,
      fetch: fetchImpl,
      temperature: 0.7,
      extraBody: { temperature: 0.9, top_p: 1 },
    });
    await client.chat("q", { temperature: 0.5, extraBody: { temperature: 1 }, maxTokens: 16, stop: "END" });
    expect(calls[0]!.body.temperature).toBe(0);
    expect(calls[0]!.body.top_p).toBe(1);
    expect(calls[0]!.body.max_tokens).toBe(16);
    expect(calls[0]!.body.stop).toEqual(["END"]);
    expect(calls[0]!.body.stream).toBe(false);
    expect(client.temperature).toBe(0);
  });

  it("raises IdemcoreAPIError on HTTP errors", async () => {
    const { fetchImpl } = jsonFetch([{ status: 401, body: { error: { message: "bad key" } } }]);
    const client = new IdemcoreBraintrustClient({ apiKey: TEST_KEY, fetch: fetchImpl, maxRetries: 0 });
    await expect(client.chat("q")).rejects.toThrow(IdemcoreAPIError);
  });
});

describe("receipt failures", () => {
  it("records score 0.0 and a reason when the receipt is missing", async () => {
    const { fetchImpl } = jsonFetch([{ body: completion("Hello") }]);
    const bt = new FallbackBraintrustLogger();
    const client = new IdemcoreBraintrustClient({ apiKey: TEST_KEY, fetch: fetchImpl, braintrust: bt });
    const r = await client.chat("Hi");
    expect(r.receiptVerified).toBe(false);
    const span = lastSpan(bt);
    const meta = span.row.metadata as Record<string, unknown>;
    expect(meta[KEY_RECEIPT_PRESENT]).toBe(false);
    expect(meta[KEY_RECEIPT_VERIFIED]).toBe(false);
    expect(meta[KEY_RECEIPT_REASON]).toBe("missing_receipt");
    expect((span.row.scores as unknown as Record<string, unknown>).idemcore_receipt_verified).toBe(0.0);
  });

  it("records score 0.0 for a tampered receipt", async () => {
    const { receipt } = makeSignedReceipt();
    receipt.output_preview = "changed";
    const { fetchImpl } = jsonFetch([{ body: completion("Hello", receipt) }]);
    const bt = new FallbackBraintrustLogger();
    const client = new IdemcoreBraintrustClient({ apiKey: TEST_KEY, fetch: fetchImpl, braintrust: bt });
    const r = await client.chat("Hi");
    expect(r.receiptVerified).toBe(false);
    expect(r.verification.reason).toBe("invalid_signature");
    expect((lastSpan(bt).row.scores as unknown as Record<string, unknown>).idemcore_receipt_verified).toBe(0.0);
  });

  it("records score 0.0 for a malformed receipt value", () => {
    const bt = new FallbackBraintrustLogger();
    const rec = recordReceiptInBraintrust(bt, "not-an-object");
    expect(rec.valid).toBe(false);
    expect(rec.scoreValue).toBe(0.0);
    expect(lastSpan(bt).row.metadata).toMatchObject({ [KEY_RECEIPT_VERIFIED]: false });
  });

  it("strictReceipts records the failed metadata and 0.0 score, then throws IdemcoreReceiptError", async () => {
    const { receipt } = makeSignedReceipt();
    receipt.request_id = "tampered";
    const { fetchImpl } = jsonFetch([{ body: completion("Hello", receipt) }]);
    const bt = new FallbackBraintrustLogger();
    const client = new IdemcoreBraintrustClient({
      apiKey: TEST_KEY,
      fetch: fetchImpl,
      braintrust: bt,
      strictReceipts: true,
    });
    let caught: unknown;
    try {
      await client.chat("Hi");
    } catch (err) {
      caught = err;
    }
    expect(caught).toBeInstanceOf(IdemcoreReceiptError);
    const e = caught as IdemcoreReceiptError;
    expect(e.verification.valid).toBe(false);
    expect(e.result?.content).toBe("Hello");
    const span = lastSpan(bt);
    expect((span.row.metadata as unknown as Record<string, unknown>)[KEY_RECEIPT_VERIFIED]).toBe(false);
    expect((span.row.scores as unknown as Record<string, unknown>).idemcore_receipt_verified).toBe(0.0);
  });

  it("strictReceipts does not throw for a valid receipt", async () => {
    const { receipt } = makeSignedReceipt();
    const { fetchImpl } = jsonFetch([{ body: completion("Hello", receipt) }]);
    const client = new IdemcoreBraintrustClient({ apiKey: TEST_KEY, fetch: fetchImpl, strictReceipts: true });
    await expect(client.chat("Hi")).resolves.toMatchObject({ receiptVerified: true });
  });
});

describe("recordReceiptInBraintrust", () => {
  it("logs directly on targets without startSpan when startSpan is disabled", () => {
    const { receipt } = makeSignedReceipt();
    const bt = new FallbackBraintrustLogger();
    const rec = recordReceiptInBraintrust(bt, receipt, { startSpan: false });
    expect(rec.logged).toBe(true);
    expect(bt.spans.length).toBe(0);
    expect(bt.rows.length).toBe(1);
    expect((bt.rows[0]!.scores as unknown as Record<string, unknown>).idemcore_receipt_verified).toBe(1.0);
  });

  it("collects rows on a plain object target", () => {
    const { receipt } = makeSignedReceipt();
    const target: Record<string, unknown> = {};
    recordReceiptInBraintrust(target, receipt);
    expect((target.rows as unknown[]).length).toBe(1);
  });

  it("works with a duck-typed Braintrust JS logger, experiment and span", () => {
    const { receipt } = makeSignedReceipt();
    // Mimics the Braintrust JS SDK shape: log(event), startSpan({ name }) -> span with log/end.
    class JsSpan {
      id = "span-js";
      events: Record<string, unknown>[] = [];
      ended = false;
      log(event: Record<string, unknown>) {
        this.events.push(event);
      }
      end() {
        this.ended = true;
      }
    }
    class JsLogger {
      spans: JsSpan[] = [];
      rows: Record<string, unknown>[] = [];
      flushed = 0;
      startSpan(opts: { name?: string }) {
        const s = new JsSpan();
        (s as unknown as unknown as Record<string, unknown>).name = opts.name;
        this.spans.push(s);
        return s;
      }
      log(event: Record<string, unknown>) {
        this.rows.push(event);
        return "row";
      }
      async flush() {
        this.flushed += 1;
      }
    }
    const logger = new JsLogger();
    const rec = recordReceiptInBraintrust(logger, receipt);
    expect(rec.logged).toBe(true);
    expect(logger.spans.length).toBe(1);
    expect(logger.spans[0]!.ended).toBe(true);
    const ev = logger.spans[0]!.events[0]!;
    expect((ev.metadata as unknown as Record<string, unknown>)[KEY_RECEIPT_VERIFIED]).toBe(true);
    expect((ev.scores as unknown as Record<string, unknown>).idemcore_receipt_verified).toBe(1.0);

    const experiment = new JsLogger();
    recordReceiptInBraintrust(experiment, receipt, { startSpan: false });
    expect(experiment.rows.length).toBe(1);

    const span = new JsSpan();
    recordReceiptInBraintrust(span, receipt);
    expect(span.events.length).toBe(1);
  });

  it("chat() logs through a duck-typed Braintrust logger and flush() forwards", async () => {
    const { receipt } = makeSignedReceipt();
    const { fetchImpl } = jsonFetch([{ body: completion("Hello", receipt) }]);
    const rows: Record<string, unknown>[] = [];
    let flushed = 0;
    const logger = {
      log(ev: Record<string, unknown>) {
        rows.push(ev);
      },
      flush() {
        flushed += 1;
      },
    };
    const client = new IdemcoreBraintrustClient({ apiKey: TEST_KEY, fetch: fetchImpl, logger });
    await client.chat("Hi");
    await client.flush();
    expect(rows.length).toBe(1);
    expect(flushed).toBe(1);
  });

  it("strictReceipts on the helper throws after recording", () => {
    const bt = new FallbackBraintrustLogger();
    expect(() => recordReceiptInBraintrust(bt, null, { strictReceipts: true })).toThrow(IdemcoreReceiptRecordError);
    expect((lastSpan(bt).row.scores as unknown as Record<string, unknown>).idemcore_receipt_verified).toBe(0.0);
  });

  it("keeps extra metadata but never lets it override receipt keys", () => {
    const { receipt } = makeSignedReceipt();
    const bt = new FallbackBraintrustLogger();
    recordReceiptInBraintrust(bt, receipt, {
      extraMetadata: { [KEY_RECEIPT_VERIFIED]: false, team: "eval", api_key: "should-not-appear" },
    });
    const meta = lastSpan(bt).row.metadata as Record<string, unknown>;
    expect(meta[KEY_RECEIPT_VERIFIED]).toBe(true);
    expect(meta.team).toBe("eval");
    expect(meta.api_key).toBeUndefined();
  });
});

describe("redacted receipt attachment", () => {
  it("attaches receipts/<sha256>.json without signature, public key, secrets or compute fields", () => {
    const { receipt } = makeSignedReceipt({
      api_key: "secret-value-123456",
      compute_node: "node-internal",
      internal_backend: "backend-x",
    });
    const bt = new FallbackBraintrustLogger();
    const rec = recordReceiptInBraintrust(bt, receipt, { attachReceipt: true, output: "answer" });
    const digest = computeReceiptSha256(receipt);
    expect(rec.attachmentPath).toBe("receipts/" + digest + ".json");
    expect(rec.attachmentWritten).toBe(true);
    const span = lastSpan(bt);
    const out = span.row.output as Record<string, unknown>;
    expect(out.output).toBe("answer");
    const att = out.idemcore_receipt as Record<string, unknown>;
    expect(att.filename).toBe("receipts/" + digest + ".json");
    const data = JSON.parse(String(att.data)) as Record<string, unknown>;
    expect(data.signature).toBeUndefined();
    expect(data.public_key).toBeUndefined();
    expect(data.api_key).toBeUndefined();
    expect(data.compute_node).toBeUndefined();
    expect(data.internal_backend).toBeUndefined();
    expect(data.request_id).toBe("req_001");
    expect(bt.attachments().length).toBe(1);
  });

  it("attaches from the client when attachReceipts is enabled", async () => {
    const { receipt } = makeSignedReceipt();
    const { fetchImpl } = jsonFetch([{ body: completion("Hello", receipt) }]);
    const bt = new FallbackBraintrustLogger();
    const client = new IdemcoreBraintrustClient({
      apiKey: TEST_KEY,
      fetch: fetchImpl,
      braintrust: bt,
      attachReceipts: true,
    });
    const r = await client.chat("Hi");
    expect(r.attachmentPath).toBe("receipts/" + computeReceiptSha256(receipt) + ".json");
    const out = lastSpan(bt).row.output as Record<string, unknown>;
    expect(out.output).toBe("Hello");
    expect((out.idemcore_receipt as unknown as Record<string, unknown>).filename).toBe(r.attachmentPath);
  });

  it("does not attach when disabled or when the receipt is missing", () => {
    const { receipt } = makeSignedReceipt();
    const bt = new FallbackBraintrustLogger();
    expect(recordReceiptInBraintrust(bt, receipt).attachmentPath).toBeNull();
    expect(recordReceiptInBraintrust(bt, null, { attachReceipt: true }).attachmentPath).toBeNull();
    expect(bt.attachments().length).toBe(0);
  });

  it("artifactReceipt and canonicalArtifactPath helpers", () => {
    const { receipt } = makeSignedReceipt();
    const red = artifactReceipt(receipt);
    expect(red.signature).toBeUndefined();
    expect(red.public_key).toBeUndefined();
    expect(canonicalArtifactPath("zz")).toBeNull();
    expect(canonicalArtifactPath(computeReceiptSha256(receipt))).toMatch(/^receipts\/[0-9a-f]{64}\.json$/);
    const a = new FallbackAttachment({ data: "{}", filename: "receipts/x.json" });
    expect(a.toJSON()).toEqual({ filename: "receipts/x.json", content_type: "application/json", data: "{}" });
  });
});

describe("no secret leakage into Braintrust", () => {
  it("never writes API keys, authorization values, signatures, public keys or internal compute fields", async () => {
    const apiKey = "ick_" + "A".repeat(20);
    const { receipt } = makeSignedReceipt({
      note: "Authorization: Bearer " + apiKey,
      authorization: "Bearer " + apiKey,
      compute_backend_id: "compute-internal-1",
      hardware_device: "dev-internal",
    });
    const sig = String(receipt.signature);
    const pub = String(receipt.public_key);
    const { fetchImpl } = jsonFetch([{ body: completion("Hello " + sig, receipt) }]);
    const bt = new FallbackBraintrustLogger();
    const client = new IdemcoreBraintrustClient({
      apiKey,
      fetch: fetchImpl,
      braintrust: bt,
      attachReceipts: true,
      metadata: { api_key: apiKey, authorization: "Bearer " + apiKey, compute: "internal-compute" },
    });
    await client.chat("My key is Bearer " + apiKey + " and sig " + sig, {
      metadata: { secret_token: apiKey, public_key: pub },
    });
    recordReceiptInBraintrust(bt, receipt, {
      attachReceipt: true,
      input: { authorization: "Bearer " + apiKey, text: sig + " " + pub },
      output: { signature: sig, public_key: pub, value: apiKey },
      extraMetadata: { private_key: "x", host_id: "h" },
    });
    const text = dump(bt);
    expect(text).not.toContain(apiKey);
    expect(text).not.toContain(sig);
    expect(text).not.toContain(pub);
    expect(text.toLowerCase()).not.toContain("bearer ick_");
    expect(text).not.toContain("compute-internal-1");
    expect(text).not.toContain("dev-internal");
    expect(text).not.toContain("internal-compute");
    expect(text).not.toContain("compute_backend_id");
  });

  it("sanitizeMetadata drops sensitive keys and scrubs credential-like values", () => {
    const clean = sanitizeMetadata({
      apiKey: "a",
      nested: { password: "p", ok: "Bearer abcdef", fine: 1 },
      list: ["sk-" + "b".repeat(20)],
    }) as Record<string, any>;
    expect(clean.apiKey).toBeUndefined();
    expect(clean.nested.password).toBeUndefined();
    expect(clean.nested.ok).toBe("[redacted]");
    expect(clean.nested.fine).toBe(1);
    expect(clean.list[0]).toBe("[redacted]");
  });
});

describe("FallbackBraintrustLogger", () => {
  it("supports log, startSpan, traced, flush and summarize", async () => {
    const bt = new FallbackBraintrustLogger({ project: "p", experiment: "e" });
    bt.log({ input: "a", scores: { idemcore_receipt_verified: 1 }, metadata: { x: 1 } });
    bt.log({ scores: { idemcore_receipt_verified: 0 }, metadata: { y: 2 } });
    const span = bt.startSpan({ name: "root" });
    const child = span.startSpan({ name: "child" });
    child.log({ metadata: { c: true } });
    expect(child.parentId).toBe(span.id);
    const value = await bt.traced(async (s) => {
      s.log({ output: "t" });
      return 42;
    });
    expect(value).toBe(42);
    expect(bt.spans.every((s) => s.closed || s === span || s === child)).toBe(true);
    bt.flush();
    expect(bt.flushCount).toBe(1);
    const summary = bt.summarize() as Record<string, any>;
    expect(summary.rows).toBe(2);
    expect(summary.spans).toBe(3);
    expect(summary.scores.idemcore_receipt_verified).toEqual({ count: 2, mean: 0.5 });
    expect(summary.project).toBe("p");
    bt.clear();
    expect(bt.rows.length).toBe(0);
  });
});

describe("ReceiptLedger, JSONL and offline verification", () => {
  it("records receipts in memory and verifies offline with Ed25519", () => {
    const { receipt, rawPub } = makeSignedReceipt();
    const ledger = new ReceiptLedger();
    ledger.record(receipt, { responseId: "r1", model: "qwen3-30b-a3b-fp8" });
    expect(ledger.size).toBe(1);
    expect(ledger.lastReceipt).toEqual(receipt);
    const ok = verifyReceipt(ledger.lastReceipt);
    expect(ok.valid).toBe(true);
    expect(ok.receiptSha256).toBe(computeReceiptSha256(receipt));
    expect(verifyReceipt(receipt, { publicKey: rawPub }).valid).toBe(true);
    expect(verifyReceipt(receipt, { expectedSha256: "0".repeat(64) }).reason).toBe("sha256_mismatch");
    ledger.clearReceipts();
    expect(ledger.size).toBe(0);
  });

  it("writes a JSONL receipt log from the ledger and from receiptLogPath", async () => {
    const path = await tmpFile();
    const { receipt } = makeSignedReceipt();
    const ledger = new ReceiptLedger({ receiptLogPath: path });
    ledger.record(receipt);
    expect(readReceiptLog(path).length).toBe(1);

    const clientPath = await tmpFile("client.jsonl");
    const { fetchImpl } = jsonFetch([
      { body: completion("a", receipt) },
      { body: completion("b", null) },
    ]);
    const client = new IdemcoreBraintrustClient({ apiKey: TEST_KEY, fetch: fetchImpl, receiptLogPath: clientPath });
    await client.chat("1");
    await client.chat("2");
    const lines = readReceiptLog(clientPath);
    expect(lines.length).toBe(2);
    expect((lines[0] as unknown as Record<string, unknown>).receipt_verified).toBe(true);
    expect((lines[1] as unknown as Record<string, unknown>).receipt_verified).toBe(false);
    expect(verifyReceipt((lines[0] as unknown as Record<string, unknown>).receipt).valid).toBe(true);
  });

  it("extracts receipts from headers", async () => {
    const { receipt } = makeSignedReceipt();
    const { fetchImpl } = jsonFetch([
      {
        body: completion("a"),
        headers: { "x-idemcore-receipt": Buffer.from(JSON.stringify(receipt)).toString("base64url") },
      },
    ]);
    const client = new IdemcoreBraintrustClient({ apiKey: TEST_KEY, fetch: fetchImpl });
    const r = await client.chat("q");
    expect(r.receiptVerified).toBe(true);
  });

  it("handles concurrent async calls safely", async () => {
    const receipts = Array.from({ length: 8 }, (_, i) => makeSignedReceipt({ request_id: "req_" + i }).receipt);
    let n = 0;
    const fetchImpl = async () => {
      const r = receipts[n++ % receipts.length]!;
      return new Response(JSON.stringify(completion("ok", r)), { status: 200 });
    };
    const bt = new FallbackBraintrustLogger();
    const client = new IdemcoreBraintrustClient({ apiKey: TEST_KEY, fetch: fetchImpl, braintrust: bt });
    const results = await Promise.all(Array.from({ length: 8 }, (_, i) => client.chat("q" + i)));
    expect(results.every((r) => r.receiptVerified)).toBe(true);
    expect(client.ledger.size).toBe(8);
    expect(bt.spans.length).toBe(8);
  });
});
