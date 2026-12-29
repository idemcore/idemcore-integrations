import { afterAll, afterEach, beforeAll, describe, expect, it } from "vitest";
import { generateKeyPairSync } from "node:crypto";
import { mkdtemp, rm } from "node:fs/promises";
import { readFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { context, trace, SpanStatusCode as ApiSpanStatusCode } from "@opentelemetry/api";
import { AsyncLocalStorageContextManager } from "@opentelemetry/context-async-hooks";
import {
  BasicTracerProvider,
  InMemorySpanExporter,
  SimpleSpanProcessor,
} from "@opentelemetry/sdk-trace-base";
import { SemanticConventions } from "@arizeai/openinference-semantic-conventions";

import {
  FallbackPhoenixSpan,
  FallbackPhoenixTracer,
  IdemcoreAPIError,
  IdemcoreConfigError,
  IdemcorePhoenixClient,
  IdemcoreReceiptError,
  InMemoryAnnotationStore,
  ReceiptLedger,
  SpanStatusCode,
  computeReceiptSha256,
  createIdemcorePhoenixClient,
  isErrorStatus,
  readReceiptLog,
  recordReceiptOnPhoenixSpan,
  redactedReceipt,
  verifyReceipt,
  IDEMCORE_MODELS,
  EVENT_RECEIPT_PAYLOAD,
  EVENT_RECEIPT_VERIFICATION_FAILED,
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
  const d = await mkdtemp(join(tmpdir(), "idemcore-phoenix-js-"));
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
    return new Response(next.raw ?? JSON.stringify(next.body ?? {}), {
      status: next.status ?? 200,
      headers: { "content-type": "application/json", ...(next.headers ?? {}) },
    });
  };
  return { calls, fetchImpl };
}

function eventsOf(span: unknown): Array<{ name: string; attributes?: Record<string, unknown> }> {
  return ((span as { events?: unknown[] }).events ?? []) as Array<{ name: string; attributes?: Record<string, unknown> }>;
}

function attrsOf(span: unknown): Record<string, unknown> {
  return ((span as { attributes?: Record<string, unknown> }).attributes ?? {}) as Record<string, unknown>;
}

function failedEvents(span: unknown) {
  return eventsOf(span).filter((e) => e.name === EVENT_RECEIPT_VERIFICATION_FAILED);
}

describe("package exports", () => {
  it("exports the factory as default", () => {
    expect(createDefault).toBe(createIdemcorePhoenixClient);
  });

  it("OpenInference attribute names match @arizeai/openinference-semantic-conventions", () => {
    const sc = SemanticConventions as unknown as Record<string, string>;
    expect(sc.OPENINFERENCE_SPAN_KIND).toBe("openinference.span.kind");
    expect(sc.LLM_PROVIDER).toBe("llm.provider");
    expect(sc.LLM_MODEL_NAME).toBe("llm.model_name");
    expect(sc.LLM_INVOCATION_PARAMETERS).toBe("llm.invocation_parameters");
    expect(sc.LLM_TOKEN_COUNT_PROMPT).toBe("llm.token_count.prompt");
    expect(sc.LLM_TOKEN_COUNT_COMPLETION).toBe("llm.token_count.completion");
    expect(sc.LLM_TOKEN_COUNT_TOTAL).toBe("llm.token_count.total");
    expect(sc.INPUT_VALUE).toBe("input.value");
    expect(sc.OUTPUT_VALUE).toBe("output.value");
  });
});

describe("IdemcorePhoenixClient happy path", () => {
  it("records OpenInference LLM and receipt attributes for a valid signed receipt", async () => {
    const { receipt } = makeSignedReceipt();
    const { calls, fetchImpl } = jsonFetch([{ body: completion("Hello", receipt) }]);
    const tracer = new FallbackPhoenixTracer();
    const client = new IdemcorePhoenixClient({ apiKey: TEST_KEY, fetch: fetchImpl, tracer });
    const result = await client.chat("Hi");

    expect(calls).toHaveLength(1);
    expect(calls[0]!.url).toBe("https://api.idemcore.net/v1/chat/completions");
    expect(calls[0]!.body.temperature).toBe(0);
    expect(calls[0]!.body.model).toBe("qwen3-30b-a3b-fp8");
    expect(result.content).toBe("Hello");
    expect(result.receiptVerified).toBe(true);
    expect(result.scoreValue).toBe(1.0);
    expect(result.receiptSha256).toBe(computeReceiptSha256(receipt));
    expect(client.ledger.size).toBe(1);

    expect(tracer.spans).toHaveLength(1);
    const span = tracer.spans[0]! as FallbackPhoenixSpan;
    expect(span.ended).toBe(true);
    expect(span.name).toBe("chat qwen3-30b-a3b-fp8");
    const a = attrsOf(span);
    expect(a["openinference.span.kind"]).toBe("LLM");
    expect(a["llm.provider"]).toBe("idemcore");
    expect(a["llm.system"]).toBe("idemcore");
    expect(a["llm.model_name"]).toBe("qwen3-30b-a3b-fp8");
    expect(JSON.parse(String(a["llm.invocation_parameters"]))).toEqual({ temperature: 0 });
    expect(a["llm.token_count.prompt"]).toBe(11);
    expect(a["llm.token_count.completion"]).toBe(7);
    expect(a["llm.token_count.total"]).toBe(18);
    expect(JSON.parse(String(a["input.value"]))).toEqual([{ role: "user", content: "Hi" }]);
    expect(a["output.value"]).toBe("Hello");
    expect(a["llm.input_messages.0.message.role"]).toBe("user");
    expect(a["llm.output_messages.0.message.content"]).toBe("Hello");
    expect(a["idemcore.receipt.present"]).toBe(true);
    expect(a["idemcore.receipt.sha256"]).toBe(computeReceiptSha256(receipt));
    expect(a["idemcore.receipt.verified"]).toBe(true);
    expect(a["idemcore.receipt.key_id"]).toBe(TEST_KEY_ID);
    expect(a["idemcore.receipt.reason"]).toBeUndefined();
    expect(a["idemcore_receipt_verified"]).toBe(1.0);
    expect(failedEvents(span)).toHaveLength(0);

    expect(tracer.annotations).toHaveLength(1);
    expect(tracer.annotations[0]!["annotation.name"]).toBe("idemcore_receipt_verified");
    expect(tracer.annotations[0]!["annotation.score"]).toBe(1.0);
    expect(tracer.annotations[0]!["annotation.label"]).toBe("verified");
    expect(result.annotation["annotation.score"]).toBe(1.0);
  });

  it("enforces temperature 0 even when callers pass another value", async () => {
    const { receipt } = makeSignedReceipt();
    const { calls, fetchImpl } = jsonFetch([{ body: completion("x", receipt) }]);
    const client = createIdemcorePhoenixClient({ apiKey: TEST_KEY, fetch: fetchImpl, temperature: 0.9 });
    await client.chat("Hi", { temperature: 0.7, extraBody: { temperature: 0.5, max_tokens: 16 } });
    expect(calls[0]!.body.temperature).toBe(0);
    expect(calls[0]!.body.max_tokens).toBe(16);
    expect(client.temperature).toBe(0);
    const span = (client.tracer as FallbackPhoenixTracer).spans[0]!;
    expect(JSON.parse(String(attrsOf(span)["llm.invocation_parameters"]))).toEqual({ max_tokens: 16, temperature: 0 });
  });

  it("supports all three hosted models and rejects unknown models", async () => {
    expect([...IDEMCORE_MODELS]).toEqual(["qwen3-30b-a3b-fp8", "qwen3-coder-30b-a3b-fp8", "qwen3-vl-30b-a3b-fp8"]);
    for (const model of IDEMCORE_MODELS) {
      const { receipt } = makeSignedReceipt({ model });
      const { calls, fetchImpl } = jsonFetch([{ body: completion("m", receipt, "id", model) }]);
      const tracer = new FallbackPhoenixTracer();
      const client = new IdemcorePhoenixClient({ apiKey: TEST_KEY, fetch: fetchImpl, tracer, model });
      const r = await client.chat([{ role: "user", content: "q" }]);
      expect(calls[0]!.body.model).toBe(model);
      expect(r.model).toBe(model);
      expect(attrsOf(tracer.spans[0]!)["llm.model_name"]).toBe(model);
    }
    expect(() => new IdemcorePhoenixClient({ apiKey: TEST_KEY, model: "other-model" })).toThrow(IdemcoreConfigError);
  });

  it("uses a custom base URL and reads the API key from IDEMCORE_API_KEY", async () => {
    const prev = process.env.IDEMCORE_API_KEY;
    process.env.IDEMCORE_API_KEY = TEST_KEY;
    try {
      const { receipt } = makeSignedReceipt();
      const { calls, fetchImpl } = jsonFetch([{ body: completion("x", receipt) }]);
      const client = new IdemcorePhoenixClient({ baseUrl: "https://example.test/v1/", fetch: fetchImpl });
      await client.chat("Hi");
      expect(calls[0]!.url).toBe("https://example.test/v1/chat/completions");
      const h = calls[0]!.init.headers as Record<string, string>;
      expect(h.authorization).toBe("Bearer " + TEST_KEY);
    } finally {
      if (prev === undefined) delete process.env.IDEMCORE_API_KEY;
      else process.env.IDEMCORE_API_KEY = prev;
    }
  });

  it("fails with IdemcoreConfigError when no API key is available", async () => {
    const prev = process.env.IDEMCORE_API_KEY;
    delete process.env.IDEMCORE_API_KEY;
    try {
      const { fetchImpl } = jsonFetch([{ body: completion("x") }]);
      const client = new IdemcorePhoenixClient({ fetch: fetchImpl });
      await expect(client.chat("Hi")).rejects.toBeInstanceOf(IdemcoreConfigError);
    } finally {
      if (prev !== undefined) process.env.IDEMCORE_API_KEY = prev;
    }
  });

  it("marks the span as error on HTTP errors", async () => {
    const { fetchImpl } = jsonFetch([{ status: 401, body: { error: { message: "unauthorized" } } }]);
    const tracer = new FallbackPhoenixTracer();
    const client = new IdemcorePhoenixClient({ apiKey: TEST_KEY, fetch: fetchImpl, tracer, maxRetries: 0 });
    await expect(client.chat("Hi")).rejects.toBeInstanceOf(IdemcoreAPIError);
    const span = tracer.spans[0]!;
    expect(span.ended).toBe(true);
    expect(isErrorStatus(span)).toBe(true);
    expect(attrsOf(span)["error.type"]).toBe("401");
  });

  it("can omit content attributes with recordContent false", async () => {
    const { receipt } = makeSignedReceipt();
    const { fetchImpl } = jsonFetch([{ body: completion("secret text", receipt) }]);
    const tracer = new FallbackPhoenixTracer();
    const client = new IdemcorePhoenixClient({ apiKey: TEST_KEY, fetch: fetchImpl, tracer, recordContent: false });
    await client.chat("private prompt");
    const a = attrsOf(tracer.spans[0]!);
    expect(a["input.value"]).toBeUndefined();
    expect(a["output.value"]).toBeUndefined();
    expect(a["openinference.span.kind"]).toBe("LLM");
  });
});

describe("receipt failures", () => {
  it("records a missing receipt with score 0.0 and a failure event", async () => {
    const { fetchImpl } = jsonFetch([{ body: completion("x") }]);
    const tracer = new FallbackPhoenixTracer();
    const client = new IdemcorePhoenixClient({ apiKey: TEST_KEY, fetch: fetchImpl, tracer });
    const r = await client.chat("Hi");
    expect(r.receiptVerified).toBe(false);
    expect(r.scoreValue).toBe(0.0);
    const span = tracer.spans[0]!;
    const a = attrsOf(span);
    expect(a["idemcore.receipt.present"]).toBe(false);
    expect(a["idemcore.receipt.verified"]).toBe(false);
    expect(a["idemcore.receipt.reason"]).toBe("missing_receipt");
    expect(a["idemcore_receipt_verified"]).toBe(0.0);
    expect(failedEvents(span)).toHaveLength(1);
    expect(isErrorStatus(span)).toBe(false);
    expect(tracer.annotations[0]!["annotation.score"]).toBe(0.0);
    expect(tracer.annotations[0]!["annotation.reason"]).toBe("missing_receipt");
  });

  it("detects a tampered receipt", async () => {
    const { receipt } = makeSignedReceipt();
    const tampered = { ...receipt, finish_reason: "changed" };
    const { fetchImpl } = jsonFetch([{ body: completion("x", tampered) }]);
    const tracer = new FallbackPhoenixTracer();
    const client = new IdemcorePhoenixClient({ apiKey: TEST_KEY, fetch: fetchImpl, tracer });
    const r = await client.chat("Hi");
    expect(r.receiptVerified).toBe(false);
    expect(["invalid_signature", "sha256_mismatch"]).toContain(r.verification.reason);
    expect(attrsOf(tracer.spans[0]!)["idemcore_receipt_verified"]).toBe(0.0);
    expect(failedEvents(tracer.spans[0]!)).toHaveLength(1);
  });

  it("records a malformed receipt", async () => {
    const { fetchImpl } = jsonFetch([{ body: completion("x", null) }]);
    const tracer = new FallbackPhoenixTracer();
    const client = new IdemcorePhoenixClient({ apiKey: TEST_KEY, fetch: fetchImpl, tracer });
    const r = await client.chat("Hi");
    expect(r.receiptVerified).toBe(false);
    expect(failedEvents(tracer.spans[0]!)).toHaveLength(1);
  });

  it("strictReceipts fails closed: records failure, sets error status, throws IdemcoreReceiptError", async () => {
    const { fetchImpl } = jsonFetch([{ body: completion("x") }]);
    const tracer = new FallbackPhoenixTracer();
    const client = new IdemcorePhoenixClient({ apiKey: TEST_KEY, fetch: fetchImpl, tracer, strictReceipts: true });
    let caught: unknown;
    try {
      await client.chat("Hi");
    } catch (e) {
      caught = e;
    }
    expect(caught).toBeInstanceOf(IdemcoreReceiptError);
    const err = caught as IdemcoreReceiptError;
    expect((err.result as { content: string }).content).toBe("x");
    const span = tracer.spans[0]!;
    expect(span.ended).toBe(true);
    expect(isErrorStatus(span)).toBe(true);
    expect(span.status.code).toBe(SpanStatusCode.ERROR);
    expect(attrsOf(span)["error.type"]).toBe("receipt_verification_failed");
    expect(attrsOf(span)["idemcore.receipt.reason"]).toBe("missing_receipt");
    expect(attrsOf(span)["idemcore_receipt_verified"]).toBe(0.0);
    expect(failedEvents(span)).toHaveLength(1);
    expect(tracer.annotations[0]!["annotation.score"]).toBe(0.0);
  });

  it("strictReceipts passes a valid receipt", async () => {
    const { receipt } = makeSignedReceipt();
    const { fetchImpl } = jsonFetch([{ body: completion("ok", receipt) }]);
    const client = new IdemcorePhoenixClient({ apiKey: TEST_KEY, fetch: fetchImpl, strictReceipts: true });
    const r = await client.chat("Hi");
    expect(r.receiptVerified).toBe(true);
  });

  it("verifies against an explicit public key", async () => {
    const { receipt, rawPub } = makeSignedReceipt();
    const other = { rawPub: generateKeyPairSync("ed25519").publicKey.export({ format: "der", type: "spki" }).subarray(-32) };
    const { fetchImpl } = jsonFetch([{ body: completion("x", receipt) }]);
    const ok = new IdemcorePhoenixClient({ apiKey: TEST_KEY, fetch: fetchImpl, publicKey: rawPub });
    expect((await ok.chat("Hi")).receiptVerified).toBe(true);
    const bad = new IdemcorePhoenixClient({ apiKey: TEST_KEY, fetch: fetchImpl, publicKey: other.rawPub });
    expect((await bad.chat("Hi")).receiptVerified).toBe(false);
  });
});

describe("annotations", () => {
  it("delivers annotations to an InMemoryAnnotationStore", async () => {
    const { receipt } = makeSignedReceipt();
    const { fetchImpl } = jsonFetch([{ body: completion("x", receipt) }]);
    const store = new InMemoryAnnotationStore();
    const client = new IdemcorePhoenixClient({ apiKey: TEST_KEY, fetch: fetchImpl, annotationSink: store });
    await client.chat("Hi");
    expect(store.length).toBe(1);
    expect(store.records[0]!["annotation.score"]).toBe(1.0);
    expect(store.records[0]!["idemcore.receipt.sha256"]).toBe(computeReceiptSha256(receipt));
    store.clear();
    expect(store.length).toBe(0);
  });

  it("delivers annotations to a callback, a list, and a duck-typed object", async () => {
    const { receipt } = makeSignedReceipt();
    const { fetchImpl } = jsonFetch([{ body: completion("x", receipt) }]);
    const cb: Array<Record<string, unknown>> = [];
    await new IdemcorePhoenixClient({ apiKey: TEST_KEY, fetch: fetchImpl, annotationSink: (a) => cb.push(a) }).chat("Hi");
    const list: Array<Record<string, unknown>> = [];
    await new IdemcorePhoenixClient({ apiKey: TEST_KEY, fetch: fetchImpl, annotationSink: list }).chat("Hi");
    const duck: Array<Record<string, unknown>> = [];
    await new IdemcorePhoenixClient({
      apiKey: TEST_KEY,
      fetch: fetchImpl,
      annotationSink: { log_evaluation: (a: Record<string, unknown>) => duck.push(a) },
    }).chat("Hi");
    expect(cb).toHaveLength(1);
    expect(list).toHaveLength(1);
    expect(duck).toHaveLength(1);
  });

  it("skips score and annotation when recordScore is false", async () => {
    const { receipt } = makeSignedReceipt();
    const { fetchImpl } = jsonFetch([{ body: completion("x", receipt) }]);
    const tracer = new FallbackPhoenixTracer();
    await new IdemcorePhoenixClient({ apiKey: TEST_KEY, fetch: fetchImpl, tracer, recordScore: false }).chat("Hi");
    expect(attrsOf(tracer.spans[0]!)["idemcore_receipt_verified"]).toBeUndefined();
    expect(tracer.annotations).toHaveLength(0);
  });
});

describe("redacted receipt payload event", () => {
  it("emits a redacted canonical receipt payload named receipts/<sha256>.json", async () => {
    const { receipt } = makeSignedReceipt({ api_key: "leak-value-123456", compute_node: "node-x", internal_backend: "b" });
    const { fetchImpl } = jsonFetch([{ body: completion("x", receipt) }]);
    const tracer = new FallbackPhoenixTracer();
    const client = new IdemcorePhoenixClient({ apiKey: TEST_KEY, fetch: fetchImpl, tracer, emitReceiptPayload: true });
    const r = await client.chat("Hi");
    const ev = eventsOf(tracer.spans[0]!).find((e) => e.name === EVENT_RECEIPT_PAYLOAD)!;
    expect(ev).toBeDefined();
    const digest = computeReceiptSha256(receipt);
    expect(ev.attributes!["idemcore.receipt.payload.name"]).toBe("receipts/" + digest + ".json");
    expect(r.record.receiptPayloadPath).toBe("receipts/" + digest + ".json");
    const payload = JSON.parse(String(ev.attributes!["idemcore.receipt.payload"])) as Record<string, unknown>;
    expect(payload.signature).toBeUndefined();
    expect(payload.public_key).toBeUndefined();
    expect(payload.api_key).toBeUndefined();
    expect(payload.compute_node).toBeUndefined();
    expect(payload.internal_backend).toBeUndefined();
    expect(payload.key_id).toBe(TEST_KEY_ID);
    const text = JSON.stringify(ev);
    expect(text).not.toContain(String(receipt.signature));
    expect(text).not.toContain("A6EHv_POEL4dcN0Y50vAmWfk1jCbpQ1fHdyGZBJVMbg");
  });

  it("does not emit the payload event by default", async () => {
    const { receipt } = makeSignedReceipt();
    const { fetchImpl } = jsonFetch([{ body: completion("x", receipt) }]);
    const tracer = new FallbackPhoenixTracer();
    await new IdemcorePhoenixClient({ apiKey: TEST_KEY, fetch: fetchImpl, tracer }).chat("Hi");
    expect(eventsOf(tracer.spans[0]!).some((e) => e.name === EVENT_RECEIPT_PAYLOAD)).toBe(false);
  });

  it("redactedReceipt strips signature and embedded public key", () => {
    const { receipt } = makeSignedReceipt();
    const red = redactedReceipt(receipt);
    expect(red.signature).toBeUndefined();
    expect(red.public_key).toBeUndefined();
    expect(red.request_id).toBe("req_001");
  });
});

describe("recordReceiptOnPhoenixSpan helper", () => {
  it("records request, response, and receipt data on an existing span", () => {
    const { receipt } = makeSignedReceipt();
    const span = new FallbackPhoenixSpan("manual");
    const store = new InMemoryAnnotationStore();
    const rec = recordReceiptOnPhoenixSpan(span, receipt, {
      request: { model: "qwen3-vl-30b-a3b-fp8", messages: [{ role: "user", content: "q" }], temperature: 0 },
      response: completion("a", receipt, "id", "qwen3-vl-30b-a3b-fp8"),
      annotationSink: store,
    });
    expect(rec.valid).toBe(true);
    expect(rec.score).toBe(1.0);
    expect(rec.annotationDelivered).toBe(true);
    expect(store.length).toBe(1);
    expect(attrsOf(span)["llm.model_name"]).toBe("qwen3-vl-30b-a3b-fp8");
    expect(attrsOf(span)["idemcore.receipt.verified"]).toBe(true);
  });

  it("works without a span and returns the verification result", () => {
    const { receipt } = makeSignedReceipt();
    const rec = recordReceiptOnPhoenixSpan(null, receipt);
    expect(rec.valid).toBe(true);
    expect(rec.span).toBeNull();
  });

  it("strict mode throws after recording on the span", () => {
    const span = new FallbackPhoenixSpan("manual");
    expect(() => recordReceiptOnPhoenixSpan(span, null, { strict: true })).toThrow(IdemcoreReceiptError);
    expect(isErrorStatus(span)).toBe(true);
    expect(failedEvents(span)).toHaveLength(1);
  });

  it("tolerates a span whose methods throw", () => {
    const bad = {
      setAttribute() {
        throw new Error("nope");
      },
      addEvent() {
        throw new Error("nope");
      },
      setStatus() {
        throw new Error("nope");
      },
      end() {},
    };
    const { receipt } = makeSignedReceipt();
    expect(recordReceiptOnPhoenixSpan(bad as never, receipt).valid).toBe(true);
  });
});

describe("ledger, JSONL log, and offline verification", () => {
  it("writes receipts to the JSONL receipt log and verifies offline", async () => {
    const path = await tmpFile();
    const { receipt } = makeSignedReceipt();
    const { fetchImpl } = jsonFetch([{ body: completion("x", receipt) }]);
    const client = new IdemcorePhoenixClient({ apiKey: TEST_KEY, fetch: fetchImpl, receiptLogPath: path });
    await client.chat("Hi");
    await client.chat("Hi again");
    expect(client.ledger.size).toBe(2);
    const lines = readReceiptLog(path);
    expect(lines).toHaveLength(2);
    expect((lines[0] as unknown as Record<string, unknown>).receipt_sha256).toBe(computeReceiptSha256(receipt));
    const v = verifyReceipt(lines[0]!.receipt, { expectedSha256: String((lines[0] as unknown as Record<string, unknown>).receipt_sha256) });
    expect(v.valid).toBe(true);
    expect(readFileSync(path, "utf8").trim().split("\n")).toHaveLength(2);
    expect(client.lastReceipt).toEqual(receipt);
  });

  it("supports a shared ReceiptLedger", async () => {
    const ledger = new ReceiptLedger();
    const { receipt } = makeSignedReceipt();
    const { fetchImpl } = jsonFetch([{ body: completion("x", receipt) }]);
    const a = new IdemcorePhoenixClient({ apiKey: TEST_KEY, fetch: fetchImpl, receiptLedger: ledger });
    const b = new IdemcorePhoenixClient({ apiKey: TEST_KEY, fetch: fetchImpl, receiptLedger: ledger });
    await Promise.all([a.chat("1"), b.chat("2"), a.chat("3")]);
    expect(ledger.size).toBe(3);
  });

  it("verifyReceipt rejects a wrong digest", () => {
    const { receipt } = makeSignedReceipt();
    const v = verifyReceipt(receipt, { expectedSha256: "0".repeat(64) });
    expect(v.valid).toBe(false);
    expect(v.reason).toBe("sha256_mismatch");
  });
});

describe("no secret leakage", () => {
  it("never writes API keys, authorization headers, signatures, public keys, or compute fields to spans, events, or annotations", async () => {
    const leakKey = "ick_" + "Q".repeat(24);
    const { receipt } = makeSignedReceipt({
      api_key: leakKey,
      public_key: "A6EHv_POEL4dcN0Y50vAmWfk1jCbpQ1fHdyGZBJVMbg",
      authorization: "Bearer " + leakKey,
      compute_backend: "internal-compute-xyz",
      internal_note: "internal-note-xyz",
    });
    const { fetchImpl } = jsonFetch([{ body: completion("answer", receipt) }]);
    const tracer = new FallbackPhoenixTracer();
    const store = new InMemoryAnnotationStore();
    const client = new IdemcorePhoenixClient({
      apiKey: leakKey,
      fetch: fetchImpl,
      tracer,
      annotationSink: store,
      emitReceiptPayload: true,
    });
    const r = await client.chat("Hi");
    expect(r.receiptVerified).toBe(false);

    const { fetchImpl: f2 } = jsonFetch([{ body: completion("answer") }]);
    const tracer2 = new FallbackPhoenixTracer();
    const strict = new IdemcorePhoenixClient({
      apiKey: leakKey,
      fetch: f2,
      tracer: tracer2,
      strictReceipts: true,
      emitReceiptPayload: true,
    });
    await expect(strict.chat("Hi")).rejects.toBeInstanceOf(IdemcoreReceiptError);

    const dump = JSON.stringify({
      spans: tracer.spans.map((s) => ({ a: s.attributes, e: s.events, st: s.status })),
      spans2: tracer2.spans.map((s) => ({ a: s.attributes, e: s.events, st: s.status })),
      tracerAnnotations: tracer.annotations,
      tracer2Annotations: tracer2.annotations,
      store: store.records,
      annotation: r.annotation,
      record: { ...r.record, span: null },
    });
    for (const secret of [
      leakKey,
      "Bearer ",
      String(receipt.signature),
      "A6EHv_POEL4dcN0Y50vAmWfk1jCbpQ1fHdyGZBJVMbg",
      "internal-compute-xyz",
      "internal-note-xyz",
    ]) {
      expect(dump).not.toContain(secret);
    }
  });
});

describe("OpenTelemetry compatibility", () => {
  const contextManager = new AsyncLocalStorageContextManager();
  beforeAll(() => {
    contextManager.enable();
    context.setGlobalContextManager(contextManager);
  });
  afterAll(() => {
    context.disable();
    contextManager.disable();
  });

  function realProvider() {
    const exporter = new InMemorySpanExporter();
    const provider = new BasicTracerProvider({ spanProcessors: [new SimpleSpanProcessor(exporter)] });
    return { exporter, provider };
  }

  it("works with a real @opentelemetry/api tracer from sdk-trace-base", async () => {
    const { exporter, provider } = realProvider();
    const { receipt } = makeSignedReceipt();
    const { fetchImpl } = jsonFetch([{ body: completion("real", receipt) }]);
    const store = new InMemoryAnnotationStore();
    const client = new IdemcorePhoenixClient({
      apiKey: TEST_KEY,
      fetch: fetchImpl,
      tracer: provider.getTracer("test"),
      annotationSink: store,
    });
    const result = await client.chat("Hi");
    expect(result.content).toBe("real");
    const spans = exporter.getFinishedSpans();
    expect(spans).toHaveLength(1);
    expect(spans[0]!.name).toBe("chat qwen3-30b-a3b-fp8");
    expect(spans[0]!.attributes["openinference.span.kind"]).toBe("LLM");
    expect(spans[0]!.attributes["llm.provider"]).toBe("idemcore");
    expect(spans[0]!.attributes["llm.token_count.total"]).toBe(18);
    expect(spans[0]!.attributes["idemcore.receipt.sha256"]).toBe(computeReceiptSha256(receipt));
    expect(spans[0]!.attributes["idemcore.receipt.key_id"]).toBe(TEST_KEY_ID);
    expect(spans[0]!.attributes["idemcore_receipt_verified"]).toBe(1.0);
    expect(store.records[0]!["context.span_id"]).toBe(spans[0]!.spanContext().spanId);
    await provider.shutdown();
  });

  it("accepts a tracer provider", async () => {
    const { exporter, provider } = realProvider();
    const { receipt } = makeSignedReceipt();
    const { fetchImpl } = jsonFetch([{ body: completion("p", receipt) }]);
    const client = new IdemcorePhoenixClient({ apiKey: TEST_KEY, fetch: fetchImpl, tracerProvider: provider });
    await client.chat("Hi");
    expect(exporter.getFinishedSpans()).toHaveLength(1);
    await provider.shutdown();
  });

  it("makes the client span active and nests it under a parent span", async () => {
    const { exporter, provider } = realProvider();
    const tracer = provider.getTracer("test");
    const { receipt } = makeSignedReceipt();
    const { fetchImpl } = jsonFetch([{ body: completion("x", receipt) }]);
    let activeDuringCall: unknown;
    await tracer.startActiveSpan("parent", async (parent) => {
      const probe = new IdemcorePhoenixClient({
        apiKey: TEST_KEY,
        tracer,
        fetch: async (u, i) => {
          activeDuringCall = trace.getSpan(context.active())?.spanContext().spanId;
          return fetchImpl(u, i);
        },
      });
      const res = await probe.chat("Hi");
      expect((res.span as unknown as { spanContext(): { spanId: string } }).spanContext().spanId).toBe(activeDuringCall);
      parent.end();
    });
    const spans = exporter.getFinishedSpans();
    const child = spans.find((s) => s.name.startsWith("chat "))!;
    const parent = spans.find((s) => s.name === "parent")!;
    expect(child).toBeDefined();
    expect(child.parentSpanContext?.spanId ?? (child as unknown as { parentSpanId?: string }).parentSpanId).toBe(
      parent.spanContext().spanId,
    );
    await provider.shutdown();
  });

  it("records failure events and error status on real spans in strict mode", async () => {
    const { exporter, provider } = realProvider();
    const { fetchImpl } = jsonFetch([{ body: completion("x") }]);
    const client = new IdemcorePhoenixClient({
      apiKey: TEST_KEY,
      fetch: fetchImpl,
      tracer: provider.getTracer("test"),
      strictReceipts: true,
      emitReceiptPayload: true,
    });
    await expect(client.chat("Hi")).rejects.toBeInstanceOf(IdemcoreReceiptError);
    const [span] = exporter.getFinishedSpans();
    expect(span).toBeDefined();
    expect(span!.status.code).toBe(ApiSpanStatusCode.ERROR);
    expect(span!.events.map((e) => e.name)).toContain(EVENT_RECEIPT_VERIFICATION_FAILED);
    expect(span!.attributes["idemcore.receipt.present"]).toBe(false);
    expect(span!.attributes["idemcore_receipt_verified"]).toBe(0.0);
    await provider.shutdown();
  });

  it("supports a tracer that has startSpan without startActiveSpan", async () => {
    const spans: FallbackPhoenixSpan[] = [];
    const minimal = {
      startSpan(name: string) {
        const s = new FallbackPhoenixSpan(name);
        spans.push(s);
        return s;
      },
    };
    const { receipt } = makeSignedReceipt();
    const { fetchImpl } = jsonFetch([{ body: completion("x", receipt) }]);
    const client = new IdemcorePhoenixClient({ apiKey: TEST_KEY, fetch: fetchImpl, tracer: minimal });
    await client.chat("Hi");
    expect(spans).toHaveLength(1);
    expect(spans[0]!.ended).toBe(true);
    expect(attrsOf(spans[0]!)["idemcore.receipt.verified"]).toBe(true);
  });
});
