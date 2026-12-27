import { afterAll, afterEach, beforeAll, describe, expect, it } from "vitest";
import { generateKeyPairSync, sign as cryptoSign } from "node:crypto";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { context, trace, SpanStatusCode as ApiSpanStatusCode } from "@opentelemetry/api";
import { AsyncLocalStorageContextManager } from "@opentelemetry/context-async-hooks";
import {
  BasicTracerProvider,
  InMemorySpanExporter,
  SimpleSpanProcessor,
} from "@opentelemetry/sdk-trace-base";

import {
  FallbackSpan,
  FallbackTracer,
  IdemcoreAPIError,
  IdemcoreConfigError,
  IdemcoreReceiptError,
  IdemcoreTracedClient,
  ReceiptLedger,
  SpanStatusCode,
  canonicalReceiptBytes,
  computeReceiptSha256,
  createIdemcoreTracedClient,
  instrumentChatFunction,
  instrumentIdemcore,
  isErrorStatus,
  readReceiptLog,
  recordReceiptOnSpan,
  verifyReceipt,
  IDEMCORE_MODELS,
  EVENT_RECEIPT_VERIFICATION_FAILED,
} from "../src/index.js";
import createDefault from "../src/index.js";

const TEST_KEY = "test-key-placeholder-value";
type Call = { url: string; init: RequestInit; body: Record<string, any> };
const tmpDirs: string[] = [];

afterEach(async () => {
  while (tmpDirs.length) await rm(tmpDirs.pop()!, { recursive: true, force: true });
});

async function tmpFile(name = "receipts.jsonl") {
  const d = await mkdtemp(join(tmpdir(), "idemcore-otel-js-"));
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
    expect(createDefault).toBe(createIdemcoreTracedClient);
  });
});

describe("IdemcoreTracedClient happy path", () => {
  it("records GenAI and receipt attributes for a valid signed receipt", async () => {
    const { receipt } = makeSignedReceipt();
    const { calls, fetchImpl } = jsonFetch([{ body: completion("Hello", receipt) }]);
    const tracer = new FallbackTracer();
    const client = new IdemcoreTracedClient({ apiKey: TEST_KEY, fetch: fetchImpl, tracer });
    const result = await client.chat("Hi");

    expect(calls).toHaveLength(1);
    expect(calls[0]!.url).toBe("https://api.idemcore.net/v1/chat/completions");
    expect(result.content).toBe("Hello");
    expect(result.receiptVerified).toBe(true);
    expect(result.receiptSha256).toBe(computeReceiptSha256(receipt));
    expect(client.ledger.size).toBe(1);

    expect(tracer.spans).toHaveLength(1);
    const span = tracer.spans[0]! as FallbackSpan;
    expect(span.name).toBe("chat qwen3-30b-a3b-fp8");
    expect(span.ended).toBe(true);
    const a = span.attributes;
    expect(a["gen_ai.system"]).toBe("idemcore");
    expect(a["gen_ai.operation.name"]).toBe("chat");
    expect(a["gen_ai.request.model"]).toBe("qwen3-30b-a3b-fp8");
    expect(a["gen_ai.request.temperature"]).toBe(0);
    expect(a["gen_ai.response.id"]).toBe("chatcmpl-1");
    expect(a["gen_ai.response.model"]).toBe("qwen3-30b-a3b-fp8");
    expect(a["gen_ai.response.finish_reasons"]).toEqual(["stop"]);
    expect(a["gen_ai.usage.input_tokens"]).toBe(11);
    expect(a["gen_ai.usage.output_tokens"]).toBe(7);
    expect(a["server.address"]).toBe("api.idemcore.net");
    expect(a["idemcore.receipt.present"]).toBe(true);
    expect(a["idemcore.receipt.sha256"]).toBe(computeReceiptSha256(receipt));
    expect(a["idemcore.receipt.verified"]).toBe(true);
    expect(a["idemcore.receipt.key_id"]).toBe("ed25519-test-key");
    expect(failedEvents(span)).toHaveLength(0);
    expect(isErrorStatus(span)).toBe(false);
  });

  it("enforces temperature 0 regardless of the requested temperature", async () => {
    const { receipt } = makeSignedReceipt();
    const { calls, fetchImpl } = jsonFetch([{ body: completion("x", receipt) }]);
    const client = createIdemcoreTracedClient({
      apiKey: TEST_KEY,
      fetch: fetchImpl,
      temperature: 0.9,
      extraBody: { temperature: 1.5, top_p: 0.5 },
    });
    await client.chat("Hi", { temperature: 0.7, extraBody: { temperature: 2 } });
    expect(calls[0]!.body.temperature).toBe(0);
    expect(calls[0]!.body.top_p).toBe(0.5);
    expect(calls[0]!.body.stream).toBe(false);
    expect(client.temperature).toBe(0);
  });

  it("supports all three hosted models", async () => {
    for (const model of IDEMCORE_MODELS) {
      const { receipt } = makeSignedReceipt({ model });
      const { calls, fetchImpl } = jsonFetch([{ body: completion("x", receipt, "id-" + model, model) }]);
      const tracer = new FallbackTracer();
      const client = new IdemcoreTracedClient({ apiKey: TEST_KEY, fetch: fetchImpl, tracer, model });
      const result = await client.chat([{ role: "user", content: "Hi" }]);
      expect(calls[0]!.body.model).toBe(model);
      expect(result.receiptVerified).toBe(true);
      expect(attrsOf(tracer.spans[0])["gen_ai.request.model"]).toBe(model);
    }
    expect(IDEMCORE_MODELS).toEqual(["qwen3-30b-a3b-fp8", "qwen3-coder-30b-a3b-fp8", "qwen3-vl-30b-a3b-fp8"]);
  });

  it("rejects unknown models unless allowUnknownModel is set", async () => {
    const { fetchImpl } = jsonFetch([{ body: completion("x") }]);
    expect(() => new IdemcoreTracedClient({ apiKey: TEST_KEY, fetch: fetchImpl, model: "other-model" })).toThrow(
      IdemcoreConfigError,
    );
    const client = new IdemcoreTracedClient({ apiKey: TEST_KEY, fetch: fetchImpl });
    await expect(client.chat("Hi", { model: "unknown" })).rejects.toBeInstanceOf(IdemcoreConfigError);
    const relaxed = new IdemcoreTracedClient({ apiKey: TEST_KEY, fetch: fetchImpl, allowUnknownModel: true, model: "custom" });
    expect((await relaxed.chat("Hi")).content).toBe("x");
  });

  it("reads the API key from IDEMCORE_API_KEY and honours baseUrl", async () => {
    const prev = process.env.IDEMCORE_API_KEY;
    process.env.IDEMCORE_API_KEY = TEST_KEY;
    try {
      const { receipt } = makeSignedReceipt();
      const { calls, fetchImpl } = jsonFetch([{ body: completion("x", receipt) }]);
      const client = new IdemcoreTracedClient({ fetch: fetchImpl, baseUrl: "https://example.test/v1/" });
      await client.chat("Hi");
      expect(calls[0]!.url).toBe("https://example.test/v1/chat/completions");
      const h = calls[0]!.init.headers as Record<string, string>;
      expect(h.authorization).toBe("Bearer " + TEST_KEY);
    } finally {
      if (prev === undefined) delete process.env.IDEMCORE_API_KEY;
      else process.env.IDEMCORE_API_KEY = prev;
    }
  });

  it("fails without an API key", async () => {
    const prev = process.env.IDEMCORE_API_KEY;
    delete process.env.IDEMCORE_API_KEY;
    try {
      const { fetchImpl } = jsonFetch([{ body: completion("x") }]);
      const client = new IdemcoreTracedClient({ fetch: fetchImpl });
      await expect(client.chat("Hi")).rejects.toBeInstanceOf(IdemcoreConfigError);
    } finally {
      if (prev !== undefined) process.env.IDEMCORE_API_KEY = prev;
    }
  });

  it("marks the span as error on HTTP errors", async () => {
    const { fetchImpl } = jsonFetch([{ status: 401, body: { error: { message: "bad key" } } }]);
    const tracer = new FallbackTracer();
    const client = new IdemcoreTracedClient({ apiKey: TEST_KEY, fetch: fetchImpl, tracer, maxRetries: 0 });
    await expect(client.chat("Hi")).rejects.toBeInstanceOf(IdemcoreAPIError);
    const span = tracer.spans[0]!;
    expect(span.ended).toBe(true);
    expect(isErrorStatus(span)).toBe(true);
    expect(span.attributes["error.type"]).toBe("401");
  });

  it("retries transient HTTP errors", async () => {
    const { receipt } = makeSignedReceipt();
    const { calls, fetchImpl } = jsonFetch([
      { status: 503, body: {} },
      { body: completion("ok", receipt) },
    ]);
    const client = new IdemcoreTracedClient({ apiKey: TEST_KEY, fetch: fetchImpl });
    const result = await client.chat("Hi");
    expect(result.content).toBe("ok");
    expect(calls).toHaveLength(2);
  });

  it("extracts receipts from response headers", async () => {
    const { receipt } = makeSignedReceipt();
    const { fetchImpl } = jsonFetch([
      {
        body: completion("x"),
        headers: { "x-idemcore-receipt": Buffer.from(JSON.stringify(receipt)).toString("base64url") },
      },
    ]);
    const tracer = new FallbackTracer();
    const client = new IdemcoreTracedClient({ apiKey: TEST_KEY, fetch: fetchImpl, tracer });
    const result = await client.chat("Hi");
    expect(result.receiptVerified).toBe(true);
    expect(attrsOf(tracer.spans[0])["idemcore.receipt.present"]).toBe(true);
  });
});

describe("receipt failures", () => {
  const cases: Array<[string, () => Record<string, unknown> | undefined | null]> = [
    ["missing", () => undefined],
    ["malformed", () => null],
    [
      "tampered",
      () => {
        const { receipt } = makeSignedReceipt();
        return { ...receipt, output_preview: "changed" };
      },
    ],
    [
      "bad signature encoding",
      () => {
        const { receipt } = makeSignedReceipt();
        return { ...receipt, signature: "zz" };
      },
    ],
  ];

  for (const [name, make] of cases) {
    it(`${name} receipt emits verification_failed without throwing in non-strict mode`, async () => {
      const r = make();
      const { fetchImpl } = jsonFetch([{ body: completion("x", r as Record<string, unknown> | undefined) }]);
      const tracer = new FallbackTracer();
      const client = new IdemcoreTracedClient({ apiKey: TEST_KEY, fetch: fetchImpl, tracer });
      const result = await client.chat("Hi");
      expect(result.receiptVerified).toBe(false);
      const span = tracer.spans[0]!;
      expect(attrsOf(span)["idemcore.receipt.verified"]).toBe(false);
      expect(failedEvents(span)).toHaveLength(1);
      expect(failedEvents(span)[0]!.attributes?.["idemcore.receipt.reason"]).toBe(result.verification.reason);
      expect(isErrorStatus(span)).toBe(false);
      if (name === "missing") expect(attrsOf(span)["idemcore.receipt.present"]).toBe(false);
    });

    it(`${name} receipt fails closed with strictReceipts`, async () => {
      const r = make();
      const { fetchImpl } = jsonFetch([{ body: completion("x", r as Record<string, unknown> | undefined) }]);
      const tracer = new FallbackTracer();
      const client = new IdemcoreTracedClient({ apiKey: TEST_KEY, fetch: fetchImpl, tracer, strictReceipts: true });
      let caught: unknown;
      try {
        await client.chat("Hi");
      } catch (err) {
        caught = err;
      }
      expect(caught).toBeInstanceOf(IdemcoreReceiptError);
      expect((caught as IdemcoreReceiptError).result?.content).toBe("x");
      const span = tracer.spans[0]!;
      expect(failedEvents(span)).toHaveLength(1);
      expect(isErrorStatus(span)).toBe(true);
      expect(attrsOf(span)["error.type"]).toBe("receipt_verification_failed");
      expect(span.ended).toBe(true);
    });
  }

  it("rejects a receipt signed by a different key when a public key is pinned", async () => {
    const { receipt } = makeSignedReceipt();
    const other = generateKeyPairSync("ed25519").publicKey;
    const { fetchImpl } = jsonFetch([{ body: completion("x", receipt) }]);
    const tracer = new FallbackTracer();
    const client = new IdemcoreTracedClient({
      apiKey: TEST_KEY,
      fetch: fetchImpl,
      tracer,
      publicKey: other,
      strictReceipts: true,
    });
    await expect(client.chat("Hi")).rejects.toBeInstanceOf(IdemcoreReceiptError);
    expect(failedEvents(tracer.spans[0])[0]!.attributes?.["idemcore.receipt.reason"]).toBe("invalid_signature");
  });

  it("detects a sha256 mismatch reported by the server", async () => {
    const { receipt } = makeSignedReceipt();
    const body = completion("x", receipt) as Record<string, unknown>;
    body.receipt_sha256 = "0".repeat(64);
    const { fetchImpl } = jsonFetch([{ body }]);
    const tracer = new FallbackTracer();
    const client = new IdemcoreTracedClient({ apiKey: TEST_KEY, fetch: fetchImpl, tracer });
    const result = await client.chat("Hi");
    expect(result.verification.reason).toBe("sha256_mismatch");
    expect(failedEvents(tracer.spans[0])).toHaveLength(1);
  });
});

describe("instrumentIdemcore and recordReceiptOnSpan", () => {
  it("creates a client from options", async () => {
    const { receipt } = makeSignedReceipt();
    const { fetchImpl } = jsonFetch([{ body: completion("x", receipt) }]);
    const client = instrumentIdemcore({ apiKey: TEST_KEY, fetch: fetchImpl });
    expect(client).toBeInstanceOf(IdemcoreTracedClient);
    expect(client.tracer).toBeInstanceOf(FallbackTracer);
    expect((await client.chat("Hi")).receiptVerified).toBe(true);
  });

  it("rebinds an existing client to a tracer provider", async () => {
    const exporter = new InMemorySpanExporter();
    const provider = new BasicTracerProvider({ spanProcessors: [new SimpleSpanProcessor(exporter)] });
    const { receipt } = makeSignedReceipt();
    const { fetchImpl } = jsonFetch([{ body: completion("x", receipt) }]);
    const base = new IdemcoreTracedClient({ apiKey: TEST_KEY, fetch: fetchImpl });
    const client = instrumentIdemcore(base, { tracerProvider: provider });
    expect(client).toBe(base);
    await client.chat("Hi");
    const spans = exporter.getFinishedSpans();
    expect(spans).toHaveLength(1);
    expect(spans[0]!.attributes["idemcore.receipt.verified"]).toBe(true);
  });

  it("wraps an arbitrary chat function", async () => {
    const { receipt } = makeSignedReceipt();
    const tracer = new FallbackTracer();
    let seen: unknown;
    const wrapped = instrumentIdemcore(
      async (_m, opts) => {
        seen = opts?.temperature;
        return completion("wrapped", receipt);
      },
      { tracer },
    );
    const out = await wrapped("Hi");
    expect(seen).toBe(0);
    expect(out.content).toBe("wrapped");
    expect(out.receiptVerified).toBe(true);
    expect(attrsOf(tracer.spans[0])["gen_ai.response.id"]).toBe("chatcmpl-1");
  });

  it("wrapped function honours strictReceipts", async () => {
    const wrapped = instrumentChatFunction(async () => completion("no receipt"), { strictReceipts: true });
    await expect(wrapped("Hi")).rejects.toBeInstanceOf(IdemcoreReceiptError);
  });

  it("recordReceiptOnSpan works on a standalone span", () => {
    const { receipt } = makeSignedReceipt();
    const span = new FallbackSpan("manual");
    const v = recordReceiptOnSpan(span, receipt);
    expect(v.valid).toBe(true);
    expect(span.attributes["idemcore.receipt.present"]).toBe(true);
    expect(span.attributes["idemcore.receipt.sha256"]).toBe(computeReceiptSha256(receipt));

    const bad = new FallbackSpan("manual-bad");
    recordReceiptOnSpan(bad, null, { strict: true });
    expect(bad.attributes["idemcore.receipt.present"]).toBe(false);
    expect(failedEvents(bad)).toHaveLength(1);
    expect(isErrorStatus(bad)).toBe(true);

    const unverified = new FallbackSpan("manual-noverify");
    recordReceiptOnSpan(unverified, receipt, { verify: false });
    expect(unverified.attributes["idemcore.receipt.verified"]).toBeUndefined();
    expect(failedEvents(unverified)).toHaveLength(0);

    expect(recordReceiptOnSpan(null, receipt).valid).toBe(true);
  });
});

describe("no secret leakage on spans", () => {
  it("never records API keys, auth headers, signatures, public keys or internal compute fields", async () => {
    const { receipt } = makeSignedReceipt({
      internal_compute: "INTERNAL-COMPUTE-VALUE",
      compute_node: "node-internal-xyz",
    });
    const tampered = { ...receipt, output_preview: "changed" };
    const scenarios: Array<{ body: unknown; strict: boolean; status?: number }> = [
      { body: completion("x", receipt), strict: false },
      { body: completion("x", tampered), strict: false },
      { body: completion("x", tampered), strict: true },
      { body: completion("x"), strict: true },
      { body: { error: { message: "unauthorized" } }, strict: false, status: 401 },
    ];
    for (const s of scenarios) {
      const { fetchImpl } = jsonFetch([{ body: s.body, ...(s.status ? { status: s.status } : {}) }]);
      const tracer = new FallbackTracer();
      const client = new IdemcoreTracedClient({
        apiKey: TEST_KEY,
        fetch: fetchImpl,
        tracer,
        strictReceipts: s.strict,
        maxRetries: 0,
        headers: { "x-extra-secret": "EXTRA-HEADER-SECRET" },
      });
      try {
        await client.chat("Hi");
      } catch {
        // expected for strict / HTTP error scenarios
      }
      const manual = new FallbackSpan("manual");
      recordReceiptOnSpan(manual, tampered);
      const dump = JSON.stringify([
        tracer.spans.map((sp) => ({ name: sp.name, attributes: sp.attributes, events: sp.events, status: sp.status })),
        { attributes: manual.attributes, events: manual.events },
      ]);
      for (const secret of [
        TEST_KEY,
        "Bearer",
        "authorization",
        "EXTRA-HEADER-SECRET",
        String(receipt.signature),
        String(receipt.public_key),
        "INTERNAL-COMPUTE-VALUE",
        "node-internal-xyz",
      ]) {
        expect(dump).not.toContain(secret);
      }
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
    const client = new IdemcoreTracedClient({ apiKey: TEST_KEY, fetch: fetchImpl, tracer: provider.getTracer("test") });
    const result = await client.chat("Hi");
    expect(result.content).toBe("real");
    const spans = exporter.getFinishedSpans();
    expect(spans).toHaveLength(1);
    expect(spans[0]!.name).toBe("chat qwen3-30b-a3b-fp8");
    expect(spans[0]!.attributes["gen_ai.system"]).toBe("idemcore");
    expect(spans[0]!.attributes["gen_ai.request.temperature"]).toBe(0);
    expect(spans[0]!.attributes["gen_ai.usage.output_tokens"]).toBe(7);
    expect(spans[0]!.attributes["idemcore.receipt.sha256"]).toBe(computeReceiptSha256(receipt));
    expect(spans[0]!.attributes["idemcore.receipt.key_id"]).toBe("ed25519-test-key");
  });

  it("makes the client span active and nests it under a parent span (startActiveSpan pattern)", async () => {
    const { exporter, provider } = realProvider();
    const tracer = provider.getTracer("test");
    const { receipt } = makeSignedReceipt();
    const { fetchImpl } = jsonFetch([{ body: completion("x", receipt) }]);
    const client = new IdemcoreTracedClient({ apiKey: TEST_KEY, fetch: fetchImpl, tracer });
    let activeDuringCall: unknown;
    await tracer.startActiveSpan("parent", async (parent) => {
      const parentId = parent.spanContext().spanId;
      const origFetch = fetchImpl;
      const probe = new IdemcoreTracedClient({
        apiKey: TEST_KEY,
        tracer,
        fetch: async (u, i) => {
          activeDuringCall = trace.getSpan(context.active())?.spanContext().spanId;
          return origFetch(u, i);
        },
      });
      const res = await probe.chat("Hi");
      expect((res.span as unknown as { spanContext(): { spanId: string } }).spanContext().spanId).toBe(activeDuringCall);
      expect(activeDuringCall).not.toBe(parentId);
      parent.end();
    });
    const spans = exporter.getFinishedSpans();
    const child = spans.find((s) => s.name.startsWith("chat "))!;
    const parent = spans.find((s) => s.name === "parent")!;
    expect(child.parentSpanContext?.spanId ?? (child as unknown as { parentSpanId?: string }).parentSpanId).toBe(
      parent.spanContext().spanId,
    );
  });

  it("records failure events and error status on real spans in strict mode", async () => {
    const { exporter, provider } = realProvider();
    const { fetchImpl } = jsonFetch([{ body: completion("x") }]);
    const client = new IdemcoreTracedClient({
      apiKey: TEST_KEY,
      fetch: fetchImpl,
      tracer: provider.getTracer("test"),
      strictReceipts: true,
    });
    await expect(client.chat("Hi")).rejects.toBeInstanceOf(IdemcoreReceiptError);
    const [span] = exporter.getFinishedSpans();
    expect(span!.status.code).toBe(ApiSpanStatusCode.ERROR);
    expect(span!.events.map((e) => e.name)).toContain(EVENT_RECEIPT_VERIFICATION_FAILED);
    expect(span!.attributes["idemcore.receipt.present"]).toBe(false);
  });

  it("supports a tracer that has startSpan without startActiveSpan", async () => {
    const spans: FallbackSpan[] = [];
    const minimal = {
      startSpan(name: string) {
        const s = new FallbackSpan(name);
        spans.push(s);
        return s;
      },
    };
    const { receipt } = makeSignedReceipt();
    const { fetchImpl } = jsonFetch([{ body: completion("x", receipt) }]);
    const client = new IdemcoreTracedClient({ apiKey: TEST_KEY, fetch: fetchImpl, tracer: minimal });
    await client.chat("Hi");
    expect(spans).toHaveLength(1);
    expect(spans[0]!.ended).toBe(true);
    expect(spans[0]!.attributes["idemcore.receipt.verified"]).toBe(true);
  });

  it("FallbackTracer supports startSpan and startActiveSpan overloads", async () => {
    const tracer = new FallbackTracer();
    const s = tracer.startSpan("a", { attributes: { k: "v" } });
    expect(s.attributes.k).toBe("v");
    s.end();
    expect(tracer.startActiveSpan("b", (sp) => sp.name)).toBe("b");
    expect(await tracer.startActiveSpan("c", { attributes: { x: 1 } }, async (sp) => sp.attributes.x)).toBe(1);
    expect(tracer.startActiveSpan("d", {}, undefined, (sp) => sp.name)).toBe("d");
    expect(() =>
      tracer.startActiveSpan("e", () => {
        throw new Error("boom");
      }),
    ).toThrow("boom");
    expect(tracer.finishedSpans).toHaveLength(5);
    const e = tracer.spans.find((sp) => sp.name === "e")!;
    expect(e.status.code).toBe(SpanStatusCode.UNSET);
    expect(e.events[0]!.name).toBe("exception");
  });
});

describe("ReceiptLedger, JSONL log and verifyReceipt", () => {
  it("records receipts and returns copies", () => {
    const { receipt } = makeSignedReceipt();
    const ledger = new ReceiptLedger();
    ledger.record(receipt, { responseId: "r1", model: "m" });
    expect(ledger.size).toBe(1);
    const last = ledger.lastReceipt!;
    last.key_id = "mutated";
    expect(ledger.lastReceipt!.key_id).toBe("ed25519-test-key");
    ledger.clearReceipts();
    expect(ledger.size).toBe(0);
  });

  it("writes one JSONL line per call to receiptLogPath", async () => {
    const path = await tmpFile();
    const { receipt } = makeSignedReceipt();
    const { fetchImpl } = jsonFetch([{ body: completion("a", receipt) }, { body: completion("b") }]);
    const client = new IdemcoreTracedClient({ apiKey: TEST_KEY, fetch: fetchImpl, receiptLogPath: path });
    await client.chat("1");
    await client.chat("2");
    const lines = readReceiptLog(path);
    expect(lines).toHaveLength(2);
    expect((lines[0] as unknown as Record<string, unknown>).receipt_verified).toBe(true);
    expect((lines[1] as unknown as Record<string, unknown>).receipt_verified).toBe(false);
    expect(verifyReceipt((lines[0] as unknown as Record<string, unknown>).receipt).valid).toBe(true);
  });

  it("supports a ledger with its own JSONL path", async () => {
    const path = await tmpFile("ledger.jsonl");
    const ledger = new ReceiptLedger({ receiptLogPath: path });
    const { receipt } = makeSignedReceipt();
    ledger.record(receipt);
    expect(readReceiptLog(path)).toHaveLength(1);
  });

  it("verifies receipts offline and fails closed on bad input", () => {
    const { receipt } = makeSignedReceipt();
    expect(verifyReceipt(receipt).valid).toBe(true);
    expect(verifyReceipt({ ...receipt, request_id: "req_002" }).valid).toBe(false);
    expect(verifyReceipt(null).reason).toBe("missing_receipt");
    expect(verifyReceipt({}).valid).toBe(false);
    const { signature: _sig, ...unsigned } = receipt;
    expect(verifyReceipt(unsigned).reason).toBe("missing_signature");
    const other = generateKeyPairSync("ed25519").publicKey;
    expect(verifyReceipt(receipt, { publicKey: other }).valid).toBe(false);
  });
});
