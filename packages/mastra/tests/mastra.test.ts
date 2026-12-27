import { afterEach, describe, expect, it } from "vitest";
import { generateKeyPairSync, sign as cryptoSign } from "node:crypto";
import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

import {
  IdemcoreMastraLanguageModel,
  ReceiptLedger,
  canonicalReceiptBytes,
  convertPrompt,
  createIdemcoreMastraProvider,
  idemcoreModel,
  verifyReceipt,
  IDEMCORE_MODELS,
} from "../src/index.js";
import createDefault from "../src/index.js";
import type { LanguageModelV1, LanguageModelV1CallOptions, LanguageModelV1StreamPart } from "../src/index.js";

const TEST_KEY = "test-key-not-a-secret";
type Call = { url: string; init: RequestInit; body: Record<string, any> };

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
  return { receipt, publicKey, rawPub };
}

function completion(content: string | null = "Hello", extra: Record<string, unknown> = {}, message: Record<string, unknown> = {}) {
  return {
    id: "chatcmpl-1",
    object: "chat.completion",
    model: "qwen3-30b-a3b-fp8",
    choices: [{ index: 0, message: { role: "assistant", content, ...message }, finish_reason: "stop" }],
    usage: { prompt_tokens: 11, completion_tokens: 7, total_tokens: 18 },
    ...extra,
  };
}

function jsonFetch(responses: Array<{ body?: unknown; status?: number; headers?: Record<string, string>; raw?: string }>) {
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

function sseFetch(chunks: unknown[], opts: { headers?: Record<string, string>; status?: number; raw?: string; splitBytes?: boolean } = {}) {
  const calls: Call[] = [];
  const fetchImpl = async (url: string, init?: RequestInit) => {
    calls.push({ url, init: init ?? {}, body: JSON.parse(String(init?.body ?? "{}")) });
    const text = opts.raw ?? chunks.map((c) => "data: " + (typeof c === "string" ? c : JSON.stringify(c)) + "\n\n").join("") + "data: [DONE]\n\n";
    const bytes = new TextEncoder().encode(text);
    const stream = new ReadableStream<Uint8Array>({
      start(controller) {
        if (opts.splitBytes) {
          // Split inside multi-byte boundaries is avoided by splitting at arbitrary byte offsets of ASCII-safe text.
          for (let i = 0; i < bytes.length; i += 7) controller.enqueue(bytes.slice(i, i + 7));
        } else controller.enqueue(bytes);
        controller.close();
      },
    });
    return new Response(opts.status && opts.status !== 200 ? "boom" : stream, {
      status: opts.status ?? 200,
      headers: { "content-type": "text/event-stream", ...(opts.headers ?? {}) },
    });
  };
  return { calls, fetchImpl };
}

const userPrompt: LanguageModelV1CallOptions = {
  mode: { type: "regular" },
  prompt: [{ role: "user", content: [{ type: "text", text: "Hi" }] }],
};

function model(fetchImpl: any, options: Record<string, unknown> = {}, modelId?: string) {
  return idemcoreModel(modelId, { apiKey: TEST_KEY, fetch: fetchImpl, ...options });
}

async function collect(stream: ReadableStream<LanguageModelV1StreamPart>) {
  const parts: LanguageModelV1StreamPart[] = [];
  const reader = stream.getReader();
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
  }
  return parts;
}

const savedEnv: Record<string, string | undefined> = {};
function setEnv(name: string, value: string | undefined) {
  if (!(name in savedEnv)) savedEnv[name] = process.env[name];
  if (value === undefined) delete process.env[name];
  else process.env[name] = value;
}
afterEach(() => {
  for (const [k, v] of Object.entries(savedEnv)) {
    if (v === undefined) delete process.env[k];
    else process.env[k] = v;
    delete savedEnv[k];
  }
});

describe("factories and contract", () => {
  it("exports the provider factory as default", () => {
    expect(createDefault).toBe(createIdemcoreMastraProvider);
  });

  it("idemcoreModel defaults to qwen3-30b-a3b-fp8 and implements LanguageModelV1", () => {
    const m: LanguageModelV1 = idemcoreModel();
    expect(m).toBeInstanceOf(IdemcoreMastraLanguageModel);
    expect(m.specificationVersion).toBe("v1");
    expect(m.provider).toBe("idemcore");
    expect(m.modelId).toBe("qwen3-30b-a3b-fp8");
    expect(m.defaultObjectGenerationMode).toBe("json");
  });

  it("provider is callable and exposes languageModel/chat", () => {
    const p = createIdemcoreMastraProvider();
    expect(p().modelId).toBe("qwen3-30b-a3b-fp8");
    expect(p("qwen3-vl-30b-a3b-fp8").modelId).toBe("qwen3-vl-30b-a3b-fp8");
    expect(p.languageModel("qwen3-coder-30b-a3b-fp8").modelId).toBe("qwen3-coder-30b-a3b-fp8");
    expect(p.chat("idemcore/qwen3-vl-30b-a3b-fp8").modelId).toBe("qwen3-vl-30b-a3b-fp8");
    expect(p.specificationVersion).toBe("v1");
  });

  it("can be passed where Mastra expects a model object", () => {
    // Minimal structural stand-in for Mastra's Agent constructor input.
    const makeAgent = (cfg: { name: string; model: LanguageModelV1 }) => cfg;
    const agent = makeAgent({ name: "a", model: idemcoreModel("qwen3-30b-a3b-fp8") });
    expect(agent.model.modelId).toBe("qwen3-30b-a3b-fp8");
  });
});

describe("doGenerate", () => {
  it("posts to the default endpoint with auth and returns text, usage and finish reason", async () => {
    const { receipt } = makeSignedReceipt();
    const { calls, fetchImpl } = jsonFetch([{ body: completion("Hello", { idemcore_receipt: receipt }) }]);
    const res = await model(fetchImpl).doGenerate(userPrompt);
    expect(calls[0]!.url).toBe("https://api.idemcore.net/v1/chat/completions");
    expect((calls[0]!.init.headers as Record<string, string>).authorization).toBe("Bearer " + TEST_KEY);
    expect(calls[0]!.body.messages).toEqual([{ role: "user", content: "Hi" }]);
    expect(calls[0]!.body.stream).toBe(false);
    expect(res.text).toBe("Hello");
    expect(res.finishReason).toBe("stop");
    expect(res.usage).toEqual({ promptTokens: 11, completionTokens: 7 });
    expect(res.response?.id).toBe("chatcmpl-1");
    const meta = res.providerMetadata?.idemcore?.idemcore_receipt as any;
    expect(meta.receipt).toEqual(receipt);
    expect(meta.receiptSha256).toMatch(/^[0-9a-f]{64}$/);
    expect(res.idemcore_receipt?.receipt).toEqual(receipt);
    expect(verifyReceipt(res).valid).toBe(true);
  });

  it("supports all 3 hosted models", async () => {
    for (const id of IDEMCORE_MODELS) {
      const { calls, fetchImpl } = jsonFetch([{ body: completion() }]);
      await model(fetchImpl, {}, id).doGenerate(userPrompt);
      expect(calls[0]!.body.model).toBe(id);
    }
  });

  it("enforces temperature 0 regardless of call, model or provider options", async () => {
    const { calls, fetchImpl } = jsonFetch([{ body: completion() }]);
    const m = model(fetchImpl, { temperature: 0.9, extraBody: { temperature: 1.5 } });
    const res = await m.doGenerate({ ...userPrompt, temperature: 0.7 });
    expect(calls[0]!.body.temperature).toBe(0);
    expect(res.warnings?.some((w) => w.type === "unsupported-setting" && w.setting === "temperature")).toBe(true);
    const p = createIdemcoreMastraProvider({ apiKey: TEST_KEY, fetch: fetchImpl, temperature: 2 });
    await p("qwen3-vl-30b-a3b-fp8", { temperature: 1 }).doGenerate({ ...userPrompt, temperature: 0.3 });
    expect(calls[1]!.body.temperature).toBe(0);
  });

  it("honours baseUrl option and IDEMCORE_BASE_URL / IDEMCORE_API_KEY env", async () => {
    setEnv("IDEMCORE_API_KEY", "env-key");
    setEnv("IDEMCORE_BASE_URL", "https://example.test/v1/");
    const { calls, fetchImpl } = jsonFetch([{ body: completion() }]);
    await idemcoreModel(undefined, { fetch: fetchImpl }).doGenerate(userPrompt);
    expect(calls[0]!.url).toBe("https://example.test/v1/chat/completions");
    expect((calls[0]!.init.headers as Record<string, string>).authorization).toBe("Bearer env-key");
    await idemcoreModel(undefined, { fetch: fetchImpl, baseUrl: "https://other.test/v1" }).doGenerate(userPrompt);
    expect(calls[1]!.url).toBe("https://other.test/v1/chat/completions");
  });

  it("converts system, user, assistant tool-call and tool result messages", () => {
    const msgs = convertPrompt([
      { role: "system", content: "Be brief." },
      { role: "user", content: [{ type: "text", text: "Weather?" }] },
      {
        role: "assistant",
        content: [
          { type: "text", text: "" },
          { type: "tool-call", toolCallId: "c1", toolName: "get_weather", args: { city: "Hanoi" } },
        ],
      },
      { role: "tool", content: [{ type: "tool-result", toolCallId: "c1", toolName: "get_weather", result: { temp: 30 } }] },
      { role: "assistant", content: [{ type: "text", text: "Warm." }] },
    ]);
    expect(msgs).toEqual([
      { role: "system", content: "Be brief." },
      { role: "user", content: "Weather?" },
      { role: "assistant", content: null, tool_calls: [{ id: "c1", type: "function", function: { name: "get_weather", arguments: '{"city":"Hanoi"}' } }] },
      { role: "tool", tool_call_id: "c1", content: '{"temp":30}' },
      { role: "assistant", content: "Warm." },
    ]);
  });

  it("rejects unsupported user parts", () => {
    expect(() =>
      convertPrompt([{ role: "user", content: [{ type: "image", image: "x" }] }] as any),
    ).toThrow(/Unsupported user content/);
  });

  it("maps maxTokens, stopSequences, seed, tools and toolChoice", async () => {
    const { calls, fetchImpl } = jsonFetch([{ body: completion() }]);
    await model(fetchImpl).doGenerate({
      ...userPrompt,
      maxTokens: 64,
      stopSequences: ["END"],
      seed: 7,
      mode: {
        type: "regular",
        tools: [{ type: "function", name: "get_weather", description: "Weather", parameters: { type: "object" } }],
        toolChoice: { type: "required" },
      },
    });
    const b = calls[0]!.body;
    expect(b.max_tokens).toBe(64);
    expect(b.stop).toEqual(["END"]);
    expect(b.seed).toBe(7);
    expect(b.tools).toEqual([{ type: "function", function: { name: "get_weather", description: "Weather", parameters: { type: "object" } } }]);
    expect(b.tool_choice).toBe("required");
  });

  it("maps a named tool choice", async () => {
    const { calls, fetchImpl } = jsonFetch([{ body: completion() }]);
    await model(fetchImpl).doGenerate({ ...userPrompt, mode: { type: "regular", toolChoice: { type: "tool", toolName: "f" } } });
    expect(calls[0]!.body.tool_choice).toEqual({ type: "function", function: { name: "f" } });
  });

  it("handles object-json mode with and without schema", async () => {
    const { calls, fetchImpl } = jsonFetch([{ body: completion('{"a":1}') }]);
    const m = model(fetchImpl);
    const res = await m.doGenerate({ ...userPrompt, mode: { type: "object-json", schema: { type: "object" }, name: "answer" } });
    expect(calls[0]!.body.response_format).toEqual({ type: "json_schema", json_schema: { name: "answer", schema: { type: "object" } } });
    expect(res.text).toBe('{"a":1}');
    await m.doGenerate({ ...userPrompt, mode: { type: "object-json" } });
    expect(calls[1]!.body.response_format).toEqual({ type: "json_object" });
  });

  it("handles object-tool mode", async () => {
    const { calls, fetchImpl } = jsonFetch([
      { body: completion(null, {}, { tool_calls: [{ id: "c9", type: "function", function: { name: "json", arguments: '{"a":1}' } }] }) },
    ]);
    const res = await model(fetchImpl).doGenerate({
      ...userPrompt,
      mode: { type: "object-tool", tool: { type: "function", name: "json", parameters: { type: "object" } } },
    });
    expect(calls[0]!.body.tools[0].function.name).toBe("json");
    expect(calls[0]!.body.tool_choice).toEqual({ type: "function", function: { name: "json" } });
    expect(res.toolCalls).toEqual([{ toolCallType: "function", toolCallId: "c9", toolName: "json", args: '{"a":1}' }]);
    expect(res.finishReason).toBe("stop");
  });

  it("returns tool calls and tool-calls finish reason", async () => {
    const { receipt } = makeSignedReceipt();
    const { fetchImpl } = jsonFetch([
      {
        body: completion(null, { idemcore_receipt: receipt }, {
          tool_calls: [{ id: "call_1", type: "function", function: { name: "get_weather", arguments: '{"city":"Hue"}' } }],
        }),
      },
    ]);
    const res = await model(fetchImpl).doGenerate(userPrompt);
    expect(res.toolCalls?.[0]).toEqual({ toolCallType: "function", toolCallId: "call_1", toolName: "get_weather", args: '{"city":"Hue"}' });
    expect(res.idemcore_receipt?.receipt).toEqual(receipt);
  });

  it("reads receipts from response headers", async () => {
    const { receipt } = makeSignedReceipt();
    const { fetchImpl } = jsonFetch([
      { body: completion(), headers: { "x-idemcore-receipt": Buffer.from(JSON.stringify(receipt)).toString("base64url") } },
    ]);
    const res = await model(fetchImpl).doGenerate(userPrompt);
    expect(res.idemcore_receipt?.receipt).toEqual(receipt);
  });

  it("passes abortSignal and merges headers", async () => {
    const { calls, fetchImpl } = jsonFetch([{ body: completion() }]);
    const ac = new AbortController();
    await model(fetchImpl, { headers: { "x-a": "1" } }).doGenerate({ ...userPrompt, abortSignal: ac.signal, headers: { "x-b": "2", "x-c": undefined } });
    expect(calls[0]!.init.signal).toBe(ac.signal);
    const h = calls[0]!.init.headers as Record<string, string>;
    expect(h["x-a"]).toBe("1");
    expect(h["x-b"]).toBe("2");
    expect("x-c" in h).toBe(false);
  });

  it("throws on HTTP errors, invalid JSON and missing API key", async () => {
    const bad = jsonFetch([{ status: 429, raw: "slow down" }]);
    await expect(model(bad.fetchImpl).doGenerate(userPrompt)).rejects.toMatchObject({ name: "IdemcoreApiError", statusCode: 429 });
    const invalid = jsonFetch([{ raw: "not json" }]);
    await expect(model(invalid.fetchImpl).doGenerate(userPrompt)).rejects.toThrow(/non-JSON/);
    setEnv("IDEMCORE_API_KEY", undefined);
    await expect(idemcoreModel(undefined, { fetch: jsonFetch([{ body: completion() }]).fetchImpl }).doGenerate(userPrompt)).rejects.toThrow(/API key/);
  });

  it("propagates network failures", async () => {
    const m = model(async () => {
      throw new Error("offline");
    });
    await expect(m.doGenerate(userPrompt)).rejects.toThrow("offline");
  });

  it("leaves receipt metadata undefined when the response has no receipt", async () => {
    const { fetchImpl } = jsonFetch([{ body: completion() }]);
    const m = model(fetchImpl);
    const res = await m.doGenerate(userPrompt);
    expect(res.providerMetadata).toBeUndefined();
    expect(res.idemcore_receipt).toBeUndefined();
    expect(m.receipts).toHaveLength(0);
  });
});

describe("doStream", () => {
  const textChunks = [
    { id: "chatcmpl-s", model: "qwen3-30b-a3b-fp8", created: 1, choices: [{ index: 0, delta: { role: "assistant", content: "" } }] },
    { id: "chatcmpl-s", choices: [{ index: 0, delta: { content: "Hel" } }] },
    { id: "chatcmpl-s", choices: [{ index: 0, delta: { content: "lo" } }] },
    { id: "chatcmpl-s", choices: [{ index: 0, delta: {}, finish_reason: "stop" }] },
  ];

  it("emits text deltas and a finish part carrying the receipt", async () => {
    const { receipt } = makeSignedReceipt();
    const { calls, fetchImpl } = sseFetch(
      [...textChunks, { id: "chatcmpl-s", choices: [], usage: { prompt_tokens: 5, completion_tokens: 2 }, idemcore_receipt: receipt }],
      { splitBytes: true },
    );
    const m = model(fetchImpl);
    const res = await m.doStream({ ...userPrompt, temperature: 0.8 });
    expect(calls[0]!.body.stream).toBe(true);
    expect(calls[0]!.body.temperature).toBe(0);
    const parts = await collect(res.stream);
    expect(parts[0]!.type).toBe("response-metadata");
    expect(parts.filter((p) => p.type === "text-delta").map((p: any) => p.textDelta)).toEqual(["Hel", "lo"]);
    const finish: any = parts[parts.length - 1];
    expect(finish.type).toBe("finish");
    expect(finish.finishReason).toBe("stop");
    expect(finish.usage).toEqual({ promptTokens: 5, completionTokens: 2 });
    expect(finish.providerMetadata.idemcore.idemcore_receipt.receipt).toEqual(receipt);
    expect(verifyReceipt(finish).valid).toBe(true);
    expect(m.receipts).toHaveLength(1);
    expect(m.lastReceiptEntry?.responseId).toBe("chatcmpl-s");
  });

  it("streams tool calls as deltas and completed tool-call parts", async () => {
    const { receipt } = makeSignedReceipt();
    const { fetchImpl } = sseFetch([
      { id: "s2", choices: [{ index: 0, delta: { tool_calls: [{ index: 0, id: "call_a", type: "function", function: { name: "get_weather", arguments: "" } }] } }] },
      { id: "s2", choices: [{ index: 0, delta: { tool_calls: [{ index: 0, function: { arguments: '{"city":' } }] } }] },
      { id: "s2", choices: [{ index: 0, delta: { tool_calls: [{ index: 0, function: { arguments: '"Da Nang"}' } }] } }] },
      { id: "s2", choices: [{ index: 0, delta: {}, finish_reason: "tool_calls" }], idemcore_receipt: receipt },
    ]);
    const parts = await collect((await model(fetchImpl).doStream(userPrompt)).stream);
    const deltas = parts.filter((p) => p.type === "tool-call-delta") as any[];
    expect(deltas.map((d) => d.argsTextDelta).join("")).toBe('{"city":"Da Nang"}');
    const call: any = parts.find((p) => p.type === "tool-call");
    expect(call).toMatchObject({ toolCallId: "call_a", toolName: "get_weather", args: '{"city":"Da Nang"}' });
    const finish: any = parts[parts.length - 1];
    expect(finish.finishReason).toBe("tool-calls");
    expect(finish.providerMetadata.idemcore.idemcore_receipt.receipt).toEqual(receipt);
  });

  it("takes the receipt from response headers when chunks carry none", async () => {
    const { receipt } = makeSignedReceipt();
    const { fetchImpl } = sseFetch(textChunks, { headers: { "x-idemcore-receipt": Buffer.from(JSON.stringify(receipt)).toString("base64url") } });
    const parts = await collect((await model(fetchImpl).doStream(userPrompt)).stream);
    expect((parts[parts.length - 1] as any).providerMetadata.idemcore.idemcore_receipt.receipt).toEqual(receipt);
  });

  it("emits an error part for malformed SSE JSON", async () => {
    const { fetchImpl } = sseFetch([], { raw: "data: {bad\n\n" });
    const parts = await collect((await model(fetchImpl).doStream(userPrompt)).stream);
    expect(parts[parts.length - 1]!.type).toBe("error");
  });

  it("throws on HTTP errors before streaming", async () => {
    const { fetchImpl } = sseFetch([], { status: 500 });
    await expect(model(fetchImpl).doStream(userPrompt)).rejects.toMatchObject({ statusCode: 500 });
  });
});

describe("ledger and JSONL log", () => {
  it("shares one ledger across models of a provider", async () => {
    const r1 = makeSignedReceipt({ request_id: "a" }).receipt;
    const r2 = makeSignedReceipt({ request_id: "b" }).receipt;
    const { fetchImpl } = jsonFetch([{ body: completion("1", { idemcore_receipt: r1 }) }, { body: completion("2", { idemcore_receipt: r2 }) }]);
    const p = createIdemcoreMastraProvider({ apiKey: TEST_KEY, fetch: fetchImpl });
    const a = p("qwen3-30b-a3b-fp8");
    const b = p.languageModel("qwen3-vl-30b-a3b-fp8");
    await a.doGenerate(userPrompt);
    await b.doGenerate(userPrompt);
    expect(p.receipts).toHaveLength(2);
    expect(a.receipts).toHaveLength(2);
    expect(b.lastReceipt).toEqual(r2);
    expect(p.lastReceiptEntry?.receipt).toEqual(r2);
    expect(p.receiptEntries.map((e) => e.model)).toEqual(["qwen3-30b-a3b-fp8", "qwen3-30b-a3b-fp8"]);
    expect(p.ledger).toBeInstanceOf(ReceiptLedger);
    b.clearReceipts();
    expect(p.receipts).toHaveLength(0);
    await a.doGenerate(userPrompt);
    p.clearReceipts();
    expect(a.receipts).toHaveLength(0);
  });

  it("appends JSONL lines to receiptLogPath for generate and stream", async () => {
    const dir = await mkdtemp(join(tmpdir(), "mastra-log-"));
    try {
      const path = join(dir, "nested", "receipts.jsonl");
      const { receipt } = makeSignedReceipt();
      const g = jsonFetch([{ body: completion("x", { idemcore_receipt: receipt }) }]);
      const m = model(g.fetchImpl, { receiptLogPath: path });
      await m.doGenerate(userPrompt);
      const s = sseFetch([{ id: "s", choices: [{ delta: { content: "y" }, finish_reason: "stop" }], idemcore_receipt: receipt }]);
      await collect((await model(s.fetchImpl, { receiptLogPath: path }, "qwen3-vl-30b-a3b-fp8").doStream(userPrompt)).stream);
      const lines = (await readFile(path, "utf8")).trim().split("\n").map((l) => JSON.parse(l));
      expect(lines).toHaveLength(2);
      expect(lines[0]).toMatchObject({ streamed: false, responseId: "chatcmpl-1", receipt });
      expect(lines[1]).toMatchObject({ streamed: true, responseId: "s", receipt });
    } finally {
      await rm(dir, { recursive: true, force: true });
    }
  });

  it("reports a log write failure without failing the call", async () => {
    const dir = await mkdtemp(join(tmpdir(), "mastra-log-"));
    try {
      const blocker = join(dir, "file");
      await (await import("node:fs/promises")).writeFile(blocker, "x");
      const { receipt } = makeSignedReceipt();
      const g = jsonFetch([{ body: completion("x", { idemcore_receipt: receipt }) }]);
      const res = await model(g.fetchImpl, { receiptLogPath: join(blocker, "receipts.jsonl") }).doGenerate(userPrompt);
      expect(res.text).toBe("x");
      expect(res.receiptLogError).toBeTruthy();
    } finally {
      await rm(dir, { recursive: true, force: true });
    }
  });
});

describe("verifyReceipt (offline Ed25519)", () => {
  it("accepts a valid receipt and wrappers", () => {
    const { receipt } = makeSignedReceipt();
    expect(verifyReceipt(receipt).valid).toBe(true);
    const meta = { receipt, receiptSha256: null };
    expect(verifyReceipt(meta).valid).toBe(true);
    expect(verifyReceipt({ providerMetadata: { idemcore: { idemcore_receipt: meta } } }).valid).toBe(true);
    expect(verifyReceipt({ idemcore_receipt: meta }).valid).toBe(true);
  });

  it("rejects tampered receipts", () => {
    const { receipt } = makeSignedReceipt();
    expect(verifyReceipt({ ...receipt, output_preview: "changed" }).valid).toBe(false);
    const { receipt: other } = makeSignedReceipt();
    expect(verifyReceipt({ ...receipt, signature: other.signature }).valid).toBe(false);
  });

  it("rejects missing receipts and missing signatures", () => {
    expect(verifyReceipt(null).valid).toBe(false);
    expect(verifyReceipt({}).reason).toBe("missing_receipt");
    const { receipt } = makeSignedReceipt();
    const { signature, ...unsigned } = receipt;
    expect(signature).toBeTruthy();
    expect(verifyReceipt(unsigned).valid).toBe(false);
  });

  it("checks an expected SHA-256 digest", async () => {
    const { receipt } = makeSignedReceipt();
    const { computeReceiptSha256 } = await import("../src/index.js");
    expect(verifyReceipt(receipt, { expectedSha256: computeReceiptSha256(receipt) }).valid).toBe(true);
    expect(verifyReceipt(receipt, { expectedSha256: "00".repeat(32) }).reason).toBe("sha256_mismatch");
  });
});
