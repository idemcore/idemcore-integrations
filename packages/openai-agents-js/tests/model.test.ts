import { describe, expect, it } from "vitest";
import { generateKeyPairSync, sign as cryptoSign } from "node:crypto";
import { Agent, Runner, tool, type ModelRequest, type StreamEvent } from "@openai/agents-core";
import { z } from "zod";

import {
  IdemcoreModel,
  IdemcoreModelProvider,
  IdemcoreAPIError,
  ReceiptLedger,
  canonicalReceiptBytes,
  computeReceiptSha256,
  convertInputToMessages,
  verifyReceipt,
  IDEMCORE_MODELS,
} from "../src/index.js";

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
  const sig = cryptoSign(null, canonicalReceiptBytes(receipt), privateKey);
  receipt.signature = sig.toString("base64url");
  return { receipt, publicKey, rawPub };
}

function completion(
  content: string | null = "Hello",
  extra: Record<string, unknown> = {},
  message: Record<string, unknown> = {},
) {
  return {
    id: "chatcmpl-1",
    object: "chat.completion",
    model: "qwen3-30b-a3b-fp8",
    choices: [
      {
        index: 0,
        message: { role: "assistant", content, ...message },
        finish_reason: message.tool_calls ? "tool_calls" : "stop",
      },
    ],
    usage: { prompt_tokens: 11, completion_tokens: 7, total_tokens: 18 },
    ...extra,
  };
}

function jsonFetch(
  responses: Array<{ body?: unknown; status?: number; headers?: Record<string, string>; raw?: string }>,
) {
  const calls: Call[] = [];
  const queue = [...responses];
  const fetchImpl = async (url: string, init?: RequestInit) => {
    calls.push({ url, init: init ?? {}, body: JSON.parse(String(init?.body ?? "{}")) });
    const next = queue.length > 1 ? queue.shift()! : queue[0]!;
    const status = next.status ?? 200;
    const text = next.raw ?? JSON.stringify(next.body);
    return new Response(text, { status, headers: { "content-type": "application/json", ...(next.headers ?? {}) } });
  };
  return { calls, fetchImpl };
}

function sseFetch(events: string[], headers: Record<string, string> = {}, chunkSize = 7) {
  const calls: Call[] = [];
  const fetchImpl = async (url: string, init?: RequestInit) => {
    calls.push({ url, init: init ?? {}, body: JSON.parse(String(init?.body ?? "{}")) });
    const text = events.map((e) => "data: " + e + "\n\n").join("");
    const bytes = new TextEncoder().encode(text);
    const stream = new ReadableStream<Uint8Array>({
      start(controller) {
        for (let i = 0; i < bytes.length; i += chunkSize) controller.enqueue(bytes.slice(i, i + chunkSize));
        controller.close();
      },
    });
    return new Response(stream, { status: 200, headers: { "content-type": "text/event-stream", ...headers } });
  };
  return { calls, fetchImpl };
}

function chunk(delta: Record<string, unknown>, extra: Record<string, unknown> = {}, finish: string | null = null) {
  return JSON.stringify({
    id: "chatcmpl-s1",
    object: "chat.completion.chunk",
    model: "qwen3-30b-a3b-fp8",
    choices: [{ index: 0, delta, finish_reason: finish }],
    ...extra,
  });
}

function model(fetchImpl: any, fields: Record<string, unknown> = {}) {
  return new IdemcoreModel({ apiKey: TEST_KEY, fetch: fetchImpl, ...fields });
}

function request(overrides: Partial<ModelRequest> = {}): ModelRequest {
  return {
    input: "hi",
    modelSettings: {},
    tools: [],
    outputType: "text",
    handoffs: [],
    tracing: false,
    ...overrides,
  } as ModelRequest;
}

async function collect(stream: AsyncIterable<StreamEvent>) {
  const out: StreamEvent[] = [];
  for await (const e of stream) out.push(e);
  return out;
}

describe("configuration", () => {
  it("defaults to the default model and base URL", async () => {
    const { calls, fetchImpl } = jsonFetch([{ body: completion() }]);
    const m = model(fetchImpl);
    await m.getResponse(request());
    expect(calls[0]!.url).toBe("https://api.idemcore.net/v1/chat/completions");
    expect(calls[0]!.body.model).toBe("qwen3-30b-a3b-fp8");
    expect((calls[0]!.init.headers as Record<string, string>).authorization).toBe("Bearer " + TEST_KEY);
    expect(calls[0]!.body.stream).toBe(false);
  });

  it("reads api key and base url from the environment", async () => {
    const prevKey = process.env.IDEMCORE_API_KEY;
    const prevUrl = process.env.IDEMCORE_BASE_URL;
    process.env.IDEMCORE_API_KEY = "env-key";
    process.env.IDEMCORE_BASE_URL = "https://example.test/v1/";
    try {
      const { calls, fetchImpl } = jsonFetch([{ body: completion() }]);
      await new IdemcoreModel({ fetch: fetchImpl }).getResponse(request());
      expect(calls[0]!.url).toBe("https://example.test/v1/chat/completions");
      expect((calls[0]!.init.headers as Record<string, string>).authorization).toBe("Bearer env-key");
    } finally {
      if (prevKey === undefined) delete process.env.IDEMCORE_API_KEY;
      else process.env.IDEMCORE_API_KEY = prevKey;
      if (prevUrl === undefined) delete process.env.IDEMCORE_BASE_URL;
      else process.env.IDEMCORE_BASE_URL = prevUrl;
    }
  });

  it("accepts a base URL that already ends with /chat/completions", async () => {
    const { calls, fetchImpl } = jsonFetch([{ body: completion() }]);
    await model(fetchImpl, { baseUrl: "https://example.test/v1/chat/completions" }).getResponse(request());
    expect(calls[0]!.url).toBe("https://example.test/v1/chat/completions");
  });

  it("supports all three hosted models", async () => {
    expect([...IDEMCORE_MODELS]).toEqual(["qwen3-30b-a3b-fp8", "qwen3-coder-30b-a3b-fp8", "qwen3-vl-30b-a3b-fp8"]);
    for (const name of IDEMCORE_MODELS) {
      const { calls, fetchImpl } = jsonFetch([{ body: completion() }]);
      await model(fetchImpl, { model: name }).getResponse(request());
      expect(calls[0]!.body.model).toBe(name);
    }
  });

  it("strips the idemcore/ prefix from model names", async () => {
    const { calls, fetchImpl } = jsonFetch([{ body: completion() }]);
    await model(fetchImpl, { model: "idemcore/qwen3-vl-30b-a3b-fp8" }).getResponse(request());
    expect(calls[0]!.body.model).toBe("qwen3-vl-30b-a3b-fp8");
  });

  it("fails clearly when no API key is available", async () => {
    const prevKey = process.env.IDEMCORE_API_KEY;
    delete process.env.IDEMCORE_API_KEY;
    try {
      const { fetchImpl } = jsonFetch([{ body: completion() }]);
      await expect(new IdemcoreModel({ fetch: fetchImpl }).getResponse(request())).rejects.toBeInstanceOf(
        IdemcoreAPIError,
      );
    } finally {
      if (prevKey !== undefined) process.env.IDEMCORE_API_KEY = prevKey;
    }
  });
});

describe("temperature enforcement", () => {
  it("always sends temperature 0 from getResponse", async () => {
    const { calls, fetchImpl } = jsonFetch([{ body: completion() }]);
    const m = model(fetchImpl, { temperature: 0.9 });
    await m.getResponse(request({ modelSettings: { temperature: 1.5 } }));
    expect(calls[0]!.body.temperature).toBe(0);
    expect(m.temperature).toBe(0);
  });

  it("always sends temperature 0 from getStreamedResponse, even via providerData extraBody", async () => {
    const { calls, fetchImpl } = sseFetch([chunk({ content: "a" }), "[DONE]"]);
    await collect(
      model(fetchImpl).getStreamedResponse(
        request({ modelSettings: { temperature: 2, providerData: { extraBody: { temperature: 1.2 } } } }),
      ),
    );
    expect(calls[0]!.body.temperature).toBe(0);
    expect(calls[0]!.body.stream).toBe(true);
    expect(calls[0]!.body.stream_options).toEqual({ include_usage: true });
  });
});

describe("request mapping", () => {
  it("maps system instructions and string input", () => {
    expect(convertInputToMessages("hello", "Be brief.")).toEqual([
      { role: "system", content: "Be brief." },
      { role: "user", content: "hello" },
    ]);
  });

  it("maps user, assistant, function_call and function_call_result items", () => {
    const messages = convertInputToMessages(
      [
        { role: "user", content: [{ type: "input_text", text: "Weather?" }] },
        { type: "function_call", callId: "c1", name: "get_weather", arguments: '{"city":"Hanoi"}' },
        { type: "function_call", callId: "c2", name: "get_time", arguments: "{}" },
        {
          type: "function_call_result",
          callId: "c1",
          name: "get_weather",
          status: "completed",
          output: { type: "text", text: "sunny" },
        },
        { type: "function_call_result", callId: "c2", name: "get_time", status: "completed", output: "noon" },
        { role: "assistant", status: "completed", content: [{ type: "output_text", text: "Sunny at noon." }] },
      ] as any,
      "sys",
    );
    expect(messages).toEqual([
      { role: "system", content: "sys" },
      { role: "user", content: "Weather?" },
      {
        role: "assistant",
        content: null,
        tool_calls: [
          { id: "c1", type: "function", function: { name: "get_weather", arguments: '{"city":"Hanoi"}' } },
          { id: "c2", type: "function", function: { name: "get_time", arguments: "{}" } },
        ],
      },
      { role: "tool", tool_call_id: "c1", content: "sunny" },
      { role: "tool", tool_call_id: "c2", content: "noon" },
      { role: "assistant", content: "Sunny at noon." },
    ]);
  });

  it("maps function tools, handoffs, tool choice, max tokens and settings", async () => {
    const { calls, fetchImpl } = jsonFetch([{ body: completion() }]);
    await model(fetchImpl).getResponse(
      request({
        systemInstructions: "sys",
        tools: [
          {
            type: "function",
            name: "get_weather",
            description: "Weather",
            parameters: { type: "object", properties: { city: { type: "string" } }, required: ["city"], additionalProperties: false },
            strict: true,
          },
        ],
        handoffs: [
          {
            toolName: "transfer_to_billing",
            toolDescription: "Billing",
            inputJsonSchema: { type: "object", properties: {}, required: [], additionalProperties: false },
            strictJsonSchema: true,
          },
        ],
        modelSettings: { maxTokens: 64, topP: 0.5, toolChoice: "get_weather", parallelToolCalls: false },
      }),
    );
    const body = calls[0]!.body;
    expect(body.messages[0]).toEqual({ role: "system", content: "sys" });
    expect(body.tools).toHaveLength(2);
    expect(body.tools[0].function.name).toBe("get_weather");
    expect(body.tools[0].function.strict).toBe(true);
    expect(body.tools[1].function.name).toBe("transfer_to_billing");
    expect(body.tool_choice).toEqual({ type: "function", function: { name: "get_weather" } });
    expect(body.parallel_tool_calls).toBe(false);
    expect(body.max_tokens).toBe(64);
    expect(body.top_p).toBe(0.5);
  });

  it("maps a JSON schema output type to response_format", async () => {
    const { calls, fetchImpl } = jsonFetch([{ body: completion('{"city":"Hanoi"}') }]);
    await model(fetchImpl).getResponse(
      request({
        outputType: {
          type: "json_schema",
          name: "city",
          strict: true,
          schema: { type: "object", properties: { city: { type: "string" } }, required: ["city"], additionalProperties: false },
        },
      }),
    );
    expect(calls[0]!.body.response_format).toEqual({
      type: "json_schema",
      json_schema: {
        name: "city",
        strict: true,
        schema: { type: "object", properties: { city: { type: "string" } }, required: ["city"], additionalProperties: false },
      },
    });
  });

  it("does not send response_format for text output", async () => {
    const { calls, fetchImpl } = jsonFetch([{ body: completion() }]);
    await model(fetchImpl).getResponse(request());
    expect(calls[0]!.body.response_format).toBeUndefined();
  });
});

describe("getResponse", () => {
  it("returns an assistant message, usage and response id", async () => {
    const { fetchImpl } = jsonFetch([{ body: completion("Hello there") }]);
    const res = await model(fetchImpl).getResponse(request());
    expect(res.responseId).toBe("chatcmpl-1");
    expect(res.output).toHaveLength(1);
    const msg = res.output[0] as any;
    expect(msg.role).toBe("assistant");
    expect(msg.status).toBe("completed");
    expect(msg.content).toEqual([{ type: "output_text", text: "Hello there" }]);
    expect(res.usage.requests).toBe(1);
    expect(res.usage.inputTokens).toBe(11);
    expect(res.usage.outputTokens).toBe(7);
    expect(res.usage.totalTokens).toBe(18);
    expect(res.providerData?.model).toBe("qwen3-30b-a3b-fp8");
    expect(res.providerData?.finish_reason).toBe("stop");
  });

  it("maps tool calls to function_call output items", async () => {
    const { fetchImpl } = jsonFetch([
      {
        body: completion(null, {}, {
          tool_calls: [{ id: "call_1", type: "function", function: { name: "get_weather", arguments: '{"city":"Hue"}' } }],
        }),
      },
    ]);
    const res = await model(fetchImpl).getResponse(request());
    expect(res.output).toEqual([
      {
        type: "function_call",
        callId: "call_1",
        name: "get_weather",
        arguments: '{"city":"Hue"}',
        status: "completed",
      },
    ]);
  });

  it("maps refusals", async () => {
    const { fetchImpl } = jsonFetch([{ body: completion(null, {}, { refusal: "Cannot help." }) }]);
    const res = await model(fetchImpl).getResponse(request());
    expect((res.output[0] as any).content).toEqual([{ type: "refusal", refusal: "Cannot help." }]);
  });

  it("keeps raw usage when preserveRawUsage is set", async () => {
    const { fetchImpl } = jsonFetch([{ body: completion() }]);
    const res = await model(fetchImpl).getResponse(request({ modelSettings: { preserveRawUsage: true } }));
    expect(res.rawUsage).toEqual({ prompt_tokens: 11, completion_tokens: 7, total_tokens: 18 });
  });
});

describe("getStreamedResponse", () => {
  it("emits response_started, text deltas and response_done", async () => {
    const { receipt } = makeSignedReceipt();
    const { fetchImpl } = sseFetch([
      chunk({ role: "assistant", content: "" }),
      chunk({ content: "Hel" }),
      chunk({ content: "lo" }),
      chunk({}, {}, "stop"),
      JSON.stringify({ id: "chatcmpl-s1", choices: [], usage: { prompt_tokens: 5, completion_tokens: 2, total_tokens: 7 }, idemcore_receipt: receipt }),
      "[DONE]",
    ]);
    const m = model(fetchImpl);
    const events = await collect(m.getStreamedResponse(request()));
    expect(events[0]!.type).toBe("response_started");
    expect(events.filter((e) => e.type === "output_text_delta").map((e: any) => e.delta)).toEqual(["Hel", "lo"]);
    const done = events[events.length - 1] as any;
    expect(done.type).toBe("response_done");
    expect(done.response.id).toBe("chatcmpl-s1");
    expect(done.response.usage).toEqual({ requests: 1, inputTokens: 5, outputTokens: 2, totalTokens: 7 });
    expect(done.response.output[0].content).toEqual([{ type: "output_text", text: "Hello" }]);
    expect(done.response.providerData.idemcore_receipt.receipt).toEqual(receipt);
    expect(done.providerData.idemcore_receipt.receiptSha256).toBe(computeReceiptSha256(receipt));
    expect(m.receipts).toHaveLength(1);
    expect(verifyReceipt(done).valid).toBe(true);
  });

  it("reassembles streamed tool calls", async () => {
    const { fetchImpl } = sseFetch([
      chunk({ tool_calls: [{ index: 0, id: "call_9", type: "function", function: { name: "get_weather", arguments: '{"ci' } }] }),
      chunk({ tool_calls: [{ index: 0, function: { arguments: 'ty":"Hue"}' } }] }),
      chunk({}, {}, "tool_calls"),
      "[DONE]",
    ]);
    const events = await collect(model(fetchImpl).getStreamedResponse(request()));
    const done = events[events.length - 1] as any;
    expect(done.response.output).toEqual([
      { type: "function_call", callId: "call_9", name: "get_weather", arguments: '{"city":"Hue"}', status: "completed" },
    ]);
  });

  it("reads a receipt from response headers", async () => {
    const { receipt } = makeSignedReceipt();
    const { fetchImpl } = sseFetch([chunk({ content: "ok" }), "[DONE]"], {
      "x-idemcore-receipt": Buffer.from(JSON.stringify(receipt)).toString("base64url"),
    });
    const m = model(fetchImpl);
    const events = await collect(m.getStreamedResponse(request()));
    const done = events[events.length - 1] as any;
    expect(done.response.providerData.idemcore_receipt.receipt).toEqual(receipt);
  });

  it("raises on an error payload inside the stream", async () => {
    const { fetchImpl } = sseFetch([JSON.stringify({ error: { message: "overloaded" } }), "[DONE]"]);
    await expect(collect(model(fetchImpl).getStreamedResponse(request()))).rejects.toThrow(/overloaded/);
  });
});

describe("receipts", () => {
  it("attaches the receipt to providerData and output items and records it in the ledger", async () => {
    const { receipt } = makeSignedReceipt();
    const sha = computeReceiptSha256(receipt);
    const { fetchImpl } = jsonFetch([{ body: completion("Hello", { idemcore_receipt: receipt, receipt_sha256: sha }) }]);
    const m = model(fetchImpl);
    const res = await m.getResponse(request());
    expect(res.providerData?.idemcore_receipt).toEqual({ receipt, receiptSha256: sha });
    expect((res.output[0] as any).providerData.idemcore_receipt).toEqual({ receipt, receiptSha256: sha });
    expect(m.lastReceipt).toEqual(receipt);
    expect(m.lastReceiptEntry?.receiptSha256).toBe(sha);
    expect(m.lastReceiptEntry?.responseId).toBe("chatcmpl-1");
    expect(m.receipts).toHaveLength(1);
    expect(m.receiptEntries).toHaveLength(1);
    expect(verifyReceipt(res).valid).toBe(true);
    expect(verifyReceipt(m.lastReceiptEntry).valid).toBe(true);
    m.clearReceipts();
    expect(m.receipts).toHaveLength(0);
    expect(m.lastReceipt).toBeNull();
  });

  it("leaves receipts absent when the API returns none", async () => {
    const { fetchImpl } = jsonFetch([{ body: completion() }]);
    const m = model(fetchImpl);
    const res = await m.getResponse(request());
    expect(res.providerData?.idemcore_receipt).toBeUndefined();
    expect(m.receipts).toHaveLength(0);
  });

  it("verifies valid receipts and rejects tampered or missing ones", () => {
    const { receipt } = makeSignedReceipt();
    expect(verifyReceipt(receipt).valid).toBe(true);
    expect(verifyReceipt({ receipt, receiptSha256: computeReceiptSha256(receipt) }).valid).toBe(true);
    const tampered = { ...receipt, output_preview: "changed" };
    const bad = verifyReceipt(tampered);
    expect(bad.valid).toBe(false);
    expect(bad.reason).toBe("invalid_signature");
    const mismatch = verifyReceipt(receipt, { expectedSha256: "00".repeat(32) });
    expect(mismatch.valid).toBe(false);
    expect(mismatch.reason).toBe("sha256_mismatch");
    expect(verifyReceipt(null).reason).toBe("missing_receipt");
    expect(verifyReceipt({}).reason).toBe("missing_receipt");
    const { signature: _sig, ...unsigned } = receipt;
    expect(verifyReceipt(unsigned).reason).toBe("missing_signature");
  });

  it("finds receipts on output item providerData", async () => {
    const { receipt } = makeSignedReceipt();
    const { fetchImpl } = jsonFetch([{ body: completion("Hello", { idemcore_receipt: receipt }) }]);
    const res = await model(fetchImpl).getResponse(request());
    expect(verifyReceipt({ output: res.output }).valid).toBe(true);
  });
});

describe("IdemcoreModelProvider", () => {
  it("creates models by name and shares one ledger", async () => {
    const { receipt } = makeSignedReceipt();
    const { calls, fetchImpl } = jsonFetch([{ body: completion("Hello", { idemcore_receipt: receipt }) }]);
    const provider = new IdemcoreModelProvider({ apiKey: TEST_KEY, fetch: fetchImpl });
    const a = provider.getModel();
    expect(a.model).toBe("qwen3-30b-a3b-fp8");
    const b = provider.getModel("idemcore/qwen3-vl-30b-a3b-fp8");
    expect(b.model).toBe("qwen3-vl-30b-a3b-fp8");
    expect(provider.getModel("qwen3-vl-30b-a3b-fp8")).toBe(b);
    expect(a.receiptLedger).toBe(provider.receiptLedger);
    await a.getResponse(request());
    await b.getResponse(request());
    expect(calls.map((c) => c.body.model)).toEqual(["qwen3-30b-a3b-fp8", "qwen3-vl-30b-a3b-fp8"]);
    expect(provider.receipts).toHaveLength(2);
    expect(a.receipts).toHaveLength(2);
    expect(provider.lastReceipt).toEqual(receipt);
    expect(provider.lastReceiptEntry?.model).toBe("qwen3-30b-a3b-fp8");
    expect(provider.receiptEntries).toHaveLength(2);
    provider.clearReceipts();
    expect(b.receipts).toHaveLength(0);
  });

  it("honours defaultModel", () => {
    const provider = new IdemcoreModelProvider({ apiKey: TEST_KEY, defaultModel: "qwen3-coder-30b-a3b-fp8" });
    expect(provider.getModel().model).toBe("qwen3-coder-30b-a3b-fp8");
  });

  it("uses a supplied ledger", () => {
    const ledger = new ReceiptLedger();
    const provider = new IdemcoreModelProvider({ receiptLedger: ledger });
    expect(provider.getModel().receiptLedger).toBe(ledger);
  });
});

describe("Agents SDK integration", () => {
  it("runs an Agent with a model instance", async () => {
    const { receipt } = makeSignedReceipt();
    const { calls, fetchImpl } = jsonFetch([{ body: completion("Signed receipts help.", { idemcore_receipt: receipt }) }]);
    const m = model(fetchImpl);
    const agent = new Agent({ name: "helper", instructions: "Be brief.", model: m, modelSettings: { temperature: 0.8 } });
    const result = await new Runner({ tracingDisabled: true }).run(agent, "Why receipts?");
    expect(result.finalOutput).toBe("Signed receipts help.");
    expect(calls[0]!.body.temperature).toBe(0);
    expect(calls[0]!.body.messages[0]).toEqual({ role: "system", content: "Be brief." });
    expect(result.state.usage.totalTokens).toBe(18);
    expect(m.receipts).toHaveLength(1);
  });

  it("runs tool calling end to end", async () => {
    const seen: string[] = [];
    const weather = tool({
      name: "get_weather",
      description: "Get the weather for a city",
      parameters: z.object({ city: z.string() }),
      execute: async ({ city }) => {
        seen.push(city);
        return "sunny in " + city;
      },
    });
    const { calls, fetchImpl } = jsonFetch([
      {
        body: completion(null, {}, {
          tool_calls: [{ id: "call_1", type: "function", function: { name: "get_weather", arguments: '{"city":"Hanoi"}' } }],
        }),
      },
      { body: completion("It is sunny in Hanoi.", { id: "chatcmpl-2" }) },
    ]);
    const agent = new Agent({ name: "weather", model: model(fetchImpl), tools: [weather] });
    const result = await new Runner({ tracingDisabled: true }).run(agent, "Weather in Hanoi?");
    expect(seen).toEqual(["Hanoi"]);
    expect(result.finalOutput).toBe("It is sunny in Hanoi.");
    expect(calls[0]!.body.tools[0].function.name).toBe("get_weather");
    const second = calls[1]!.body.messages;
    expect(second.some((x: any) => x.role === "assistant" && Array.isArray(x.tool_calls))).toBe(true);
    expect(second.some((x: any) => x.role === "tool" && x.tool_call_id === "call_1" && x.content === "sunny in Hanoi")).toBe(
      true,
    );
  });

  it("runs structured output end to end", async () => {
    const { fetchImpl, calls } = jsonFetch([{ body: completion('{"city":"Hanoi","temp":30}') }]);
    const agent = new Agent({
      name: "extract",
      model: model(fetchImpl),
      outputType: z.object({ city: z.string(), temp: z.number() }),
    });
    const result = await new Runner({ tracingDisabled: true }).run(agent, "Hanoi weather");
    expect(result.finalOutput).toEqual({ city: "Hanoi", temp: 30 });
    expect(calls[0]!.body.response_format.type).toBe("json_schema");
  });

  it("resolves model names through the provider and streams", async () => {
    const { receipt } = makeSignedReceipt();
    const { calls, fetchImpl } = sseFetch([
      chunk({ content: "Str" }),
      chunk({ content: "eamed" }),
      chunk({}, { idemcore_receipt: receipt }, "stop"),
      "[DONE]",
    ]);
    const provider = new IdemcoreModelProvider({ apiKey: TEST_KEY, fetch: fetchImpl });
    const agent = new Agent({ name: "streamer", model: "idemcore/qwen3-vl-30b-a3b-fp8" });
    const result = await new Runner({ tracingDisabled: true, modelProvider: provider }).run(agent, "Hi", {
      stream: true,
    });
    let text = "";
    for await (const event of result) {
      if (event.type === "raw_model_stream_event" && event.data.type === "output_text_delta") text += event.data.delta;
    }
    await result.completed;
    expect(text).toBe("Streamed");
    expect(result.finalOutput).toBe("Streamed");
    expect(calls[0]!.body.model).toBe("qwen3-vl-30b-a3b-fp8");
    expect(calls[0]!.body.stream).toBe(true);
    expect(provider.receipts).toHaveLength(1);
    const last = result.rawResponses[result.rawResponses.length - 1]!;
    expect(verifyReceipt(last).valid).toBe(true);
  });

  it("runs streamed tool calling end to end", async () => {
    const weather = tool({
      name: "get_weather",
      description: "Get the weather for a city",
      parameters: z.object({ city: z.string() }),
      execute: async ({ city }) => "rainy in " + city,
    });
    let n = 0;
    const calls: Call[] = [];
    const fetchImpl = async (url: string, init?: RequestInit) => {
      calls.push({ url, init: init ?? {}, body: JSON.parse(String(init?.body ?? "{}")) });
      n++;
      const events =
        n === 1
          ? [
              chunk({ tool_calls: [{ index: 0, id: "call_s", type: "function", function: { name: "get_weather", arguments: '{"city":' } }] }),
              chunk({ tool_calls: [{ index: 0, function: { arguments: '"Hue"}' } }] }),
              chunk({}, {}, "tool_calls"),
              "[DONE]",
            ]
          : [chunk({ content: "Rainy in Hue." }), "[DONE]"];
      const text = events.map((e) => "data: " + e + "\n\n").join("");
      return new Response(text, { status: 200, headers: { "content-type": "text/event-stream" } });
    };
    const agent = new Agent({ name: "weather", model: model(fetchImpl), tools: [weather] });
    const result = await new Runner({ tracingDisabled: true }).run(agent, "Weather in Hue?", { stream: true });
    for await (const _ of result) {
      // drain
    }
    await result.completed;
    expect(result.finalOutput).toBe("Rainy in Hue.");
    expect(calls).toHaveLength(2);
  });
});

describe("errors", () => {
  it("raises IdemcoreAPIError on HTTP errors", async () => {
    const { fetchImpl } = jsonFetch([{ status: 429, body: { error: { message: "rate limited" } } }]);
    const err = await model(fetchImpl)
      .getResponse(request())
      .catch((e) => e);
    expect(err).toBeInstanceOf(IdemcoreAPIError);
    expect(err.status).toBe(429);
    expect(err.message).toMatch(/429/);
  });

  it("raises IdemcoreAPIError on invalid JSON", async () => {
    const { fetchImpl } = jsonFetch([{ raw: "not json" }]);
    await expect(model(fetchImpl).getResponse(request())).rejects.toThrow(/not valid JSON/);
  });

  it("raises IdemcoreAPIError when fetch rejects", async () => {
    const m = new IdemcoreModel({
      apiKey: TEST_KEY,
      fetch: async () => {
        throw new Error("network down");
      },
    });
    await expect(m.getResponse(request())).rejects.toThrow(/network down/);
  });

  it("raises on HTTP errors while streaming", async () => {
    const { fetchImpl } = jsonFetch([{ status: 500, body: { error: "boom" } }]);
    await expect(collect(model(fetchImpl).getStreamedResponse(request()))).rejects.toBeInstanceOf(IdemcoreAPIError);
  });
});
