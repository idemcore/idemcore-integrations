import { describe, expect, it } from "vitest";
import { generateKeyPairSync, sign as cryptoSign } from "node:crypto";
import type { BaseTool, ChatMessage, ChatResponseChunk } from "@llamaindex/core/llms";

import {
  IdemcoreLLM,
  ReceiptLedger,
  canonicalReceiptBytes,
  computeReceiptSha256,
  convertMessagesToOpenAI,
  verifyReceipt,
  IDEMCORE_MODELS,
  type IdemcoreMessageOptions,
} from "../src/index.js";

const TEST_KEY = "test-key-not-a-secret";

type Call = { url: string; init: RequestInit; body: Record<string, any> };
type Msg = ChatMessage<IdemcoreMessageOptions>;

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

function llm(fetchImpl: any, fields: Record<string, unknown> = {}) {
  return new IdemcoreLLM({ apiKey: TEST_KEY, fetch: fetchImpl, ...fields });
}

async function collect(stream: AsyncIterable<ChatResponseChunk<IdemcoreMessageOptions>>) {
  const out: ChatResponseChunk<IdemcoreMessageOptions>[] = [];
  for await (const c of stream) out.push(c);
  return out;
}

const user = (content: string): Msg => ({ role: "user", content });

describe("configuration", () => {
  it("defaults to the default model and base URL", async () => {
    const { calls, fetchImpl } = jsonFetch([{ body: completion() }]);
    const model = llm(fetchImpl);
    await model.chat({ messages: [user("hi")] });
    expect(calls[0]!.url).toBe("https://api.idemcore.net/v1/chat/completions");
    expect(calls[0]!.body.model).toBe("qwen3-30b-a3b-fp8");
    expect((calls[0]!.init.headers as Record<string, string>).authorization).toBe("Bearer " + TEST_KEY);
    expect(model.supportToolCall).toBe(true);
  });

  it("reads api key and base url from the environment", async () => {
    const prevKey = process.env.IDEMCORE_API_KEY;
    const prevUrl = process.env.IDEMCORE_BASE_URL;
    process.env.IDEMCORE_API_KEY = "env-key";
    process.env.IDEMCORE_BASE_URL = "https://example.test/v1/";
    try {
      const { calls, fetchImpl } = jsonFetch([{ body: completion() }]);
      await new IdemcoreLLM({ fetch: fetchImpl }).chat({ messages: [user("hi")] });
      expect(calls[0]!.url).toBe("https://example.test/v1/chat/completions");
      expect((calls[0]!.init.headers as Record<string, string>).authorization).toBe("Bearer env-key");
    } finally {
      if (prevKey === undefined) delete process.env.IDEMCORE_API_KEY;
      else process.env.IDEMCORE_API_KEY = prevKey;
      if (prevUrl === undefined) delete process.env.IDEMCORE_BASE_URL;
      else process.env.IDEMCORE_BASE_URL = prevUrl;
    }
  });

  it("accepts a baseUrl override and a full endpoint URL", async () => {
    const { calls, fetchImpl } = jsonFetch([{ body: completion() }]);
    await llm(fetchImpl, { baseUrl: "https://example.test/v1/chat/completions" }).chat({ messages: [user("hi")] });
    expect(calls[0]!.url).toBe("https://example.test/v1/chat/completions");
  });

  it("fails clearly when no api key is configured", async () => {
    const prevKey = process.env.IDEMCORE_API_KEY;
    delete process.env.IDEMCORE_API_KEY;
    try {
      const { fetchImpl } = jsonFetch([{ body: completion() }]);
      await expect(new IdemcoreLLM({ fetch: fetchImpl }).chat({ messages: [user("hi")] })).rejects.toThrow(
        /Missing Idemcore API key/,
      );
    } finally {
      if (prevKey !== undefined) process.env.IDEMCORE_API_KEY = prevKey;
    }
  });

  for (const m of IDEMCORE_MODELS) {
    it("supports model " + m + " with temperature 0", async () => {
      const { calls, fetchImpl } = jsonFetch([{ body: completion() }]);
      const model = llm(fetchImpl, { model: m, temperature: 0.9 });
      await model.chat({ messages: [user("hi")], additionalChatOptions: { temperature: 0.5 } });
      expect(calls[0]!.body.model).toBe(m);
      expect(calls[0]!.body.temperature).toBe(0);
      expect(model.metadata.temperature).toBe(0);
      expect(model.metadata.model).toBe(m);
    });
  }

  it("forces temperature 0 even when extraBody sets a temperature", async () => {
    const { calls, fetchImpl } = jsonFetch([{ body: completion() }]);
    await llm(fetchImpl).chat({
      messages: [user("hi")],
      additionalChatOptions: { extraBody: { temperature: 1.7, top_k: 5 } },
    });
    expect(calls[0]!.body.temperature).toBe(0);
    expect(calls[0]!.body.top_k).toBe(5);
  });

  it("passes max tokens and stop sequences", async () => {
    const { calls, fetchImpl } = jsonFetch([{ body: completion() }]);
    await llm(fetchImpl, { maxTokens: 64 }).chat({
      messages: [user("hi")],
      additionalChatOptions: { stop: ["END"] },
    });
    expect(calls[0]!.body.max_tokens).toBe(64);
    expect(calls[0]!.body.stop).toEqual(["END"]);
  });
});

describe("chat", () => {
  it("returns the assistant message, raw payload and token usage", async () => {
    const { calls, fetchImpl } = jsonFetch([{ body: completion("Xin chao") }]);
    const res = await llm(fetchImpl).chat({
      messages: [{ role: "system", content: "Be brief." }, user("hi")],
    });
    expect(res.message.role).toBe("assistant");
    expect(res.message.content).toBe("Xin chao");
    expect((res.raw as any).usage).toEqual({ prompt_tokens: 11, completion_tokens: 7, total_tokens: 18 });
    expect((res.message.options as any).usage.total_tokens).toBe(18);
    expect((res.message.options as any).finish_reason).toBe("stop");
    expect(calls[0]!.body.messages).toEqual([
      { role: "system", content: "Be brief." },
      { role: "user", content: "hi" },
    ]);
    expect(calls[0]!.body.stream).toBe(false);
  });

  it("maps multimodal text parts to text", async () => {
    const { calls, fetchImpl } = jsonFetch([{ body: completion() }]);
    await llm(fetchImpl).chat({
      messages: [{ role: "user", content: [{ type: "text", text: "a" }, { type: "text", text: "b" }] }],
    });
    expect(calls[0]!.body.messages[0].content).toEqual([
      { type: "text", text: "a" },
      { type: "text", text: "b" },
    ]);
  });
});

describe("streaming chat", () => {
  it("streams deltas and attaches usage and receipt on the final chunk", async () => {
    const { receipt } = makeSignedReceipt();
    const events = [
      JSON.stringify({ id: "c1", model: "qwen3-30b-a3b-fp8", choices: [{ delta: { role: "assistant" } }] }),
      JSON.stringify({ id: "c1", choices: [{ delta: { content: "Hel" } }] }),
      JSON.stringify({ id: "c1", choices: [{ delta: { content: "lo" } }] }),
      JSON.stringify({ id: "c1", choices: [{ delta: {}, finish_reason: "stop" }] }),
      JSON.stringify({ id: "c1", choices: [], usage: { prompt_tokens: 3, completion_tokens: 2, total_tokens: 5 }, idemcore_receipt: receipt }),
      "[DONE]",
    ];
    const { calls, fetchImpl } = sseFetch(events);
    const model = llm(fetchImpl);
    const chunks = await collect(await model.chat({ messages: [user("hi")], stream: true }));
    expect(calls[0]!.body.stream).toBe(true);
    expect(calls[0]!.body.temperature).toBe(0);
    expect(chunks.map((c) => c.delta).join("")).toBe("Hello");
    const last = chunks[chunks.length - 1]!;
    expect((last.options as any).usage.total_tokens).toBe(5);
    expect((last.options as any).idemcore_receipt.receipt).toEqual(receipt);
    expect((last.raw as any).idemcore_receipt.receiptSha256).toBe(computeReceiptSha256(receipt));
    expect(verifyReceipt(last).valid).toBe(true);
    expect(model.receipts).toHaveLength(1);
  });

  it("reads a receipt from response headers when streaming", async () => {
    const { receipt } = makeSignedReceipt();
    const events = [JSON.stringify({ id: "c1", choices: [{ delta: { content: "ok" } }] }), "[DONE]"];
    const { fetchImpl } = sseFetch(events, {
      "x-idemcore-receipt": Buffer.from(JSON.stringify(receipt)).toString("base64url"),
    });
    const chunks = await collect(await llm(fetchImpl).chat({ messages: [user("hi")], stream: true }));
    expect(verifyReceipt(chunks[chunks.length - 1]).valid).toBe(true);
  });
});

describe("complete", () => {
  it("completes a prompt without streaming", async () => {
    const { receipt } = makeSignedReceipt();
    const { calls, fetchImpl } = jsonFetch([{ body: completion("Answer", { idemcore_receipt: receipt }) }]);
    const res = await llm(fetchImpl).complete({ prompt: "Question" });
    expect(res.text).toBe("Answer");
    expect(calls[0]!.body.messages).toEqual([{ role: "user", content: "Question" }]);
    expect(verifyReceipt({ raw: res.raw }).valid).toBe(true);
  });

  it("completes a prompt with streaming", async () => {
    const events = [
      JSON.stringify({ id: "c1", choices: [{ delta: { content: "A" } }] }),
      JSON.stringify({ id: "c1", choices: [{ delta: { content: "B" }, finish_reason: "stop" }] }),
      "[DONE]",
    ];
    const { calls, fetchImpl } = sseFetch(events);
    const stream = await llm(fetchImpl).complete({ prompt: "Q", stream: true });
    let text = "";
    for await (const c of stream) text += c.text;
    expect(text).toBe("AB");
    expect(calls[0]!.body.stream).toBe(true);
    expect(calls[0]!.body.temperature).toBe(0);
  });
});

const weatherTool: BaseTool = {
  metadata: {
    name: "get_weather",
    description: "Get the weather for a city",
    parameters: { type: "object", properties: { city: { type: "string" } }, required: ["city"] },
  },
  call: ({ city }: { city: string }) => "sunny in " + city,
};

describe("tool calling", () => {
  it("maps tools to OpenAI function tools and returns tool calls", async () => {
    const { calls, fetchImpl } = jsonFetch([
      {
        body: completion(null, {}, {
          tool_calls: [
            { id: "call_1", type: "function", function: { name: "get_weather", arguments: '{"city":"Hanoi"}' } },
          ],
        }),
      },
    ]);
    const res = await llm(fetchImpl).chat({
      messages: [user("Weather in Hanoi?")],
      tools: [weatherTool],
      additionalChatOptions: { toolChoice: "auto" },
    });
    expect(calls[0]!.body.tools).toEqual([
      {
        type: "function",
        function: {
          name: "get_weather",
          description: "Get the weather for a city",
          parameters: { type: "object", properties: { city: { type: "string" } }, required: ["city"] },
        },
      },
    ]);
    expect(calls[0]!.body.tool_choice).toBe("auto");
    expect((res.message.options as any).toolCall).toEqual([
      { id: "call_1", name: "get_weather", input: '{"city":"Hanoi"}' },
    ]);
  });

  it("runs a tool round trip through exec and maps tool results back", async () => {
    const { calls, fetchImpl } = jsonFetch([
      {
        body: completion(null, {}, {
          tool_calls: [
            { id: "call_1", type: "function", function: { name: "get_weather", arguments: '{"city":"Hanoi"}' } },
          ],
        }),
      },
      { body: completion("It is sunny in Hanoi.") },
    ]);
    const model = llm(fetchImpl);
    const exec = await model.exec({ messages: [user("Weather in Hanoi?")], tools: [weatherTool] });
    expect(exec.toolCalls).toEqual([{ id: "call_1", name: "get_weather", input: { city: "Hanoi" } }]);
    expect(exec.newMessages).toHaveLength(2);
    const followUp = await model.chat({ messages: [user("Weather in Hanoi?"), ...exec.newMessages] });
    expect(followUp.message.content).toBe("It is sunny in Hanoi.");
    expect(calls[1]!.body.messages).toEqual([
      { role: "user", content: "Weather in Hanoi?" },
      {
        role: "assistant",
        content: null,
        tool_calls: [{ id: "call_1", type: "function", function: { name: "get_weather", arguments: '{"city":"Hanoi"}' } }],
      },
      { role: "tool", tool_call_id: "call_1", content: "sunny in Hanoi" },
    ]);
  });

  it("reassembles streamed tool-call deltas", async () => {
    const events = [
      JSON.stringify({
        id: "c1",
        choices: [{ delta: { tool_calls: [{ index: 0, id: "call_1", function: { name: "get_weather", arguments: '{"ci' } }] } }],
      }),
      JSON.stringify({
        id: "c1",
        choices: [{ delta: { tool_calls: [{ index: 0, function: { arguments: 'ty":"Hue"}' } }] } }],
      }),
      JSON.stringify({ id: "c1", choices: [{ delta: {}, finish_reason: "tool_calls" }] }),
      "[DONE]",
    ];
    const { fetchImpl } = sseFetch(events, {}, 5);
    const model = llm(fetchImpl);
    const chunks = await collect(await model.chat({ messages: [user("Weather?")], tools: [weatherTool], stream: true }));
    expect((chunks[0]!.options as any).toolCall[0].id).toBe("call_1");
    const last = chunks[chunks.length - 1]!;
    expect((last.options as any).toolCall).toEqual([{ id: "call_1", name: "get_weather", input: { city: "Hue" } }]);
    expect((last.options as any).finish_reason).toBe("tool_calls");
  });

  it("converts tool call and tool result messages", () => {
    const out = convertMessagesToOpenAI([
      { role: "assistant", content: "", options: { toolCall: [{ id: "c", name: "f", input: { a: 1 } }] } },
      { role: "user", content: "42", options: { toolResult: { id: "c", result: "42", isError: false } } },
      { role: "developer", content: "sys" },
    ]);
    expect(out[0]).toEqual({
      role: "assistant",
      content: null,
      tool_calls: [{ id: "c", type: "function", function: { name: "f", arguments: '{"a":1}' } }],
    });
    expect(out[1]).toEqual({ role: "tool", tool_call_id: "c", content: "42" });
    expect(out[2]).toEqual({ role: "system", content: "sys" });
  });
});

describe("receipts", () => {
  it("attaches the receipt and records it in the ledger", async () => {
    const { receipt } = makeSignedReceipt();
    const { fetchImpl } = jsonFetch([{ body: completion("Hello", { idemcore_receipt: receipt }) }]);
    const model = llm(fetchImpl);
    const res = await model.chat({ messages: [user("hi")] });
    const digest = computeReceiptSha256(receipt);
    expect((res.raw as any).idemcore_receipt).toEqual({ receipt, receiptSha256: digest });
    expect((res.message.options as any).idemcore_receipt).toEqual({ receipt, receiptSha256: digest });
    expect(model.lastReceipt).toEqual(receipt);
    expect(model.lastReceiptEntry?.responseId).toBe("chatcmpl-1");
    expect(model.receiptEntries).toHaveLength(1);
    expect(verifyReceipt(res).valid).toBe(true);
    model.clearReceipts();
    expect(model.receipts).toEqual([]);
    expect(model.lastReceipt).toBeNull();
  });

  it("uses a shared ledger when provided and reads receipts from headers", async () => {
    const { receipt } = makeSignedReceipt();
    const ledger = new ReceiptLedger();
    const { fetchImpl } = jsonFetch([
      { body: completion("Hello"), headers: { "x-idemcore-receipt": JSON.stringify(receipt) } },
    ]);
    const model = llm(fetchImpl, { receiptLedger: ledger });
    await model.chat({ messages: [user("hi")] });
    expect(ledger.size).toBe(1);
    expect(model.receiptLedger).toBe(ledger);
  });

  it("does not record anything when no receipt is returned", async () => {
    const { fetchImpl } = jsonFetch([{ body: completion("Hello") }]);
    const model = llm(fetchImpl);
    const res = await model.chat({ messages: [user("hi")] });
    expect((res.raw as any).idemcore_receipt).toBeUndefined();
    expect(model.receipts).toEqual([]);
  });

  it("verifies a valid receipt and rejects tampered or missing receipts", () => {
    const { receipt } = makeSignedReceipt();
    expect(verifyReceipt(receipt)).toMatchObject({ valid: true, reason: "ok", signatureVerified: true });
    const digest = computeReceiptSha256(receipt);
    expect(verifyReceipt({ receipt, receiptSha256: digest }).valid).toBe(true);
    expect(verifyReceipt({ receipt, receiptSha256: "00".repeat(32) })).toMatchObject({
      valid: false,
      reason: "sha256_mismatch",
    });
    const tampered = { ...receipt, output_preview: "changed" };
    expect(verifyReceipt(tampered)).toMatchObject({ valid: false, reason: "invalid_signature" });
    expect(verifyReceipt(null)).toMatchObject({ valid: false, reason: "missing_receipt" });
    const { signature: _s, ...unsigned } = receipt;
    expect(verifyReceipt(unsigned)).toMatchObject({ valid: false, reason: "missing_signature" });
    const other = generateKeyPairSync("ed25519").publicKey.export({ format: "der", type: "spki" }).subarray(-32);
    expect(verifyReceipt(receipt, { publicKey: other })).toMatchObject({ valid: false, reason: "invalid_signature" });
  });

  it("returns copies from the ledger", () => {
    const ledger = new ReceiptLedger();
    const r = { receipt_id: "x", a: 1 };
    ledger.record(r);
    const copy = ledger.lastReceipt!;
    copy.a = 2;
    expect(ledger.lastReceipt!.a).toBe(1);
  });
});

describe("errors", () => {
  it("raises IdemcoreAPIError on HTTP errors", async () => {
    const { fetchImpl } = jsonFetch([{ status: 401, body: { error: "unauthorized" } }]);
    await expect(llm(fetchImpl).chat({ messages: [user("hi")] })).rejects.toMatchObject({
      name: "IdemcoreAPIError",
      status: 401,
    });
  });

  it("raises IdemcoreAPIError on invalid JSON", async () => {
    const { fetchImpl } = jsonFetch([{ raw: "not json" }]);
    await expect(llm(fetchImpl).chat({ messages: [user("hi")] })).rejects.toThrow(/not valid JSON/);
  });

  it("raises IdemcoreAPIError when fetch fails", async () => {
    const failing = async () => {
      throw new Error("network down");
    };
    await expect(llm(failing).chat({ messages: [user("hi")] })).rejects.toThrow(/network down/);
  });

  it("raises IdemcoreAPIError on streaming HTTP errors", async () => {
    const { fetchImpl } = jsonFetch([{ status: 500, body: { error: "boom" } }]);
    await expect(llm(fetchImpl).chat({ messages: [user("hi")], stream: true })).rejects.toMatchObject({ status: 500 });
  });
});
