import { describe, expect, it } from "vitest";
import { generateKeyPairSync, sign as cryptoSign, createPublicKey } from "node:crypto";
import { AIMessage, HumanMessage, SystemMessage, ToolMessage } from "@langchain/core/messages";
import { tool } from "@langchain/core/tools";
import { z } from "zod";

import {
  ChatIdemcore,
  ReceiptLedger,
  canonicalReceiptBytes,
  computeReceiptSha256,
  convertMessagesToOpenAI,
  verifyReceipt,
  IDEMCORE_MODELS,
} from "../src/index.js";

const TEST_KEY = "test-key-not-a-secret";
const FENCE = "\x60\x60\x60";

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

function completion(content: string | null = "Hello", extra: Record<string, unknown> = {}, message: Record<string, unknown> = {}) {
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

function jsonFetch(responses: Array<{ body?: unknown; status?: number; headers?: Record<string, string>; raw?: string }>) {
  const calls: Call[] = [];
  const queue = [...responses];
  const fetchImpl = async (url: string, init?: RequestInit) => {
    calls.push({ url, init: init ?? {}, body: JSON.parse(String(init?.body ?? "{}")) });
    const next = queue.length > 1 ? queue.shift()! : queue[0]!;
    const status = next.status ?? 200;
    const text = next.raw ?? JSON.stringify(next.body);
    return new Response(text, {
      status,
      headers: { "content-type": "application/json", ...(next.headers ?? {}) },
    });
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

function model(fetchImpl: any, fields: Record<string, unknown> = {}) {
  return new ChatIdemcore({ apiKey: TEST_KEY, fetch: fetchImpl, ...fields });
}

describe("configuration", () => {
  it("defaults to the default model and base URL", async () => {
    const { calls, fetchImpl } = jsonFetch([{ body: completion() }]);
    const llm = model(fetchImpl);
    await llm.invoke("hi");
    expect(calls[0]!.url).toBe("https://api.idemcore.net/v1/chat/completions");
    expect(calls[0]!.body.model).toBe("qwen3-30b-a3b-fp8");
    expect(llm._llmType()).toBe("idemcore");
  });

  it("reads api key and base url from the environment", async () => {
    const prevKey = process.env.IDEMCORE_API_KEY;
    const prevUrl = process.env.IDEMCORE_BASE_URL;
    process.env.IDEMCORE_API_KEY = "env-key";
    process.env.IDEMCORE_BASE_URL = "https://example.test/v1/";
    try {
      const { calls, fetchImpl } = jsonFetch([{ body: completion() }]);
      await new ChatIdemcore({ fetch: fetchImpl }).invoke("hi");
      expect(calls[0]!.url).toBe("https://example.test/v1/chat/completions");
      expect((calls[0]!.init.headers as Record<string, string>).authorization).toBe("Bearer env-key");
    } finally {
      if (prevKey === undefined) delete process.env.IDEMCORE_API_KEY;
      else process.env.IDEMCORE_API_KEY = prevKey;
      if (prevUrl === undefined) delete process.env.IDEMCORE_BASE_URL;
      else process.env.IDEMCORE_BASE_URL = prevUrl;
    }
  });

  it("fails clearly when no api key is configured", async () => {
    const prevKey = process.env.IDEMCORE_API_KEY;
    delete process.env.IDEMCORE_API_KEY;
    try {
      const { fetchImpl } = jsonFetch([{ body: completion() }]);
      await expect(new ChatIdemcore({ fetch: fetchImpl }).invoke("hi")).rejects.toThrow(/Missing Idemcore API key/);
    } finally {
      if (prevKey !== undefined) process.env.IDEMCORE_API_KEY = prevKey;
    }
  });

  for (const m of IDEMCORE_MODELS) {
    it("supports model " + m + " with temperature 0", async () => {
      const { calls, fetchImpl } = jsonFetch([{ body: completion() }]);
      await model(fetchImpl, { model: m, temperature: 0.9 }).invoke("hi", { temperature: 0.5 } as any);
      expect(calls[0]!.body.model).toBe(m);
      expect(calls[0]!.body.temperature).toBe(0);
    });
  }

  it("passes maxTokens and stop sequences", async () => {
    const { calls, fetchImpl } = jsonFetch([{ body: completion() }]);
    await model(fetchImpl, { maxTokens: 64 }).invoke("hi", { stop: ["END"] });
    expect(calls[0]!.body.max_tokens).toBe(64);
    expect(calls[0]!.body.stop).toEqual(["END"]);
  });
});

describe("messages", () => {
  it("maps system, human, ai with tool calls, and tool results", () => {
    const out = convertMessagesToOpenAI([
      new SystemMessage("sys"),
      new HumanMessage("hello"),
      new AIMessage({
        content: "",
        tool_calls: [{ id: "call_1", name: "lookup", args: { q: "x" }, type: "tool_call" }],
      }),
      new ToolMessage({ content: "result", tool_call_id: "call_1" }),
      new AIMessage("done"),
    ]);
    expect(out).toEqual([
      { role: "system", content: "sys" },
      { role: "user", content: "hello" },
      {
        role: "assistant",
        content: null,
        tool_calls: [{ id: "call_1", type: "function", function: { name: "lookup", arguments: '{"q":"x"}' } }],
      },
      { role: "tool", tool_call_id: "call_1", content: "result" },
      { role: "assistant", content: "done" },
    ]);
  });

  it("returns text, usage_metadata and response metadata", async () => {
    const { fetchImpl } = jsonFetch([{ body: completion("Hi there") }]);
    const msg = await model(fetchImpl).invoke("hi");
    expect(msg.content).toBe("Hi there");
    expect(msg.usage_metadata).toEqual({ input_tokens: 11, output_tokens: 7, total_tokens: 18 });
    expect(msg.response_metadata.finish_reason).toBe("stop");
    expect(msg.response_metadata.id).toBe("chatcmpl-1");
    expect(msg.response_metadata.idemcore_receipt).toBeUndefined();
  });

  it("handles multipart content responses", async () => {
    const { fetchImpl } = jsonFetch([
      { body: completion(null, {}, { content: [{ type: "text", text: "a" }, { type: "text", text: "b" }] }) },
    ]);
    const msg = await model(fetchImpl).invoke("hi");
    expect(msg.content).toBe("ab");
  });
});

describe("tools", () => {
  const toolCallBody = completion(null, {}, {
    tool_calls: [
      { id: "call_1", type: "function", function: { name: "get_weather", arguments: '{"city":"Hanoi"}' } },
    ],
  });

  it("bindTools sends OpenAI tool definitions for StructuredTool and OpenAI inputs", async () => {
    const weather = tool(async ({ city }: { city: string }) => "sunny " + city, {
      name: "get_weather",
      description: "Get weather",
      schema: z.object({ city: z.string() }),
    });
    for (const t of [
      weather,
      { type: "function", function: { name: "get_weather", parameters: { type: "object", properties: {} } } },
    ]) {
      const { calls, fetchImpl } = jsonFetch([{ body: toolCallBody }]);
      const bound = model(fetchImpl).bindTools([t as any]);
      const msg = (await bound.invoke("weather?")) as AIMessage;
      const sent = calls[0]!.body.tools;
      expect(sent).toHaveLength(1);
      expect(sent[0].type).toBe("function");
      expect(sent[0].function.name).toBe("get_weather");
      expect(msg.tool_calls).toEqual([
        { id: "call_1", name: "get_weather", args: { city: "Hanoi" }, type: "tool_call" },
      ]);
    }
  });

  it("passes tool_choice, mapping any to required and names to function choice", async () => {
    const t = { type: "function", function: { name: "get_weather", parameters: { type: "object" } } };
    let f = jsonFetch([{ body: toolCallBody }]);
    await model(f.fetchImpl).bindTools([t], { tool_choice: "any" }).invoke("x");
    expect(f.calls[0]!.body.tool_choice).toBe("required");
    f = jsonFetch([{ body: toolCallBody }]);
    await model(f.fetchImpl).bindTools([t], { tool_choice: "get_weather" }).invoke("x");
    expect(f.calls[0]!.body.tool_choice).toEqual({ type: "function", function: { name: "get_weather" } });
    f = jsonFetch([{ body: toolCallBody }]);
    await model(f.fetchImpl).bindTools([t], { tool_choice: "auto" }).invoke("x");
    expect(f.calls[0]!.body.tool_choice).toBe("auto");
  });

  it("round-trips a tool result back to the model", async () => {
    const { calls, fetchImpl } = jsonFetch([{ body: toolCallBody }, { body: completion("It is sunny.") }]);
    const llm = model(fetchImpl);
    const bound = llm.bindTools([
      { type: "function", function: { name: "get_weather", parameters: { type: "object" } } },
    ]);
    const first = (await bound.invoke([new HumanMessage("weather?")])) as AIMessage;
    const second = (await bound.invoke([
      new HumanMessage("weather?"),
      first,
      new ToolMessage({ content: "sunny", tool_call_id: first.tool_calls![0]!.id! }),
    ])) as AIMessage;
    expect(second.content).toBe("It is sunny.");
    const msgs = calls[1]!.body.messages;
    expect(msgs[1].tool_calls[0].function.name).toBe("get_weather");
    expect(msgs[2]).toEqual({ role: "tool", tool_call_id: "call_1", content: "sunny" });
  });

  it("records malformed tool arguments as invalid tool calls", async () => {
    const { fetchImpl } = jsonFetch([
      {
        body: completion(null, {}, {
          tool_calls: [{ id: "c", type: "function", function: { name: "f", arguments: "{bad" } }],
        }),
      },
    ]);
    const msg = await model(fetchImpl).invoke("x");
    expect(msg.tool_calls ?? []).toHaveLength(0);
    expect(msg.invalid_tool_calls).toHaveLength(1);
  });
});

describe("withStructuredOutput", () => {
  const schema = z.object({ name: z.string(), age: z.number() });
  const argsBody = completion(null, {}, {
    tool_calls: [{ id: "c1", type: "function", function: { name: "extract", arguments: '{"name":"Lan","age":30}' } }],
  });

  it("parses a Zod schema through forced tool calling", async () => {
    const { calls, fetchImpl } = jsonFetch([{ body: argsBody }]);
    const out = await model(fetchImpl).withStructuredOutput(schema).invoke("Lan is 30");
    expect(out).toEqual({ name: "Lan", age: 30 });
    expect(calls[0]!.body.tools[0].function.name).toBe("extract");
    expect(calls[0]!.body.tools[0].function.parameters.properties).toHaveProperty("age");
    expect(calls[0]!.body.tool_choice).toEqual({ type: "function", function: { name: "extract" } });
    expect(calls[0]!.body.temperature).toBe(0);
  });

  it("parses a JSON schema and uses its title as the tool name", async () => {
    const jsonSchema = {
      title: "Person",
      type: "object",
      properties: { name: { type: "string" }, age: { type: "number" } },
      required: ["name", "age"],
    };
    const { calls, fetchImpl } = jsonFetch([
      {
        body: completion(null, {}, {
          tool_calls: [
            { id: "c1", type: "function", function: { name: "Person", arguments: '{"name":"Lan","age":30}' } },
          ],
        }),
      },
    ]);
    const out = await model(fetchImpl).withStructuredOutput(jsonSchema).invoke("Lan is 30");
    expect(out).toEqual({ name: "Lan", age: 30 });
    expect(calls[0]!.body.tools[0].function.name).toBe("Person");
    expect(calls[0]!.body.tools[0].function.parameters.title).toBeUndefined();
  });

  it("returns raw and parsed with includeRaw", async () => {
    const { fetchImpl } = jsonFetch([{ body: argsBody }]);
    const out = (await model(fetchImpl)
      .withStructuredOutput(schema, { includeRaw: true })
      .invoke("Lan is 30")) as { raw: AIMessage; parsed: unknown };
    expect(out.parsed).toEqual({ name: "Lan", age: 30 });
    expect(AIMessage.isInstance(out.raw)).toBe(true);
  });

  it("falls back to JSON content when no tool call is returned", async () => {
    const { fetchImpl } = jsonFetch([{ body: completion(FENCE + 'json\n{"name":"Bo","age":4}\n' + FENCE) }]);
    const out = await model(fetchImpl).withStructuredOutput({ type: "object", properties: {} }).invoke("x");
    expect(out).toEqual({ name: "Bo", age: 4 });
  });

  it("supports jsonMode", async () => {
    const { calls, fetchImpl } = jsonFetch([{ body: completion('{"name":"Bo","age":4}') }]);
    const out = await model(fetchImpl).withStructuredOutput(schema, { method: "jsonMode" }).invoke("x");
    expect(out).toEqual({ name: "Bo", age: 4 });
    expect(calls[0]!.body.tools).toBeUndefined();
  });
});

describe("streaming", () => {
  it("streams text chunks and attaches usage and receipt metadata", async () => {
    const { receipt } = makeSignedReceipt();
    const events = [
      JSON.stringify({ id: "s1", model: "qwen3-30b-a3b-fp8", choices: [{ index: 0, delta: { role: "assistant", content: "" } }] }),
      JSON.stringify({ id: "s1", choices: [{ index: 0, delta: { content: "Hel" } }] }),
      JSON.stringify({ id: "s1", choices: [{ index: 0, delta: { content: "lo" } }] }),
      JSON.stringify({ id: "s1", choices: [{ index: 0, delta: {}, finish_reason: "stop" }] }),
      JSON.stringify({ id: "s1", choices: [], usage: { prompt_tokens: 3, completion_tokens: 2, total_tokens: 5 }, idemcore_receipt: receipt }),
      "[DONE]",
    ];
    const { calls, fetchImpl } = sseFetch(events);
    const llm = model(fetchImpl);
    const chunks = [];
    for await (const c of await llm.stream("hi")) chunks.push(c);
    expect(chunks.map((c) => c.content).join("")).toBe("Hello");
    const last = chunks[chunks.length - 1]!;
    expect(last.usage_metadata).toEqual({ input_tokens: 3, output_tokens: 2, total_tokens: 5 });
    expect((last.response_metadata.idemcore_receipt as any).receipt).toEqual(receipt);
    expect(verifyReceipt(last).valid).toBe(true);
    expect(calls[0]!.body.stream).toBe(true);
    expect(calls[0]!.body.temperature).toBe(0);
    expect(llm.receipts).toHaveLength(1);
  });

  it("streams tool call chunks that aggregate into tool calls", async () => {
    const events = [
      JSON.stringify({ id: "s2", choices: [{ index: 0, delta: { tool_calls: [{ index: 0, id: "call_9", type: "function", function: { name: "get_weather", arguments: "" } }] } }] }),
      JSON.stringify({ id: "s2", choices: [{ index: 0, delta: { tool_calls: [{ index: 0, function: { arguments: '{"city":' } }] } }] }),
      JSON.stringify({ id: "s2", choices: [{ index: 0, delta: { tool_calls: [{ index: 0, function: { arguments: '"Hue"}' } }] } }] }),
      JSON.stringify({ id: "s2", choices: [{ index: 0, delta: {}, finish_reason: "tool_calls" }] }),
      "[DONE]",
    ];
    const { fetchImpl } = sseFetch(events, {}, 3);
    const llm = model(fetchImpl).bindTools([
      { type: "function", function: { name: "get_weather", parameters: { type: "object" } } },
    ]);
    let agg: any;
    for await (const c of await llm.stream("weather")) agg = agg ? agg.concat(c) : c;
    expect(agg.tool_calls).toEqual([
      { id: "call_9", name: "get_weather", args: { city: "Hue" }, type: "tool_call" },
    ]);
  });
});

describe("receipts", () => {
  it("attaches the receipt to response_metadata and records it in the ledger", async () => {
    const { receipt } = makeSignedReceipt();
    const { fetchImpl } = jsonFetch([{ body: completion("ok", { idemcore_receipt: receipt }) }]);
    const llm = model(fetchImpl);
    const msg = await llm.invoke("hi");
    const meta = msg.response_metadata.idemcore_receipt as any;
    expect(meta.receipt).toEqual(receipt);
    expect(meta.receiptSha256).toBe(computeReceiptSha256(receipt));
    expect(llm.lastReceipt).toEqual(receipt);
    expect(llm.lastReceiptEntry?.responseId).toBe("chatcmpl-1");
    expect(llm.receiptEntries).toHaveLength(1);
    expect(verifyReceipt(msg).valid).toBe(true);
    llm.clearReceipts();
    expect(llm.receipts).toEqual([]);
    expect(llm.lastReceipt).toBeNull();
  });

  it("reads a receipt from response headers", async () => {
    const { receipt } = makeSignedReceipt();
    const { fetchImpl } = jsonFetch([
      { body: completion("ok"), headers: { "x-idemcore-receipt": JSON.stringify(receipt) } },
    ]);
    const msg = await model(fetchImpl).invoke("hi");
    expect((msg.response_metadata.idemcore_receipt as any).receipt).toEqual(receipt);
  });

  it("shares a provided ledger and returns copies", () => {
    const ledger = new ReceiptLedger();
    const llm = new ChatIdemcore({ apiKey: TEST_KEY, receiptLedger: ledger });
    const entry = ledger.record({ a: 1, nested: { b: 2 } });
    entry.receipt.a = 99;
    expect(llm.lastReceipt).toEqual({ a: 1, nested: { b: 2 } });
    const copy = llm.receipts[0]!;
    (copy.nested as any).b = 5;
    expect(llm.receipts[0]).toEqual({ a: 1, nested: { b: 2 } });
    expect(ledger.size).toBe(1);
  });

  it("verifies a valid signature and detects tampering", () => {
    const { receipt } = makeSignedReceipt();
    const ok = verifyReceipt(receipt);
    expect(ok.valid).toBe(true);
    expect(ok.reason).toBe("ok");
    expect(ok.keyId).toBe("ed25519-test-key");
    expect(verifyReceipt(receipt, { expectedSha256: computeReceiptSha256(receipt) }).valid).toBe(true);

    const tampered = { ...receipt, output_preview: "changed" };
    expect(verifyReceipt(tampered).reason).toBe("invalid_signature");
    expect(verifyReceipt(receipt, { expectedSha256: "00".repeat(32) }).reason).toBe("sha256_mismatch");
  });

  it("reports missing receipt, signature and public key", () => {
    const { receipt } = makeSignedReceipt();
    expect(verifyReceipt(null).reason).toBe("missing_receipt");
    expect(verifyReceipt({}).reason).toBe("missing_receipt");
    const { signature: _s, ...noSig } = receipt;
    expect(verifyReceipt(noSig).reason).toBe("missing_signature");
    const { public_key: _p, ...noKey } = receipt;
    expect(verifyReceipt(noKey).reason).toBe("missing_public_key");
    expect(verifyReceipt({ ...receipt, signature: "zz" }).reason).toBe("invalid_signature_encoding");
  });

  it("accepts an explicit PEM or raw public key and metadata wrappers", () => {
    const { receipt, publicKey, rawPub } = makeSignedReceipt();
    const pem = publicKey.export({ format: "pem", type: "spki" }).toString();
    const noKey = receipt;
    expect(verifyReceipt(noKey, { publicKey: pem }).valid).toBe(true);
    expect(verifyReceipt(noKey, { publicKey: rawPub }).valid).toBe(true);
    expect(verifyReceipt(noKey, { publicKey: createPublicKey(pem) }).valid).toBe(true);
    const sha = computeReceiptSha256(receipt);
    expect(verifyReceipt({ receipt, receiptSha256: sha }).valid).toBe(true);
    expect(verifyReceipt({ idemcore_receipt: { receipt, receiptSha256: sha } }).valid).toBe(true);
    expect(verifyReceipt({ response_metadata: { idemcore_receipt: { receipt, receiptSha256: "ff".repeat(32) } } }).reason).toBe(
      "sha256_mismatch",
    );
  });

  it("canonicalizes with sorted keys and without the signature", () => {
    const bytes = new TextDecoder().decode(canonicalReceiptBytes({ b: 2, a: [1, { d: "x", c: null }], signature: "s" }));
    expect(bytes).toBe('{"a":[1,{"c":null,"d":"x"}],"b":2}');
  });
});

describe("errors", () => {
  it("raises IdemcoreAPIError on HTTP errors", async () => {
    const { fetchImpl } = jsonFetch([{ status: 401, body: { error: "unauthorized" } }]);
    await expect(model(fetchImpl).invoke("hi")).rejects.toMatchObject({ name: "IdemcoreAPIError", status: 401 });
  });

  it("raises IdemcoreAPIError on invalid JSON bodies", async () => {
    const { fetchImpl } = jsonFetch([{ raw: "not json" }]);
    await expect(model(fetchImpl).invoke("hi")).rejects.toThrow(/not valid JSON/);
  });

  it("wraps network failures", async () => {
    const fetchImpl = async () => {
      throw new Error("socket closed");
    };
    await expect(model(fetchImpl).invoke("hi")).rejects.toThrow(/socket closed/);
  });

  it("raises on HTTP errors while streaming", async () => {
    const fetchImpl = async () => new Response("nope", { status: 500 });
    await expect(model(fetchImpl).stream("hi")).rejects.toMatchObject({ status: 500 });
  });
});
