import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import type { LanguageModelV4FunctionTool, LanguageModelV4Prompt, LanguageModelV4StreamPart } from "@ai-sdk/provider";
import { verifyReceipt } from "@idemcore/sdk";
import { convertPromptWithTools, prepareCall } from "../src/convert.js";
import { createIdemcore } from "../src/provider.js";
import type { IdemcoreReceiptMetadata } from "../src/receipt.js";

const fixture = (name: string) => readFileSync(new URL(`./fixtures/${name}`, import.meta.url), "utf8");
const HANOI = "What is the weather in Hanoi right now?";
const TOOL_RESULT = { city: "Hanoi", temp_c: 24, condition: "light rain" };
const WEATHER: LanguageModelV4FunctionTool = {
  type: "function",
  name: "get_weather",
  description: "Get the current weather for a city.",
  inputSchema: { type: "object", properties: { city: { type: "string" } }, required: ["city"] },
};

type Sent = { url: string; headers: Record<string, string>; body: Record<string, any> };

function fakeFetch(responses: Array<string>, sent: Sent[], contentType = "application/json"): typeof fetch {
  return (async (url: string | URL | Request, init?: RequestInit) => {
    sent.push({ url: String(url), headers: init?.headers as Record<string, string>, body: JSON.parse(String(init?.body)) });
    const next = responses.shift()!;
    return new Response(next, { status: 200, headers: { "content-type": contentType } });
  }) as typeof fetch;
}

function userPrompt(text: string): LanguageModelV4Prompt {
  return [{ role: "user", content: [{ type: "text", text }] }];
}

test("doGenerate sends OpenAI tools and returns tool-call content with a receipt", async () => {
  const sent: Sent[] = [];
  const model = createIdemcore({ apiKey: "ick_test", fetch: fakeFetch([fixture("tool_call.json")], sent) })(
    "qwen3-coder-30b-a3b-fp8",
  );
  const out = await model.doGenerate({ prompt: userPrompt(HANOI), tools: [WEATHER], toolChoice: { type: "auto" }, maxOutputTokens: 128 });
  assert.equal(sent[0]!.url, "https://api.idemcore.net/v1/chat/completions");
  assert.equal(sent[0]!.headers.Authorization, "Bearer ick_test");
  assert.deepEqual(sent[0]!.body.tools, [
    { type: "function", function: { name: "get_weather", description: WEATHER.description, parameters: WEATHER.inputSchema } },
  ]);
  assert.equal(sent[0]!.body.tool_choice, "auto");
  assert.equal(sent[0]!.body.max_tokens, 128);
  assert.deepEqual(sent[0]!.body.messages, [{ role: "user", content: HANOI }]);
  assert.equal(out.finishReason.unified, "tool-calls");
  const call = out.content.find((c) => c.type === "tool-call");
  assert.ok(call && call.type === "tool-call");
  assert.equal(call.toolName, "get_weather");
  assert.deepEqual(JSON.parse(call.input), { city: "Hanoi" });
  const meta = out.providerMetadata?.idemcore as unknown as IdemcoreReceiptMetadata;
  assert.ok(meta.receiptId.startsWith("rcpt_"));
  assert.ok(meta.promptMessages && meta.promptMessages.length > 0);
  const v = await verifyReceipt(meta.receipt as never, { messages: meta.promptMessages, salt: meta.salt, outputTokenIds: meta.outputTokenIds });
  assert.equal(v.ok, true, JSON.stringify(v));
});

test("toolChoice required and named tool map to the API values", () => {
  const a = prepareCall({ prompt: userPrompt(HANOI), tools: [WEATHER], toolChoice: { type: "required" } }, { model: "m" });
  assert.equal(a.toolCall?.toolChoice, "required");
  const b = prepareCall({ prompt: userPrompt(HANOI), tools: [WEATHER], toolChoice: { type: "tool", toolName: "get_weather" } }, { model: "m" });
  assert.deepEqual(b.toolCall?.toolChoice, { type: "function", function: { name: "get_weather" } });
  const c = prepareCall({ prompt: userPrompt(HANOI), tools: [WEATHER], toolChoice: { type: "none" } }, { model: "m" });
  assert.equal(c.toolCall?.toolChoice, "none");
  const d = prepareCall({ prompt: userPrompt(HANOI) }, { model: "m" });
  assert.equal(d.toolCall, undefined);
});

test("convertPromptWithTools maps tool calls and tool results", () => {
  const msgs = convertPromptWithTools([
    { role: "user", content: [{ type: "text", text: HANOI }] },
    { role: "assistant", content: [{ type: "tool-call", toolCallId: "call_1", toolName: "get_weather", input: { city: "Hanoi" } }] },
    { role: "tool", content: [{ type: "tool-result", toolCallId: "call_1", toolName: "get_weather", output: { type: "json", value: TOOL_RESULT } }] },
  ]);
  assert.deepEqual(msgs[1], {
    role: "assistant",
    content: null,
    tool_calls: [{ id: "call_1", type: "function", function: { name: "get_weather", arguments: '{"city":"Hanoi"}' } }],
  });
  assert.deepEqual(msgs[2], { role: "tool", tool_call_id: "call_1", content: JSON.stringify(TOOL_RESULT) });
});

test("round trip: tool result goes back and the final answer's receipt verifies", async () => {
  const sent: Sent[] = [];
  const model = createIdemcore({ apiKey: "ick_test", fetch: fakeFetch([fixture("tool_call.json"), fixture("tool_final.json")], sent) })(
    "qwen3-coder-30b-a3b-fp8",
  );
  const first = await model.doGenerate({ prompt: userPrompt(HANOI), tools: [WEATHER] });
  const call = first.content.find((c) => c.type === "tool-call")!;
  assert.ok(call.type === "tool-call");
  const final = await model.doGenerate({
    tools: [WEATHER],
    prompt: [
      ...userPrompt(HANOI),
      { role: "assistant", content: [{ type: "tool-call", toolCallId: call.toolCallId, toolName: call.toolName, input: JSON.parse(call.input) }] },
      { role: "tool", content: [{ type: "tool-result", toolCallId: call.toolCallId, toolName: call.toolName, output: { type: "text", value: '{"city": "Hanoi", "temp_c": 24, "condition": "light rain"}' } }] },
    ],
  });
  assert.equal(sent[1]!.body.messages[1].tool_calls[0].function.arguments, '{"city":"Hanoi"}');
  assert.equal(sent[1]!.body.messages[2].role, "tool");
  const text = final.content.find((c) => c.type === "text");
  assert.ok(text && text.type === "text" && text.text.includes("Hanoi"));
  assert.equal(final.finishReason.unified, "stop");
  const meta = final.providerMetadata?.idemcore as unknown as IdemcoreReceiptMetadata;
  const v = await verifyReceipt(meta.receipt as never, {
    messages: meta.promptMessages,
    salt: meta.salt,
    outputTokenIds: meta.outputTokenIds,
    outputText: text.text,
  });
  assert.equal(v.ok, true, JSON.stringify(v));
});

test("doStream emits tool-input parts, a tool-call and the receipt on finish", async () => {
  const sent: Sent[] = [];
  const model = createIdemcore({ apiKey: "ick_test", fetch: fakeFetch([fixture("tool_stream.sse")], sent, "text/event-stream") })(
    "qwen3-coder-30b-a3b-fp8",
  );
  const { stream } = await model.doStream({ prompt: userPrompt(HANOI), tools: [WEATHER] });
  const parts: LanguageModelV4StreamPart[] = [];
  for await (const p of stream) parts.push(p);
  assert.equal(sent[0]!.body.stream, true);
  assert.ok(!parts.some((p) => p.type === "error"), JSON.stringify(parts.find((p) => p.type === "error")));
  const types = parts.map((p) => p.type);
  assert.ok(types.indexOf("tool-input-start") < types.indexOf("tool-input-delta"));
  assert.ok(types.indexOf("tool-input-end") < types.indexOf("tool-call"));
  const call = parts.find((p) => p.type === "tool-call");
  assert.ok(call && call.type === "tool-call");
  assert.deepEqual(JSON.parse(call.input), { city: "Hanoi" });
  const finish = parts.find((p) => p.type === "finish");
  assert.ok(finish && finish.type === "finish");
  assert.equal(finish.finishReason.unified, "tool-calls");
  const meta = finish.providerMetadata?.idemcore as unknown as IdemcoreReceiptMetadata;
  assert.ok(meta.receiptId.startsWith("rcpt_"));
  const v = await verifyReceipt(meta.receipt as never, { messages: meta.promptMessages, salt: meta.salt, outputTokenIds: meta.outputTokenIds });
  assert.equal(v.ok, true, JSON.stringify(v));
});

test("API errors on the tool path surface as SDK errors", async () => {
  const model = createIdemcore({
    apiKey: "ick_test",
    fetch: (async () => new Response(JSON.stringify({ error: { type: "invalid_request_error", message: "bad tools" } }), { status: 400 })) as typeof fetch,
  })("m");
  await assert.rejects(model.doGenerate({ prompt: userPrompt(HANOI), tools: [WEATHER] }), /bad tools/);
});
