// Live tool-calling checks against the Idemcore API (run only with IDEMCORE_API_KEY).
import assert from "node:assert/strict";
import { test } from "node:test";
import { generateText, jsonSchema, stepCountIs, streamText, tool } from "ai";
import { Idemcore, verifyReceipt } from "@idemcore/sdk";
import { createIdemcore } from "../src/provider.js";
import type { IdemcoreReceiptMetadata } from "../src/receipt.js";

const skip = !process.env.IDEMCORE_API_KEY;
const MODEL = process.env.IDEMCORE_TOOL_MODEL ?? "qwen3-coder-30b-a3b-fp8";
const HANOI = "What is the weather in Hanoi right now?";
const RESULT = { city: "Hanoi", temp_c: 24, condition: "light rain" };

const schema = jsonSchema<{ city: string }>({
  type: "object",
  properties: { city: { type: "string" } },
  required: ["city"],
});
const weatherNoExec = tool({ description: "Get the current weather for a city.", inputSchema: schema });
const weatherExec = tool({
  description: "Get the current weather for a city.",
  inputSchema: schema,
  execute: async () => RESULT,
});
const weather = (execute: boolean) => (execute ? weatherExec : weatherNoExec);

async function check(meta: IdemcoreReceiptMetadata, outputText?: string) {
  const v = await verifyReceipt(meta.receipt as never, {
    messages: meta.promptMessages,
    salt: meta.salt,
    outputTokenIds: meta.outputTokenIds,
    ...(outputText ? { outputText } : {}),
  });
  assert.equal(v.ok, true, JSON.stringify(v));
}

test("live: generateText returns a get_weather tool call", { skip }, async () => {
  const idemcore = createIdemcore();
  const r = await generateText({ model: idemcore(MODEL), prompt: HANOI, tools: { get_weather: weather(false) }, maxOutputTokens: 128 });
  assert.equal(r.toolCalls[0]?.toolName, "get_weather");
  assert.match(JSON.stringify(r.toolCalls[0]?.input), /hanoi/i);
  await check(r.providerMetadata?.idemcore as unknown as IdemcoreReceiptMetadata);
});

test("live: streamText streams the tool call and the receipt", { skip }, async () => {
  const idemcore = createIdemcore();
  const r = streamText({ model: idemcore(MODEL), prompt: HANOI, tools: { get_weather: weather(false) }, maxOutputTokens: 128 });
  const types: string[] = [];
  for await (const part of r.fullStream) types.push(part.type);
  const calls = await r.toolCalls;
  assert.equal(calls[0]?.toolName, "get_weather", types.join(","));
  assert.ok(types.includes("tool-input-delta"), types.join(","));
  const meta = (await r.providerMetadata)?.idemcore as unknown as IdemcoreReceiptMetadata;
  assert.ok(meta.receiptId.startsWith("rcpt_"));
  await check(meta);
});

test("live: full round trip (tool executed, final answer) with a verified receipt", { skip }, async () => {
  const idemcore = createIdemcore();
  const r = await generateText({
    model: idemcore(MODEL),
    prompt: HANOI,
    tools: { get_weather: weather(true) },
    stopWhen: stepCountIs(3),
    maxOutputTokens: 128,
  });
  assert.equal(r.steps[0]?.toolCalls[0]?.toolName, "get_weather");
  assert.ok(r.steps.length >= 2, `steps: ${r.steps.length}`);
  assert.ok(r.text.length > 0);
  const meta = r.providerMetadata?.idemcore as unknown as IdemcoreReceiptMetadata;
  await check(meta, r.text);
  const server = (await new Idemcore().verifyRemote(meta.receipt as never)) as { ok?: boolean };
  assert.equal(server.ok, true, JSON.stringify(server));
  console.log("LIVE", JSON.stringify({ call: r.steps[0]?.toolCalls[0]?.input, final: r.text, receiptId: meta.receiptId }));
});
