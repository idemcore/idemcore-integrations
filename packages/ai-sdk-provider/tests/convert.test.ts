import assert from "node:assert/strict";
import { test } from "node:test";
import { convertPrompt, mapFinishReason, mapUsage, prepareCall } from "../src/convert.js";
import { IdemcoreProviderError } from "../src/errors.js";
import { userPrompt } from "./helpers.js";

test("convertPrompt maps system, user, and assistant text", () => {
  const messages = convertPrompt([
    { role: "system", content: "Be brief." },
    { role: "user", content: [{ type: "text", text: "Hi" }] },
    { role: "assistant", content: [{ type: "text", text: "Hello" }] },
  ]);
  assert.deepEqual(messages, [
    { role: "system", content: "Be brief." },
    { role: "user", content: "Hi" },
    { role: "assistant", content: "Hello" },
  ]);
});

test("convertPrompt rejects tool and file parts", () => {
  assert.throws(
    () => convertPrompt([{ role: "tool", content: [] }]),
    IdemcoreProviderError,
  );
  assert.throws(
    () =>
      convertPrompt([
        {
          role: "user",
          content: [{ type: "file", mediaType: "image/png", data: "xx" } as never],
        },
      ]),
    /text messages only/,
  );
});

test("prepareCall rejects non-zero temperature and unknown or impossible tool choices", () => {
  assert.throws(
    () =>
      prepareCall(
        { prompt: userPrompt("hi"), temperature: 0.7 },
        { model: "demo-model" },
      ),
    /temperature is fixed at 0/,
  );
  assert.throws(
    () => prepareCall({ prompt: userPrompt("hi"), toolChoice: { type: "required" } }, { model: "demo-model" }),
    /needs at least one function tool/,
  );
  assert.throws(
    () =>
      prepareCall(
        {
          prompt: userPrompt("hi"),
          tools: [{ type: "function", name: "x", inputSchema: { type: "object", properties: {} } }],
          toolChoice: { type: "tool", toolName: "y" },
        },
        { model: "demo-model" },
      ),
    /not passed: y/,
  );
});

test("prepareCall warns on ignored sampling and forwards maxTokens, privacy, temperature 0", () => {
  const prepared = prepareCall(
    {
      prompt: userPrompt("hi"),
      temperature: 0,
      maxOutputTokens: 32,
      topP: 0.9,
      seed: 7,
      providerOptions: { idemcore: { privacy: "full" } },
    },
    { model: "demo-model" },
  );
  assert.equal(prepared.options.model, "demo-model");
  assert.equal(prepared.options.maxTokens, 32);
  assert.equal(prepared.options.privacy, "full");
  assert.equal(prepared.options.temperature, 0);
  const features = prepared.warnings.map((w) => ("feature" in w ? w.feature : w.type));
  assert.ok(features.includes("topP"));
  assert.ok(features.includes("seed"));
});

test("mapFinishReason and mapUsage", () => {
  assert.deepEqual(mapFinishReason("stop"), { unified: "stop", raw: "stop" });
  assert.deepEqual(mapFinishReason("length"), { unified: "length", raw: "length" });
  const usage = mapUsage({ prompt_tokens: 8, completion_tokens: 3, total_tokens: 11 });
  assert.equal(usage.inputTokens.total, 8);
  assert.equal(usage.outputTokens.total, 3);
  assert.equal(usage.outputTokens.text, 3);
});
