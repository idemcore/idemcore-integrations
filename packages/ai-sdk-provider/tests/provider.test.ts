import assert from "node:assert/strict";
import { test } from "node:test";
import { NoSuchModelError } from "@ai-sdk/provider";
import { createIdemcore } from "../src/provider.js";
import { IdemcoreLanguageModel } from "../src/language-model.js";
import { FakeClient, makeResult, userPrompt } from "./helpers.js";
import type { LanguageModelV4StreamPart } from "@ai-sdk/provider";
import type { Idemcore } from "@idemcore/sdk";

function providerWith(client: FakeClient) {
  return createIdemcore({ client: client as unknown as Idemcore });
}

test("createIdemcore returns a LanguageModelV4", () => {
  const idemcore = createIdemcore();
  const model = idemcore("demo-model");
  assert.ok(model instanceof IdemcoreLanguageModel);
  assert.equal(model.specificationVersion, "v4");
  assert.equal(model.provider, "idemcore");
  assert.equal(model.modelId, "demo-model");
  assert.equal(idemcore.languageModel("demo-model").modelId, "demo-model");
  assert.equal(idemcore.chat("demo-model").modelId, "demo-model");
  assert.equal(idemcore.specificationVersion, "v4");
});

test("embedding and image models throw NoSuchModelError", () => {
  const idemcore = createIdemcore();
  assert.throws(() => idemcore.embeddingModel("x"), NoSuchModelError);
  assert.throws(() => idemcore.imageModel("x"), NoSuchModelError);
});

test("doGenerate attaches the receipt on providerMetadata.idemcore", async () => {
  const result = makeResult();
  const client = new FakeClient(result);
  const model = providerWith(client).languageModel("demo-model");
  const out = await model.doGenerate({ prompt: userPrompt("Name the three primary colours.") });
  assert.deepEqual(out.content, [{ type: "text", text: "red green blue" }]);
  assert.equal(out.finishReason.unified, "stop");
  assert.equal(out.usage.inputTokens.total, 8);
  const meta = out.providerMetadata?.idemcore as {
    receiptId: string;
    receipt: { receipt_version: string };
    salt: string;
  };
  assert.equal(meta.receiptId, result.receiptId);
  assert.equal(meta.receipt.receipt_version, "r2");
  assert.equal(meta.salt, "c2FsdA");
  assert.deepEqual(client.lastMessages, [
    { role: "user", content: "Name the three primary colours." },
  ]);
  assert.equal(client.lastOptions?.model, "demo-model");
});

test("doStream yields text deltas and puts the receipt on finish", async () => {
  const result = makeResult("ab");
  const client = new FakeClient(result, "ab");
  const model = providerWith(client).languageModel("demo-model");
  const { stream } = await model.doStream({ prompt: userPrompt("go") });
  const parts: LanguageModelV4StreamPart[] = [];
  for await (const part of stream) {
    parts.push(part);
  }
  assert.equal(parts[0]?.type, "stream-start");
  const deltas = parts.filter((p) => p.type === "text-delta").map((p) => (p as { delta: string }).delta);
  assert.deepEqual(deltas, ["a", "b"]);
  const finish = parts.find((p) => p.type === "finish");
  assert.ok(finish && finish.type === "finish");
  const meta = finish.providerMetadata?.idemcore as { receiptId: string };
  assert.equal(meta.receiptId, result.receiptId);
});

test("live smoke generate (skipped without IDEMCORE_API_KEY)", {
  skip: !process.env.IDEMCORE_API_KEY,
}, async () => {
  const { Idemcore } = await import("@idemcore/sdk");
  const sdk = new Idemcore();
  const models = await sdk.models();
  assert.ok(models.length > 0, "API returned no models");
  const idemcore = createIdemcore();
  const model = idemcore.languageModel(models[0]!.id);
  const out = await model.doGenerate({
    prompt: userPrompt("Reply with the single word yes."),
    maxOutputTokens: 16,
  });
  assert.ok(typeof out.content[0] === "object" && out.content[0].type === "text");
  assert.ok(
    typeof (out.providerMetadata?.idemcore as { receiptId?: string })?.receiptId === "string" &&
      (out.providerMetadata?.idemcore as { receiptId: string }).receiptId.startsWith("rcpt_"),
  );
});
