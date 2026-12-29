import { afterEach, describe, expect, it } from "vitest";
import { generateKeyPairSync } from "node:crypto";
import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

import {
  IdemcoreAPIError,
  IdemcoreConfigError,
  IdemcoreInstructor,
  IdemcoreValidationError,
  ReceiptLedger,
  createIdemcoreInstructor,
  extractJson,
  readReceiptLog,
  validateJsonSchema,
  verifyReceipt,
  IDEMCORE_MODELS,
} from "../src/index.js";
import createDefault from "../src/index.js";
import { TEST_KEY_ID, receiptBody, signBody, testKeyPair, useTestKey } from "./receipt-support.js";

useTestKey();

const TEST_KEY = "test-key-not-a-secret";
const FENCE = "\u0060\u0060\u0060";
type Call = { url: string; init: RequestInit; body: Record<string, any> };
const tmpDirs: string[] = [];

afterEach(async () => {
  while (tmpDirs.length) await rm(tmpDirs.pop()!, { recursive: true, force: true });
});

async function tmpFile(name = "receipts.jsonl") {
  const d = await mkdtemp(join(tmpdir(), "idemcore-instructor-"));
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

function completion(content: string | null, receipt?: Record<string, unknown>, id = "chatcmpl-1") {
  const body: Record<string, unknown> = {
    id,
    object: "chat.completion",
    model: "qwen3-30b-a3b-fp8",
    choices: [{ index: 0, message: { role: "assistant", content }, finish_reason: "stop" }],
    usage: { prompt_tokens: 11, completion_tokens: 7, total_tokens: 18 },
  };
  if (receipt) body.idemcore_receipt = receipt;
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

// Minimal Zod-like schema with safeParse (success/failure result objects).
const personSafe = {
  safeParse(v: unknown) {
    const issues: Array<{ path: (string | number)[]; message: string }> = [];
    const o = v as Record<string, unknown>;
    if (typeof v !== "object" || v === null || Array.isArray(v)) {
      return { success: false, error: { issues: [{ path: [], message: "expected object" }] } };
    }
    if (typeof o.name !== "string") issues.push({ path: ["name"], message: "expected string" });
    if (typeof o.age !== "number" || !Number.isInteger(o.age)) issues.push({ path: ["age"], message: "expected whole number" });
    if (issues.length) return { success: false, error: { issues } };
    return { success: true, data: { name: o.name, age: o.age, checked: true } };
  },
};

// Zod-like schema exposing parse() that throws an error with .issues.
const tagsParse = {
  parse(v: unknown) {
    const o = v as Record<string, unknown>;
    if (typeof v !== "object" || v === null || !Array.isArray(o.tags) || !o.tags.every((t) => typeof t === "string")) {
      const err = new Error("validation failed") as Error & { issues: unknown[] };
      err.issues = [{ path: ["tags"], message: "expected array of strings" }];
      throw err;
    }
    return { tags: o.tags };
  },
};

const personJsonSchema = {
  type: "object",
  properties: {
    name: { type: "string", minLength: 1 },
    age: { type: "int" + "eger", minimum: 0, maximum: 150 },
    address: {
      type: "object",
      properties: { city: { type: "string" }, zip: { type: "string", pattern: "^[0-9]{5}$" } },
      required: ["city"],
    },
    tags: { type: "array", items: { type: "string" }, maxItems: 3 },
    role: { type: "string", enum: ["admin", "user"] },
  },
  required: ["name", "age"],
  additionalProperties: false,
};

describe("factory and configuration", () => {
  it("createIdemcoreInstructor returns an IdemcoreInstructor with defaults", () => {
    const c = createIdemcoreInstructor({ apiKey: TEST_KEY });
    expect(c).toBeInstanceOf(IdemcoreInstructor);
    expect(c.model).toBe("qwen3-30b-a3b-fp8");
    expect(c.endpoint).toBe("https://api.idemcore.net/v1/chat/completions");
    expect(c.maxRetries).toBe(2);
    expect(createDefault).toBe(createIdemcoreInstructor);
    expect(IDEMCORE_MODELS).toEqual(["qwen3-30b-a3b-fp8", "qwen3-coder-30b-a3b-fp8", "qwen3-vl-30b-a3b-fp8"]);
  });

  it("accepts a custom baseUrl and appends /chat/completions once", () => {
    const c = createIdemcoreInstructor({ apiKey: TEST_KEY, baseUrl: "https://example.test/v1/" });
    expect(c.endpoint).toBe("https://example.test/v1/chat/completions");
    const d = createIdemcoreInstructor({ apiKey: TEST_KEY, baseUrl: "https://example.test/v1/chat/completions" });
    expect(d.endpoint).toBe("https://example.test/v1/chat/completions");
  });

  it("reads the API key from IDEMCORE_API_KEY", async () => {
    const prev = process.env.IDEMCORE_API_KEY;
    process.env.IDEMCORE_API_KEY = TEST_KEY;
    try {
      const { calls, fetchImpl } = jsonFetch([{ body: completion('{"name":"An","age":30}') }]);
      const c = createIdemcoreInstructor({ fetch: fetchImpl });
      await c.create({ schema: personSafe, prompt: "x" });
      expect((calls[0]!.init.headers as Record<string, string>).authorization).toBe("Bearer " + TEST_KEY);
    } finally {
      if (prev === undefined) delete process.env.IDEMCORE_API_KEY;
      else process.env.IDEMCORE_API_KEY = prev;
    }
  });

  it("fails with IdemcoreConfigError when no API key is available", async () => {
    const prev = process.env.IDEMCORE_API_KEY;
    delete process.env.IDEMCORE_API_KEY;
    try {
      const { calls, fetchImpl } = jsonFetch([{ body: completion("{}") }]);
      const c = createIdemcoreInstructor({ fetch: fetchImpl });
      await expect(c.create({ schema: personSafe, prompt: "x" })).rejects.toBeInstanceOf(IdemcoreConfigError);
      expect(calls).toHaveLength(0);
    } finally {
      if (prev !== undefined) process.env.IDEMCORE_API_KEY = prev;
    }
  });

  it("rejects unsupported models and accepts them with allowUnknownModel", () => {
    expect(() => createIdemcoreInstructor({ apiKey: TEST_KEY, model: "other-model" })).toThrow(IdemcoreConfigError);
    expect(createIdemcoreInstructor({ apiKey: TEST_KEY, model: "other-model", allowUnknownModel: true }).model).toBe(
      "other-model",
    );
  });

  it("rejects negative maxRetries", () => {
    expect(() => createIdemcoreInstructor({ apiKey: TEST_KEY, maxRetries: -1 })).toThrow(IdemcoreConfigError);
  });

  it("requires a schema", async () => {
    const { fetchImpl } = jsonFetch([{ body: completion("{}") }]);
    const c = createIdemcoreInstructor({ apiKey: TEST_KEY, fetch: fetchImpl });
    await expect(c.create({ prompt: "x" })).rejects.toBeInstanceOf(IdemcoreConfigError);
  });

  it("raises IdemcoreAPIError on HTTP errors without retrying", async () => {
    const { calls, fetchImpl } = jsonFetch([{ status: 401, body: { error: "unauthorized" } }]);
    const c = createIdemcoreInstructor({ apiKey: TEST_KEY, fetch: fetchImpl });
    const err = await c.create({ schema: personSafe, prompt: "x" }).catch((e) => e);
    expect(err).toBeInstanceOf(IdemcoreAPIError);
    expect((err as IdemcoreAPIError).status).toBe(401);
    expect(calls).toHaveLength(1);
  });

  it("raises IdemcoreAPIError on 5xx and on non-JSON bodies", async () => {
    const a = jsonFetch([{ status: 503, raw: "unavailable" }]);
    await expect(
      createIdemcoreInstructor({ apiKey: TEST_KEY, fetch: a.fetchImpl }).create({ schema: personSafe, prompt: "x" }),
    ).rejects.toBeInstanceOf(IdemcoreAPIError);
    const b = jsonFetch([{ status: 200, raw: "<html>" }]);
    await expect(
      createIdemcoreInstructor({ apiKey: TEST_KEY, fetch: b.fetchImpl }).create({ schema: personSafe, prompt: "x" }),
    ).rejects.toBeInstanceOf(IdemcoreAPIError);
  });
});

describe("request shape", () => {
  it("posts to the chat completions endpoint with temperature 0 and the default model", async () => {
    const { calls, fetchImpl } = jsonFetch([{ body: completion('{"name":"An","age":30}') }]);
    const c = createIdemcoreInstructor({ apiKey: TEST_KEY, fetch: fetchImpl });
    await c.create({ schema: personSafe, prompt: "Extract An, 30" });
    expect(calls).toHaveLength(1);
    expect(calls[0]!.url).toBe("https://api.idemcore.net/v1/chat/completions");
    expect(calls[0]!.init.method).toBe("POST");
    expect(calls[0]!.body.temperature).toBe(0);
    expect(calls[0]!.body.model).toBe("qwen3-30b-a3b-fp8");
    expect(calls[0]!.body.stream).toBe(false);
    const msgs = calls[0]!.body.messages as Array<{ role: string; content: string }>;
    expect(msgs[msgs.length - 1]).toEqual({ role: "user", content: "Extract An, 30" });
  });

  it("overrides a non-zero temperature, including one passed through extraBody", async () => {
    const { calls, fetchImpl } = jsonFetch([{ body: completion('{"name":"An","age":30}') }]);
    const c = createIdemcoreInstructor({ apiKey: TEST_KEY, fetch: fetchImpl, extraBody: { temperature: 0.9 } });
    await c.create({ schema: personSafe, prompt: "x", temperature: 0.7, extraBody: { temperature: 1 } });
    expect(calls[0]!.body.temperature).toBe(0);
  });

  it.each(["qwen3-30b-a3b-fp8", "qwen3-coder-30b-a3b-fp8", "qwen3-vl-30b-a3b-fp8"])("supports model %s", async (model) => {
    const { calls, fetchImpl } = jsonFetch([{ body: completion('{"name":"An","age":30}') }]);
    const c = createIdemcoreInstructor({ apiKey: TEST_KEY, fetch: fetchImpl, model });
    await c.create({ schema: personSafe, prompt: "x" });
    expect(calls[0]!.body.model).toBe(model);
    const d = jsonFetch([{ body: completion('{"name":"An","age":30}') }]);
    await createIdemcoreInstructor({ apiKey: TEST_KEY, fetch: d.fetchImpl }).create({ schema: personSafe, prompt: "x", model });
    expect(d.calls[0]!.body.model).toBe(model);
  });

  it("rejects an unsupported per-call model", async () => {
    const { fetchImpl } = jsonFetch([{ body: completion("{}") }]);
    const c = createIdemcoreInstructor({ apiKey: TEST_KEY, fetch: fetchImpl });
    await expect(c.create({ schema: personSafe, prompt: "x", model: "nope" })).rejects.toBeInstanceOf(IdemcoreConfigError);
  });

  it("passes maxTokens, stop and seed and supports messages plus system", async () => {
    const { calls, fetchImpl } = jsonFetch([{ body: completion('{"name":"An","age":30}') }]);
    const c = createIdemcoreInstructor({ apiKey: TEST_KEY, fetch: fetchImpl });
    await c.create({
      schema: personSafe,
      system: "Be precise.",
      messages: [{ role: "user", content: "An is 30" }],
      maxTokens: 64,
      stop: ["END"],
      seed: 7,
    });
    expect(calls[0]!.body.max_tokens).toBe(64);
    expect(calls[0]!.body.stop).toEqual(["END"]);
    expect(calls[0]!.body.seed).toBe(7);
    const msgs = calls[0]!.body.messages as Array<{ role: string; content: string }>;
    expect(msgs[0]).toEqual({ role: "system", content: "Be precise." });
    expect(msgs[msgs.length - 1]).toEqual({ role: "user", content: "An is 30" });
  });
});

describe("Zod-compatible schemas", () => {
  it("validates with safeParse and returns parsed data", async () => {
    const { receipt } = makeSignedReceipt();
    const { fetchImpl } = jsonFetch([{ body: completion('{"name":"An","age":30}', receipt) }]);
    const c = createIdemcoreInstructor({ apiKey: TEST_KEY, fetch: fetchImpl });
    const res = await c.create<{ name: string; age: number; checked: boolean }>({ schema: personSafe, prompt: "x" });
    expect(res.data).toEqual({ name: "An", age: 30, checked: true });
    expect(res.attempts).toBe(1);
    expect(res.receipt).toEqual(receipt);
  });

  it("validates with a parse() schema", async () => {
    const { fetchImpl } = jsonFetch([{ body: completion('{"tags":["a","b"]}') }]);
    const c = createIdemcoreInstructor({ apiKey: TEST_KEY, fetch: fetchImpl });
    const res = await c.create({ schema: tagsParse, prompt: "x" });
    expect(res.data).toEqual({ tags: ["a", "b"] });
    expect(res.receipt).toBeNull();
  });

  it("supports responseModel as an alias for schema", async () => {
    const { fetchImpl } = jsonFetch([{ body: completion('{"tags":["a"]}') }]);
    const c = createIdemcoreInstructor({ apiKey: TEST_KEY, fetch: fetchImpl });
    const res = await c.create({ responseModel: tagsParse, prompt: "x" });
    expect(res.data).toEqual({ tags: ["a"] });
  });

  it("retries with validation error feedback and succeeds", async () => {
    const r1 = makeSignedReceipt({ request_id: "req_a" }).receipt;
    const r2 = makeSignedReceipt({ request_id: "req_b" }).receipt;
    const { calls, fetchImpl } = jsonFetch([
      { body: completion('{"name":"An","age":"thirty"}', r1, "c1") },
      { body: completion('{"name":"An","age":30}', r2, "c2") },
    ]);
    const c = createIdemcoreInstructor({ apiKey: TEST_KEY, fetch: fetchImpl });
    const res = await c.create({ schema: personSafe, prompt: "x" });
    expect(res.attempts).toBe(2);
    expect(res.receipt).toEqual(r2);
    expect(calls).toHaveLength(2);
    const msgs = calls[1]!.body.messages as Array<{ role: string; content: string }>;
    expect(msgs[msgs.length - 2]).toEqual({ role: "assistant", content: '{"name":"An","age":"thirty"}' });
    expect(msgs[msgs.length - 1]!.role).toBe("user");
    expect(msgs[msgs.length - 1]!.content).toContain("$.age");
    expect(msgs[msgs.length - 1]!.content).toContain("expected whole number");
    expect(calls[1]!.body.temperature).toBe(0);
    expect(c.ledger.size).toBe(2);
  });

  it("feeds back parse() errors thrown by the schema", async () => {
    const { calls, fetchImpl } = jsonFetch([
      { body: completion('{"tags":"a"}') },
      { body: completion('{"tags":["a"]}') },
    ]);
    const c = createIdemcoreInstructor({ apiKey: TEST_KEY, fetch: fetchImpl });
    const res = await c.create({ schema: tagsParse, prompt: "x" });
    expect(res.attempts).toBe(2);
    const msgs = calls[1]!.body.messages as Array<{ role: string; content: string }>;
    expect(msgs[msgs.length - 1]!.content).toContain("expected array of strings");
  });

  it("throws IdemcoreValidationError after exhausting retries (default 2 retries = 3 attempts)", async () => {
    const { calls, fetchImpl } = jsonFetch([{ body: completion('{"name":1}') }]);
    const c = createIdemcoreInstructor({ apiKey: TEST_KEY, fetch: fetchImpl });
    const err = (await c.create({ schema: personSafe, prompt: "x" }).catch((e) => e)) as IdemcoreValidationError;
    expect(err).toBeInstanceOf(IdemcoreValidationError);
    expect(calls).toHaveLength(3);
    expect(err.attempts).toBe(3);
    expect(err.errors).toHaveLength(3);
    expect(err.errors[0]!.kind).toBe("validation");
    expect(err.lastRaw).toBeTruthy();
  });

  it("respects maxRetries 0 and a per-call maxRetries", async () => {
    const a = jsonFetch([{ body: completion('{"name":1}') }]);
    const c = createIdemcoreInstructor({ apiKey: TEST_KEY, fetch: a.fetchImpl, maxRetries: 0 });
    await expect(c.create({ schema: personSafe, prompt: "x" })).rejects.toBeInstanceOf(IdemcoreValidationError);
    expect(a.calls).toHaveLength(1);
    const b = jsonFetch([{ body: completion('{"name":1}') }]);
    const d = createIdemcoreInstructor({ apiKey: TEST_KEY, fetch: b.fetchImpl });
    await expect(d.create({ schema: personSafe, prompt: "x", maxRetries: 4 })).rejects.toBeInstanceOf(
      IdemcoreValidationError,
    );
    expect(b.calls).toHaveLength(5);
  });
});

describe("JSON Schema mode", () => {
  it("includes the JSON Schema in the system instruction and validates objects", async () => {
    const { calls, fetchImpl } = jsonFetch([
      { body: completion('{"name":"An","age":30,"address":{"city":"Hue","zip":"53000"},"role":"user"}') },
    ]);
    const c = createIdemcoreInstructor({ apiKey: TEST_KEY, fetch: fetchImpl });
    const res = await c.create({ schema: personJsonSchema, prompt: "x" });
    expect(res.data).toEqual({ name: "An", age: 30, address: { city: "Hue", zip: "53000" }, role: "user" });
    const sys = (calls[0]!.body.messages as Array<{ content: string }>)[0]!.content;
    expect(sys).toContain('"required":["name","age"]');
  });

  it("accepts an explicit jsonSchema option", async () => {
    const { fetchImpl } = jsonFetch([{ body: completion('{"name":"An","age":30}') }]);
    const c = createIdemcoreInstructor({ apiKey: TEST_KEY, fetch: fetchImpl });
    const res = await c.create({ jsonSchema: personJsonSchema, prompt: "x" });
    expect(res.data).toEqual({ name: "An", age: 30 });
  });

  it("uses toJSONSchema() from a Zod-like schema in the prompt", async () => {
    const schema = { ...personSafe, toJSONSchema: () => ({ type: "object", required: ["name", "age"] }) };
    const { calls, fetchImpl } = jsonFetch([{ body: completion('{"name":"An","age":30}') }]);
    await createIdemcoreInstructor({ apiKey: TEST_KEY, fetch: fetchImpl }).create({ schema, prompt: "x" });
    const sys = (calls[0]!.body.messages as Array<{ content: string }>)[0]!.content;
    expect(sys).toContain('"required":["name","age"]');
  });

  it("retries when required fields are missing, then succeeds", async () => {
    const { calls, fetchImpl } = jsonFetch([
      { body: completion('{"name":"An"}') },
      { body: completion('{"name":"An","age":30}') },
    ]);
    const c = createIdemcoreInstructor({ apiKey: TEST_KEY, fetch: fetchImpl });
    const res = await c.create({ schema: personJsonSchema, prompt: "x" });
    expect(res.attempts).toBe(2);
    const msgs = calls[1]!.body.messages as Array<{ content: string }>;
    expect(msgs[msgs.length - 1]!.content).toContain("$.age: required property is missing");
  });

  it("reports nested property, array, enum, type and additional property problems", () => {
    const r = validateJsonSchema(
      {
        name: "",
        age: 3.5,
        address: { zip: "abc" },
        tags: ["a", 2, "c", "d"],
        role: "root",
        extra: true,
      },
      personJsonSchema,
    );
    expect(r.success).toBe(false);
    const text = r.success ? "" : r.issues.map((i) => i.path + ": " + i.message).join("\n");
    expect(text).toContain("$.name");
    expect(text).toContain("$.age: expected whole number");
    expect(text).toContain("$.address.city: required property is missing");
    expect(text).toContain("$.address.zip: must match pattern");
    expect(text).toContain("$.tags[1]: expected string");
    expect(text).toContain("$.tags: must have at most 3 items");
    expect(text).toContain("$.role: must be one of");
    expect(text).toContain("$.extra: additional property is not allowed");
  });

  it("supports numeric bounds, arrays at the root, anyOf and local $ref", () => {
    expect(validateJsonSchema(5, { type: "number", minimum: 0, maximum: 4 }).success).toBe(false);
    expect(validateJsonSchema([1, 2], { type: "array", items: { type: "number" }, minItems: 2 }).success).toBe(true);
    expect(validateJsonSchema("x", { anyOf: [{ type: "number" }, { type: "string" }] }).success).toBe(true);
    const refSchema = {
      type: "object",
      properties: { child: { $ref: "#/$defs/node" } },
      $defs: { node: { type: "object", required: ["id"] } },
    };
    expect(validateJsonSchema({ child: {} }, refSchema).success).toBe(false);
    expect(validateJsonSchema({ child: { id: 1 } }, refSchema).success).toBe(true);
  });

  it("retries on a type mismatch in JSON Schema mode and fails closed when retries run out", async () => {
    const ok = jsonFetch([{ body: completion('{"name":"An","age":"30"}') }, { body: completion('{"name":"An","age":30}') }]);
    const res = await createIdemcoreInstructor({ apiKey: TEST_KEY, fetch: ok.fetchImpl }).create({
      schema: personJsonSchema,
      prompt: "x",
    });
    expect(res.attempts).toBe(2);

    const bad = jsonFetch([{ body: completion('{"name":"An","age":"30"}') }]);
    const err = (await createIdemcoreInstructor({ apiKey: TEST_KEY, fetch: bad.fetchImpl })
      .create({ schema: personJsonSchema, prompt: "x" })
      .catch((e) => e)) as IdemcoreValidationError;
    expect(err).toBeInstanceOf(IdemcoreValidationError);
    expect(bad.calls).toHaveLength(3);
  });
});

describe("JSON extraction", () => {
  it("extracts JSON from markdown code fences", async () => {
    const fenced = "Here is the result:\n" + FENCE + "json\n" + '{"name":"An","age":30}' + "\n" + FENCE + "\n";
    const { fetchImpl } = jsonFetch([{ body: completion(fenced) }]);
    const res = await createIdemcoreInstructor({ apiKey: TEST_KEY, fetch: fetchImpl }).create({
      schema: personSafe,
      prompt: "x",
    });
    expect(res.attempts).toBe(1);
    expect((res.data as { age: number }).age).toBe(30);
  });

  it("extracts JSON from fences without a language tag and from surrounding prose", () => {
    expect(extractJson(FENCE + "\n[1,2]\n" + FENCE)).toEqual({ ok: true, value: [1, 2] });
    expect(extractJson('Result: {"a": 1} thanks')).toEqual({ ok: true, value: { a: 1 } });
    expect(extractJson("").ok).toBe(false);
  });

  it("retries malformed JSON with feedback and then succeeds", async () => {
    const { calls, fetchImpl } = jsonFetch([
      { body: completion('{"name": "An", "age": ') },
      { body: completion('{"name":"An","age":30}') },
    ]);
    const res = await createIdemcoreInstructor({ apiKey: TEST_KEY, fetch: fetchImpl }).create({
      schema: personSafe,
      prompt: "x",
    });
    expect(res.attempts).toBe(2);
    const msgs = calls[1]!.body.messages as Array<{ content: string }>;
    expect(msgs[msgs.length - 1]!.content).toContain("not valid JSON");
  });

  it("fails closed on malformed JSON or empty content after retries", async () => {
    const a = jsonFetch([{ body: completion("not json at all") }]);
    const err = (await createIdemcoreInstructor({ apiKey: TEST_KEY, fetch: a.fetchImpl })
      .create({ schema: personSafe, prompt: "x" })
      .catch((e) => e)) as IdemcoreValidationError;
    expect(err).toBeInstanceOf(IdemcoreValidationError);
    expect(err.errors.every((e) => e.kind === "json")).toBe(true);
    const b = jsonFetch([{ body: completion(null) }]);
    await expect(
      createIdemcoreInstructor({ apiKey: TEST_KEY, fetch: b.fetchImpl }).create({ schema: personSafe, prompt: "x" }),
    ).rejects.toBeInstanceOf(IdemcoreValidationError);
  });

  it("joins content parts arrays", async () => {
    const body = completion(null);
    (body.choices as any)[0].message.content = [{ type: "text", text: '{"name":"An",' }, { type: "text", text: '"age":30}' }];
    const { fetchImpl } = jsonFetch([{ body }]);
    const res = await createIdemcoreInstructor({ apiKey: TEST_KEY, fetch: fetchImpl }).create({
      schema: personSafe,
      prompt: "x",
    });
    expect((res.data as { name: string }).name).toBe("An");
  });
});

describe("result shape and receipts", () => {
  it("returns { data, receipt, attempts, raw }", async () => {
    const { receipt } = makeSignedReceipt();
    const body = completion('{"name":"An","age":30}', receipt);
    const { fetchImpl } = jsonFetch([{ body }]);
    const res = await createIdemcoreInstructor({ apiKey: TEST_KEY, fetch: fetchImpl }).create({
      schema: personSafe,
      prompt: "x",
    });
    expect(Object.keys(res).sort()).toEqual(["attempts", "data", "raw", "receipt", "receiptSha256"]);
    expect(res.raw).toEqual(body);
    expect(res.attempts).toBe(1);
    expect(verifyReceipt(res.receipt).valid).toBe(true);
    expect(verifyReceipt(res).valid).toBe(true);
  });

  it("reads a receipt from response headers when the body has none", async () => {
    const { receipt } = makeSignedReceipt();
    const { fetchImpl } = jsonFetch([
      { body: completion('{"name":"An","age":30}'), headers: { "x-idemcore-receipt": JSON.stringify(receipt) } },
    ]);
    const res = await createIdemcoreInstructor({ apiKey: TEST_KEY, fetch: fetchImpl }).create({
      schema: personSafe,
      prompt: "x",
    });
    expect(res.receipt).toEqual(receipt);
  });

  it("records receipts in a provided ledger", async () => {
    const ledger = new ReceiptLedger();
    const { receipt } = makeSignedReceipt();
    const { fetchImpl } = jsonFetch([{ body: completion('{"name":"An","age":30}', receipt) }]);
    const c = createIdemcoreInstructor({ apiKey: TEST_KEY, fetch: fetchImpl, receiptLedger: ledger });
    await c.create({ schema: personSafe, prompt: "x" });
    await c.create({ schema: personSafe, prompt: "y" });
    expect(ledger.size).toBe(2);
    expect(ledger.lastReceipt).toEqual(receipt);
    expect(ledger.receipts).toHaveLength(2);
    expect(ledger.lastReceiptEntry?.responseId).toBe("chatcmpl-1");
    ledger.clearReceipts();
    expect(ledger.size).toBe(0);
  });

  it("does not record when the response carries no receipt", async () => {
    const { fetchImpl } = jsonFetch([{ body: completion('{"name":"An","age":30}') }]);
    const c = createIdemcoreInstructor({ apiKey: TEST_KEY, fetch: fetchImpl });
    const res = await c.create({ schema: personSafe, prompt: "x" });
    expect(res.receipt).toBeNull();
    expect(res.receiptSha256).toBeNull();
    expect(c.ledger.size).toBe(0);
  });

  it("appends receipts to a JSONL receiptLogPath and reads them back", async () => {
    const path = await tmpFile(join("logs", "receipts.jsonl"));
    const r1 = makeSignedReceipt({ request_id: "one" }).receipt;
    const r2 = makeSignedReceipt({ request_id: "two" }).receipt;
    const { fetchImpl } = jsonFetch([
      { body: completion('{"name":1}', r1) },
      { body: completion('{"name":"An","age":30}', r2) },
    ]);
    const c = createIdemcoreInstructor({ apiKey: TEST_KEY, fetch: fetchImpl, receiptLogPath: path });
    await c.create({ schema: personSafe, prompt: "x" });
    const lines = (await readFile(path, "utf8")).trim().split("\n").map((l) => JSON.parse(l));
    expect(lines).toHaveLength(2);
    expect(lines[0].attempt).toBe(1);
    expect(lines[1].attempt).toBe(2);
    expect(lines[1].receipt).toEqual(r2);
    expect(typeof lines[1].receiptSha256).toBe("string");
    const read = readReceiptLog(path);
    expect(read).toHaveLength(2);
    expect(read[0]!.receipt).toEqual(r1);
    expect(verifyReceipt(read[1]).valid).toBe(true);
    expect(readReceiptLog(path + ".missing")).toEqual([]);
  });
});

describe("offline receipt verification", () => {
  it("accepts a valid Ed25519 signature", () => {
    const { receipt } = makeSignedReceipt();
    const v = verifyReceipt(receipt);
    expect(v.valid).toBe(true);
    expect(v.reason).toBe("ok");
    expect(v.signatureVerified).toBe(true);
    expect(v.keyId).toBe(TEST_KEY_ID);
  });

  it("accepts an explicit public key and expected digest", () => {
    const { receipt, rawPub } = makeSignedReceipt();
    const digest = verifyReceipt(receipt).receiptSha256!;
    expect(verifyReceipt(receipt, { publicKey: rawPub, expectedSha256: digest }).valid).toBe(true);
    expect(verifyReceipt(receipt, { expectedSha256: "00".repeat(32) }).reason).toBe("sha256_mismatch");
  });

  it("rejects a tampered payload", () => {
    const { receipt } = makeSignedReceipt();
    const tampered = { ...receipt, finish_reason: "changed" };
    const v = verifyReceipt(tampered);
    expect(v.valid).toBe(false);
    expect(v.reason).toBe("invalid_signature");
  });

  it("rejects a signature from the wrong key", () => {
    const { receipt } = makeSignedReceipt();
    const other = { rawPub: generateKeyPairSync("ed25519").publicKey.export({ format: "der", type: "spki" }).subarray(-32) };
    const v = verifyReceipt(receipt, { publicKey: other.rawPub });
    expect(v.valid).toBe(false);
    expect(v.reason).toBe("missing_public_key");
  });

  it("fails closed on missing, malformed or unsigned receipts", () => {
    expect(verifyReceipt(null).valid).toBe(false);
    expect(verifyReceipt(undefined).reason).toBe("missing_receipt");
    expect(verifyReceipt({}).reason).toBe("missing_receipt");
    expect(verifyReceipt("not a receipt").valid).toBe(false);
    const { receipt } = makeSignedReceipt();
    const unsigned = { ...receipt };
    delete unsigned.signature;
    expect(verifyReceipt(unsigned).reason).toBe("missing_signature");
    expect(verifyReceipt({ ...receipt, signature: "!!!" }).valid).toBe(false);
    const noKey = { ...receipt };
    noKey.key_id = "ed25519:" + "0".repeat(16);
    expect(verifyReceipt(noKey).reason).toBe("missing_public_key");
    expect(verifyReceipt(receipt, { publicKey: "zz" }).reason).toBe("invalid_public_key");
  });

  it("verifies independently of key order in the receipt", () => {
    const { receipt } = makeSignedReceipt();
    const reordered: Record<string, unknown> = {};
    for (const k of Object.keys(receipt).reverse()) reordered[k] = receipt[k];
    expect(verifyReceipt(reordered).valid).toBe(true);
  });
});
