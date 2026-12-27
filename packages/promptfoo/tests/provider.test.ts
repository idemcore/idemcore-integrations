import { afterEach, describe, expect, it } from "vitest";
import { generateKeyPairSync, sign as cryptoSign } from "node:crypto";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

import {
  IdemcoreProvider,
  ReceiptLedger,
  assertValidReceipt,
  canonicalReceiptBytes,
  createReceiptAssertion,
  promptToMessages,
  verifyReceipt,
  IDEMCORE_MODELS,
} from "../src/index.js";
import DefaultProvider from "../src/index.js";

const TEST_KEY = "test-key-not-a-secret";

type Call = { url: string; init: RequestInit; body: Record<string, any> };

function makeSignedReceipt(extra: Record<string, unknown> = {}) {
  const { privateKey, publicKey } = generateKeyPairSync("ed25519");
  const rawPub = publicKey
    .export({ format: "der", type: "spki" })
    .subarray(-32);
  const receipt: Record<string, unknown> = {
    schema_version: "r1",
    key_id: "ed25519-test-key",
    request_id: "req_001",
    model: "qwen3-30b-a3b-fp8",
    output_preview: "xin chao",
    public_key: rawPub.toString("base64url"),
    ...extra,
  };
  receipt.signature = cryptoSign(
    null,
    canonicalReceiptBytes(receipt),
    privateKey,
  ).toString("base64url");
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
        finish_reason: "stop",
      },
    ],
    usage: { prompt_tokens: 11, completion_tokens: 7, total_tokens: 18 },
    ...extra,
  };
}

function jsonFetch(
  responses: Array<{
    body?: unknown;
    status?: number;
    headers?: Record<string, string>;
    raw?: string;
  }>,
) {
  const calls: Call[] = [];
  const queue = [...responses];
  const fetchImpl = async (url: string, init?: RequestInit) => {
    calls.push({
      url,
      init: init ?? {},
      body: JSON.parse(String(init?.body ?? "{}")),
    });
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

function provider(
  fetchImpl: any,
  config: Record<string, unknown> = {},
  opts: Record<string, unknown> = {},
) {
  return new IdemcoreProvider({
    ...opts,
    config: { apiKey: TEST_KEY, fetch: fetchImpl, ...config },
  });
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

describe("exports and id()", () => {
  it("exports the class as default and named export", () => {
    expect(DefaultProvider).toBe(IdemcoreProvider);
  });

  it("id() defaults to idemcore:<model>", () => {
    expect(new IdemcoreProvider().id()).toBe("idemcore:qwen3-30b-a3b-fp8");
    expect(
      new IdemcoreProvider({ config: { model: "qwen3-vl-30b-a3b-fp8" } }).id(),
    ).toBe("idemcore:qwen3-vl-30b-a3b-fp8");
  });

  it("id() uses the configured id", () => {
    expect(
      new IdemcoreProvider({
        id: "my-idemcore",
        config: { model: "qwen3-vl-30b-a3b-fp8" },
      }).id(),
    ).toBe("my-idemcore");
  });
});

describe("configuration", () => {
  it("calls the default endpoint with the default model and bearer key", async () => {
    const { calls, fetchImpl } = jsonFetch([{ body: completion() }]);
    const res = await provider(fetchImpl).callApi("hi");
    expect(res.error).toBeUndefined();
    expect(calls[0]!.url).toBe("https://api.idemcore.net/v1/chat/completions");
    expect(calls[0]!.body.model).toBe("qwen3-30b-a3b-fp8");
    expect(
      (calls[0]!.init.headers as Record<string, string>).authorization,
    ).toBe("Bearer " + TEST_KEY);
    expect(calls[0]!.body.stream).toBe(false);
  });

  it("reads api key and base url from the environment", async () => {
    setEnv("IDEMCORE_API_KEY", "env-key");
    setEnv("IDEMCORE_BASE_URL", "https://example.test/v1/");
    const { calls, fetchImpl } = jsonFetch([{ body: completion() }]);
    await new IdemcoreProvider({ config: { fetch: fetchImpl } }).callApi("hi");
    expect(calls[0]!.url).toBe("https://example.test/v1/chat/completions");
    expect(
      (calls[0]!.init.headers as Record<string, string>).authorization,
    ).toBe("Bearer env-key");
  });

  it("supports all three hosted models and strips an idemcore/ prefix", async () => {
    for (const m of IDEMCORE_MODELS) {
      const { calls, fetchImpl } = jsonFetch([{ body: completion() }]);
      await provider(fetchImpl, { model: "idemcore/" + m }).callApi("hi");
      expect(calls[0]!.body.model).toBe(m);
    }
    expect(IDEMCORE_MODELS).toEqual([
      "qwen3-30b-a3b-fp8",
      "qwen3-coder-30b-a3b-fp8",
      "qwen3-vl-30b-a3b-fp8",
    ]);
  });

  it("returns an error response when the API key is missing", async () => {
    setEnv("IDEMCORE_API_KEY", undefined);
    const { calls, fetchImpl } = jsonFetch([{ body: completion() }]);
    const res = await new IdemcoreProvider({
      config: { fetch: fetchImpl },
    }).callApi("hi");
    expect(res.error).toMatch(/Missing Idemcore API key/);
    expect(calls.length).toBe(0);
  });
});

describe("temperature", () => {
  it("always sends temperature 0 even when config or extraBody set another value", async () => {
    const { calls, fetchImpl } = jsonFetch([{ body: completion() }]);
    const p = provider(fetchImpl, {
      temperature: 0.9,
      extraBody: { temperature: 1.5, stream: true, top_p: 0.5 },
    });
    await p.callApi("hi");
    expect(calls[0]!.body.temperature).toBe(0);
    expect(calls[0]!.body.stream).toBe(false);
    expect(calls[0]!.body.top_p).toBe(0.5);
    expect(p.temperature).toBe(0);
  });

  it("maps maxTokens and stop", async () => {
    const { calls, fetchImpl } = jsonFetch([{ body: completion() }]);
    await provider(fetchImpl, { maxTokens: 64, stop: ["END"] }).callApi("hi");
    expect(calls[0]!.body.max_tokens).toBe(64);
    expect(calls[0]!.body.stop).toEqual(["END"]);
  });
});

describe("prompts", () => {
  it("sends a plain string prompt as a user message", async () => {
    const { calls, fetchImpl } = jsonFetch([{ body: completion() }]);
    await provider(fetchImpl).callApi("What is 2+2?");
    expect(calls[0]!.body.messages).toEqual([
      { role: "user", content: "What is 2+2?" },
    ]);
  });

  it("parses a JSON-encoded chat message array", async () => {
    const chat = [
      { role: "system", content: "Be brief." },
      { role: "user", content: "Hello" },
      { role: "assistant", content: "Hi" },
      { role: "user", content: "Bye" },
    ];
    const { calls, fetchImpl } = jsonFetch([{ body: completion() }]);
    await provider(fetchImpl).callApi(JSON.stringify(chat));
    expect(calls[0]!.body.messages).toEqual(chat);
  });

  it("keeps JSON arrays that are not chat messages as plain text", () => {
    expect(promptToMessages("[1, 2, 3]")).toEqual([
      { role: "user", content: "[1, 2, 3]" },
    ]);
    expect(promptToMessages("[not json")).toEqual([
      { role: "user", content: "[not json" },
    ]);
  });

  it("prepends a configured system prompt", async () => {
    const { calls, fetchImpl } = jsonFetch([{ body: completion() }]);
    await provider(fetchImpl, {
      systemPrompt: "Answer in Vietnamese.",
    }).callApi(JSON.stringify([{ role: "user", content: "Hello" }]));
    expect(calls[0]!.body.messages).toEqual([
      { role: "system", content: "Answer in Vietnamese." },
      { role: "user", content: "Hello" },
    ]);
  });
});

describe("responses", () => {
  it("maps output and token usage", async () => {
    const { fetchImpl } = jsonFetch([{ body: completion("Xin chao") }]);
    const res = await provider(fetchImpl).callApi("hi");
    expect(res.output).toBe("Xin chao");
    expect(res.tokenUsage).toEqual({
      numRequests: 1,
      prompt: 11,
      completion: 7,
      total: 18,
    });
    expect((res.metadata as any).responseId).toBe("chatcmpl-1");
    expect((res.metadata as any).idemcore_receipt).toBeUndefined();
  });

  it("joins content parts", async () => {
    const { fetchImpl } = jsonFetch([
      {
        body: completion(
          null,
          {},
          {
            content: [
              { type: "text", text: "a" },
              { type: "text", text: "b" },
            ],
          },
        ),
      },
    ]);
    const res = await provider(fetchImpl).callApi("hi");
    expect(res.output).toBe("ab");
  });

  it("returns tool calls as output object when there is no text", async () => {
    const toolCalls = [
      { id: "c1", type: "function", function: { name: "f", arguments: "{}" } },
    ];
    const { fetchImpl } = jsonFetch([
      { body: completion(null, {}, { tool_calls: toolCalls }) },
    ]);
    const res = await provider(fetchImpl).callApi("hi");
    expect(res.output).toEqual({ tool_calls: toolCalls });
    expect((res.metadata as any).toolCalls).toEqual(toolCalls);
  });
});

describe("receipts", () => {
  it("attaches the signed receipt from the body to metadata.idemcore_receipt", async () => {
    const { receipt } = makeSignedReceipt();
    const { fetchImpl } = jsonFetch([
      { body: completion("ok", { idemcore_receipt: receipt }) },
    ]);
    const p = provider(fetchImpl);
    const res = await p.callApi("hi");
    const meta = (res.metadata as any).idemcore_receipt;
    expect(meta.receipt).toEqual(receipt);
    expect(meta.receiptSha256).toMatch(/^[0-9a-f]{64}$/);
    expect(verifyReceipt(res).valid).toBe(true);
    expect(verifyReceipt(res.metadata).valid).toBe(true);
  });

  it("reads the receipt from response headers", async () => {
    const { receipt } = makeSignedReceipt();
    const { fetchImpl } = jsonFetch([
      {
        body: completion("ok"),
        headers: {
          "x-idemcore-receipt": Buffer.from(JSON.stringify(receipt)).toString(
            "base64url",
          ),
        },
      },
    ]);
    const res = await provider(fetchImpl).callApi("hi");
    expect((res.metadata as any).idemcore_receipt.receipt).toEqual(receipt);
  });

  it("records receipts in the ledger and clears them", async () => {
    const a = makeSignedReceipt({ request_id: "a" }).receipt;
    const b = makeSignedReceipt({ request_id: "b" }).receipt;
    const { fetchImpl } = jsonFetch([
      { body: completion("1", { idemcore_receipt: a }) },
      { body: completion("2", { idemcore_receipt: b }) },
      { body: completion("3") },
    ]);
    const ledger = new ReceiptLedger();
    const p = provider(fetchImpl, { receiptLedger: ledger });
    await Promise.all([p.callApi("x"), p.callApi("y")]);
    await p.callApi("z");
    expect(p.ledger).toBe(ledger);
    expect(p.receipts.length).toBe(2);
    expect(p.receiptEntries.map((e) => e.responseId)).toEqual([
      "chatcmpl-1",
      "chatcmpl-1",
    ]);
    expect(p.lastReceipt).toEqual(p.receipts[1]);
    expect(p.lastReceiptEntry!.model).toBe("qwen3-30b-a3b-fp8");
    p.clearReceipts();
    expect(p.receipts).toEqual([]);
    expect(p.lastReceipt).toBeNull();
  });
});

describe("receiptLogPath", () => {
  const dirs: string[] = [];
  afterEach(async () => {
    for (const d of dirs.splice(0))
      await rm(d, { recursive: true, force: true });
  });

  it("appends one JSON line per call with receipt and test context", async () => {
    const dir = await mkdtemp(join(tmpdir(), "idemcore-pf-"));
    dirs.push(dir);
    const path = join(dir, "logs", "receipts.jsonl");
    const { receipt } = makeSignedReceipt();
    const { fetchImpl } = jsonFetch([
      { body: completion("1", { idemcore_receipt: receipt }) },
      { body: completion("2") },
      { body: completion("3", { idemcore_receipt: receipt }) },
    ]);
    const p = provider(fetchImpl, { receiptLogPath: path });
    await p.callApi("q1", {
      testIdx: 0,
      evaluationId: "eval-1",
      vars: { topic: "t" },
      prompt: { label: "p" },
    });
    await p.callApi("q2", { testIdx: 1 });
    await p.callApi("q3", { testIdx: 2 });
    const lines = (await readFile(path, "utf8"))
      .trim()
      .split("\n")
      .map((l) => JSON.parse(l));
    expect(lines.length).toBe(2);
    expect(lines[0].receipt).toEqual(receipt);
    expect(lines[0].receiptSha256).toMatch(/^[0-9a-f]{64}$/);
    expect(lines[0].model).toBe("qwen3-30b-a3b-fp8");
    expect(lines[0].prompt).toBe("q1");
    expect(lines[0].providerId).toBe("idemcore:qwen3-30b-a3b-fp8");
    expect(lines[0].test).toEqual({
      evaluationId: "eval-1",
      testIdx: 0,
      promptLabel: "p",
      vars: { topic: "t" },
    });
    expect(lines[1].prompt).toBe("q3");
  });

  it("reports a log write failure in metadata without dropping the output", async () => {
    const dir = await mkdtemp(join(tmpdir(), "idemcore-pf-"));
    dirs.push(dir);
    const blocker = join(dir, "file");
    await writeFile(blocker, "x");
    const { receipt } = makeSignedReceipt();
    const { fetchImpl } = jsonFetch([
      { body: completion("ok", { idemcore_receipt: receipt }) },
    ]);
    const res = await provider(fetchImpl, {
      receiptLogPath: join(blocker, "receipts.jsonl"),
    }).callApi("q");
    expect(res.output).toBe("ok");
    expect((res.metadata as any).receiptLogError).toBeTruthy();
  });
});

describe("assertValidReceipt", () => {
  async function responseWith(receipt?: Record<string, unknown>) {
    const { fetchImpl } = jsonFetch([
      { body: completion("ok", receipt ? { idemcore_receipt: receipt } : {}) },
    ]);
    return provider(fetchImpl).callApi("hi");
  }

  it("passes for a valid receipt", async () => {
    const { receipt } = makeSignedReceipt();
    const providerResponse = await responseWith(receipt);
    const g = assertValidReceipt("ok", { providerResponse });
    expect(g.pass).toBe(true);
    expect(g.score).toBe(1);
    expect((g.metadata as any).signatureVerified).toBe(true);
  });

  it("fails for a tampered receipt", async () => {
    const { receipt } = makeSignedReceipt();
    const providerResponse = await responseWith(receipt);
    (providerResponse.metadata as any).idemcore_receipt.receipt.output_preview =
      "changed";
    const g = assertValidReceipt("ok", { providerResponse });
    expect(g.pass).toBe(false);
    expect(g.score).toBe(0);
    expect(g.reason).toMatch(/verification failed/);
  });

  it("fails when the digest in metadata does not match", async () => {
    const { receipt } = makeSignedReceipt();
    const providerResponse = await responseWith(receipt);
    (providerResponse.metadata as any).idemcore_receipt.receiptSha256 =
      "0".repeat(64);
    expect(assertValidReceipt("ok", { providerResponse }).pass).toBe(false);
  });

  it("fails when the receipt is missing, unless not required", async () => {
    const providerResponse = await responseWith();
    expect(assertValidReceipt("ok", { providerResponse }).pass).toBe(false);
    expect(assertValidReceipt("ok", {}).pass).toBe(false);
    const g = createReceiptAssertion({ requireReceipt: false })("ok", {
      providerResponse,
    });
    expect(g.pass).toBe(true);
  });

  it("honours an explicit public key", async () => {
    const { receipt, rawPub } = makeSignedReceipt();
    const other = makeSignedReceipt().rawPub;
    const providerResponse = await responseWith(receipt);
    expect(
      createReceiptAssertion({ publicKey: rawPub })("ok", { providerResponse })
        .pass,
    ).toBe(true);
    expect(
      createReceiptAssertion({ publicKey: other })("ok", { providerResponse })
        .pass,
    ).toBe(false);
  });

  it("reads receipt metadata from context.metadata or a JSON output", async () => {
    const { receipt } = makeSignedReceipt();
    const providerResponse = await responseWith(receipt);
    const meta = providerResponse.metadata as any;
    expect(assertValidReceipt("ok", { metadata: meta }).pass).toBe(true);
    expect(
      assertValidReceipt(JSON.stringify({ metadata: meta }), {}).pass,
    ).toBe(true);
  });
});

describe("verifyReceipt", () => {
  it("verifies offline and detects tampering", () => {
    const { receipt } = makeSignedReceipt();
    expect(verifyReceipt(receipt).valid).toBe(true);
    expect(verifyReceipt({ ...receipt, model: "other" }).valid).toBe(false);
    const unsigned = { ...receipt };
    delete unsigned.signature;
    expect(verifyReceipt(unsigned).reason).toBe("missing_signature");
  });
});

describe("error handling", () => {
  it("returns an error on HTTP failure", async () => {
    const { fetchImpl } = jsonFetch([
      { status: 429, body: { error: { message: "rate limited" } } },
    ]);
    const res = await provider(fetchImpl).callApi("hi");
    expect(res.error).toMatch(/HTTP 429/);
    expect(res.error).toMatch(/rate limited/);
    expect(res.output).toBeUndefined();
  });

  it("returns an error on network failure", async () => {
    const fetchImpl = async () => {
      throw new Error("socket hang up");
    };
    const res = await provider(fetchImpl).callApi("hi");
    expect(res.error).toMatch(/socket hang up/);
  });

  it("returns an error on invalid JSON", async () => {
    const { fetchImpl } = jsonFetch([{ raw: "<html>" }]);
    const res = await provider(fetchImpl).callApi("hi");
    expect(res.error).toMatch(/not valid JSON/);
  });

  it("returns an error when aborted", async () => {
    const controller = new AbortController();
    controller.abort();
    const fetchImpl = async (_url: string, init?: RequestInit) => {
      init?.signal?.throwIfAborted();
      return new Response("{}");
    };
    const res = await provider(fetchImpl).callApi("hi", undefined, {
      abortSignal: controller.signal,
    });
    expect(res.error).toMatch(/Idemcore request failed/);
  });
});
