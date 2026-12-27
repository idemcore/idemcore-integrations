import { afterEach, describe, expect, it } from "vitest";
import { generateKeyPairSync, sign as cryptoSign } from "node:crypto";
import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

import {
  FallbackHeliconeLogger,
  HeliconeLogClient,
  IdemcoreAPIError,
  IdemcoreConfigError,
  IdemcoreHeliconeClient,
  IdemcoreReceiptError,
  ReceiptLedger,
  canonicalPayloadPath,
  canonicalReceiptBytes,
  classifyTarget,
  computeReceiptSha256,
  createIdemcoreHeliconeClient,
  propertyHeaderName,
  propertyHeaders,
  recordReceiptInHelicone,
  redactedReceipt,
  sanitizeMetadata,
  verifyReceipt,
  IDEMCORE_MODELS,
} from "../src/index.js";
import createDefault from "../src/index.js";

const TEST_KEY = "test-idemcore-placeholder-value";
const TEST_HK = "test-helicone-placeholder-value";
type Call = { url: string; init: RequestInit; headers: Record<string, string>; body: Record<string, any> };
const tmpDirs: string[] = [];
const savedEnv: Record<string, string | undefined> = {};

function setEnv(name: string, value: string | undefined) {
  if (!(name in savedEnv)) savedEnv[name] = process.env[name];
  if (value === undefined) delete process.env[name];
  else process.env[name] = value;
}

afterEach(async () => {
  while (tmpDirs.length) await rm(tmpDirs.pop()!, { recursive: true, force: true });
  for (const [k, v] of Object.entries(savedEnv)) {
    if (v === undefined) delete process.env[k];
    else process.env[k] = v;
    delete savedEnv[k];
  }
});

async function tmpFile(name = "receipts.jsonl") {
  const d = await mkdtemp(join(tmpdir(), "idemcore-helicone-js-"));
  tmpDirs.push(d);
  return join(d, name);
}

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
  return { receipt, privateKey, publicKey, rawPub };
}

function completion(
  content: string | null,
  receipt?: Record<string, unknown> | null,
  id = "chatcmpl-1",
  model = "qwen3-30b-a3b-fp8",
) {
  const body: Record<string, unknown> = {
    id,
    object: "chat.completion",
    model,
    choices: [{ index: 0, message: { role: "assistant", content }, finish_reason: "stop" }],
    usage: { prompt_tokens: 11, completion_tokens: 7, total_tokens: 18 },
  };
  if (receipt) body.idemcore_receipt = receipt;
  return body;
}

function headerMap(init?: RequestInit): Record<string, string> {
  const out: Record<string, string> = {};
  const h = init?.headers;
  if (!h) return out;
  if (h instanceof Headers) h.forEach((v, k) => (out[k.toLowerCase()] = v));
  else if (Array.isArray(h)) for (const [k, v] of h) out[k.toLowerCase()] = v;
  else for (const [k, v] of Object.entries(h)) out[k.toLowerCase()] = String(v);
  return out;
}

/** Mock fetch: chat responses come from `responses`; Helicone log posts are recorded separately. */
function jsonFetch(
  responses: Array<{ body?: unknown; status?: number; headers?: Record<string, string>; raw?: string }>,
  logStatus = 200,
) {
  const calls: Call[] = [];
  const logs: Call[] = [];
  const queue = [...responses];
  const fetchImpl = async (url: string, init?: RequestInit) => {
    const call: Call = { url, init: init ?? {}, headers: headerMap(init), body: JSON.parse(String(init?.body ?? "{}")) };
    if (!url.endsWith("/chat/completions")) {
      logs.push(call);
      return new Response("{}", { status: logStatus, headers: { "content-type": "application/json" } });
    }
    calls.push(call);
    const next = queue.length > 1 ? queue.shift()! : (queue[0] ?? { body: completion("ok") });
    return new Response(next.raw ?? JSON.stringify(next.body), {
      status: next.status ?? 200,
      headers: { "content-type": "application/json", ...(next.headers ?? {}) },
    });
  };
  return { calls, logs, fetchImpl };
}

describe("package exports", () => {
  it("exports the factory as default", () => {
    expect(createDefault).toBe(createIdemcoreHeliconeClient);
  });

  it("lists the 3 hosted models", () => {
    expect([...IDEMCORE_MODELS]).toEqual(["qwen3-30b-a3b-fp8", "qwen3-coder-30b-a3b-fp8", "qwen3-vl-30b-a3b-fp8"]);
  });
});

describe("configuration", () => {
  it("requires an Idemcore API key at request time and reads it from IDEMCORE_API_KEY", async () => {
    setEnv("IDEMCORE_API_KEY", undefined);
    setEnv("HELICONE_API_KEY", undefined);
    const { fetchImpl } = jsonFetch([{ body: completion("hi") }]);
    const missing = new IdemcoreHeliconeClient({ fetch: fetchImpl });
    await expect(missing.chat("hi")).rejects.toBeInstanceOf(IdemcoreConfigError);
    setEnv("IDEMCORE_API_KEY", TEST_KEY);
    const { calls, fetchImpl: f2 } = jsonFetch([{ body: completion("hi") }]);
    await new IdemcoreHeliconeClient({ fetch: f2 }).chat("hi");
    expect(calls[0]!.headers.authorization).toBe("Bearer " + TEST_KEY);
  });

  it("rejects unsupported models, modes, and non-zero temperature", () => {
    expect(() => new IdemcoreHeliconeClient({ apiKey: TEST_KEY, model: "other-model" })).toThrow(IdemcoreConfigError);
    expect(() => new IdemcoreHeliconeClient({ apiKey: TEST_KEY, mode: "sideways" })).toThrow(IdemcoreConfigError);
    const c = new IdemcoreHeliconeClient({ apiKey: TEST_KEY });
    expect(() => c.buildPayload("hi", { temperature: 0.7 })).toThrow(IdemcoreConfigError);
    expect(() => c.buildPayload("hi", { extraBody: { temperature: 1 } })).toThrow(IdemcoreConfigError);
    expect(() => new IdemcoreHeliconeClient({ apiKey: TEST_KEY, extraBody: { temperature: 0.5 } })).toThrow(
      IdemcoreConfigError,
    );
    expect(c.buildPayload("hi", { temperature: 0 }).temperature).toBe(0);
  });

  it("requires a Helicone API key in proxy mode", () => {
    setEnv("HELICONE_API_KEY", undefined);
    expect(() => new IdemcoreHeliconeClient({ apiKey: TEST_KEY, mode: "proxy" })).toThrow(IdemcoreConfigError);
    setEnv("HELICONE_API_KEY", TEST_HK);
    const c = new IdemcoreHeliconeClient({ apiKey: TEST_KEY, useProxy: true });
    expect(c.mode).toBe("proxy");
  });
});

describe("direct mode (manual / async logging)", () => {
  it("sends directly to the Idemcore API and logs receipt properties and score 1.0", async () => {
    const { receipt } = makeSignedReceipt();
    const { calls, fetchImpl } = jsonFetch([{ body: completion("Hello", receipt) }]);
    const logger = new FallbackHeliconeLogger();
    const client = new IdemcoreHeliconeClient({ apiKey: TEST_KEY, fetch: fetchImpl, heliconeLogger: logger });
    const r = await client.chat("Hi");
    expect(r.content).toBe("Hello");
    expect(r.mode).toBe("direct");
    expect(r.receiptVerified).toBe(true);
    expect(r.scoreValue).toBe(1.0);
    expect(r.logged).toBe(true);
    expect(calls[0]!.url).toBe("https://api.idemcore.net/v1/chat/completions");
    expect(calls[0]!.headers["helicone-auth"]).toBeUndefined();
    expect(calls[0]!.body.temperature).toBe(0);
    expect(calls[0]!.body.model).toBe("qwen3-30b-a3b-fp8");
    expect(logger.entries).toHaveLength(1);
    const props = logger.properties[0]!;
    expect(props["idemcore.receipt.present"]).toBe(true);
    expect(props["idemcore.receipt.sha256"]).toBe(computeReceiptSha256(receipt));
    expect(props["idemcore.receipt.verified"]).toBe(true);
    expect(props["idemcore.receipt.key_id"]).toBe("ed25519-test-key");
    expect(props["idemcore.receipt.reason"]).toBeUndefined();
    expect(props["idemcore.temperature"]).toBe(0);
    expect(props["idemcore.mode"]).toBe("direct");
    expect(props.idemcore_receipt_verified).toBe(1.0);
    expect(logger.scores[0]).toEqual({ idemcore_receipt_verified: 1.0 });
    expect(r.logId).toBe(logger.entries[0]!.id);
    expect(client.ledger.receipts).toHaveLength(1);
  });

  it("enforces temperature 0 in the request body", async () => {
    const { fetchImpl, calls } = jsonFetch([{ body: completion("x") }]);
    const c = new IdemcoreHeliconeClient({ apiKey: TEST_KEY, fetch: fetchImpl, temperature: 0.9 });
    await c.chat([{ role: "user", content: "a" }], { extraBody: { top_p: 1, model: "ignored" } });
    expect(calls[0]!.body.temperature).toBe(0);
    expect(calls[0]!.body.model).toBe("qwen3-30b-a3b-fp8");
    expect(calls[0]!.body.top_p).toBe(1);
  });

  it("supports all 3 hosted models and per-call model override", async () => {
    for (const model of IDEMCORE_MODELS) {
      const { calls, fetchImpl } = jsonFetch([{ body: completion("x", null, "id", model) }]);
      const c = new IdemcoreHeliconeClient({ apiKey: TEST_KEY, fetch: fetchImpl, model });
      await c.chat("hi");
      expect(calls[0]!.body.model).toBe(model);
    }
    const { calls, fetchImpl } = jsonFetch([{ body: completion("x") }]);
    const c = new IdemcoreHeliconeClient({ apiKey: TEST_KEY, fetch: fetchImpl });
    await c.chat("hi", { model: "qwen3-vl-30b-a3b-fp8" });
    expect(calls[0]!.body.model).toBe("qwen3-vl-30b-a3b-fp8");
    await expect(c.chat("hi", { model: "nope" })).rejects.toBeInstanceOf(IdemcoreConfigError);
  });

  it("uses a custom baseUrl", async () => {
    const { calls, fetchImpl } = jsonFetch([{ body: completion("x") }]);
    await new IdemcoreHeliconeClient({ apiKey: TEST_KEY, fetch: fetchImpl, baseUrl: "https://api.example.test/v1/" }).chat("hi");
    expect(calls[0]!.url).toBe("https://api.example.test/v1/chat/completions");
  });

  it("extracts a receipt delivered in the x-idemcore-receipt header", async () => {
    const { receipt } = makeSignedReceipt();
    const { fetchImpl } = jsonFetch([
      { body: completion("x"), headers: { "x-idemcore-receipt": Buffer.from(JSON.stringify(receipt)).toString("base64") } },
    ]);
    const logger = new FallbackHeliconeLogger();
    const r = await new IdemcoreHeliconeClient({ apiKey: TEST_KEY, fetch: fetchImpl, heliconeLogger: logger }).chat("hi");
    expect(r.receipt).not.toBeNull();
    expect(typeof r.receiptVerified).toBe("boolean");
  });

  it("retries transient HTTP errors and raises IdemcoreAPIError on failures", async () => {
    const { calls, fetchImpl } = jsonFetch([{ status: 503, body: {} }, { body: completion("ok") }]);
    const r = await new IdemcoreHeliconeClient({ apiKey: TEST_KEY, fetch: fetchImpl }).chat("hi");
    expect(r.content).toBe("ok");
    expect(calls).toHaveLength(2);
    const bad = jsonFetch([{ status: 401, body: { error: { message: "bad key " + TEST_KEY } } }]);
    const err = await new IdemcoreHeliconeClient({ apiKey: TEST_KEY, fetch: bad.fetchImpl })
      .chat("hi")
      .catch((e: unknown) => e);
    expect(err).toBeInstanceOf(IdemcoreAPIError);
    expect((err as Error).message).not.toContain(TEST_KEY);
    const invalid = jsonFetch([{ raw: "not json" }]);
    await expect(new IdemcoreHeliconeClient({ apiKey: TEST_KEY, fetch: invalid.fetchImpl }).chat("hi")).rejects.toBeInstanceOf(
      IdemcoreAPIError,
    );
  });

  it("uses the HTTP HeliconeLogClient when HELICONE_API_KEY is set, sending the key in the header", async () => {
    setEnv("HELICONE_API_KEY", TEST_HK);
    const { receipt } = makeSignedReceipt();
    const { logs, fetchImpl } = jsonFetch([{ body: completion("x", receipt) }]);
    const c = new IdemcoreHeliconeClient({ apiKey: TEST_KEY, fetch: fetchImpl });
    expect(c.heliconeLogger).toBeInstanceOf(HeliconeLogClient);
    const r = await c.chat("hi");
    expect(r.logged).toBe(true);
    expect(logs).toHaveLength(1);
    expect(logs[0]!.headers.authorization).toBe("Bearer " + TEST_HK);
    expect(JSON.stringify(logs[0]!.body)).not.toContain(TEST_HK);
    expect(JSON.stringify(logs[0]!.body)).not.toContain(TEST_KEY);
    expect(logs[0]!.body.properties["idemcore.receipt.verified"]).toBe(true);
  });

  it("uses the HTTP HeliconeLogClient when heliconeLogUrl is set, and survives log failures", async () => {
    const { logs, fetchImpl } = jsonFetch([{ body: completion("x") }], 500);
    const c = new IdemcoreHeliconeClient({
      apiKey: TEST_KEY,
      fetch: fetchImpl,
      heliconeLogUrl: "https://logs.example.test/custom/v1/log",
    });
    expect((c.heliconeLogger as HeliconeLogClient).logUrl).toBe("https://logs.example.test/custom/v1/log");
    const r = await c.chat("hi");
    expect(r.content).toBe("x");
    expect(r.logged).toBe(false);
    expect(logs).toHaveLength(1);
    expect((c.heliconeLogger as HeliconeLogClient).failures).toBe(1);
  });
});

describe("proxy header mode", () => {
  it("routes through the Helicone gateway with Helicone-* headers and captures Helicone-Id", async () => {
    const { receipt } = makeSignedReceipt();
    const { calls, fetchImpl } = jsonFetch([
      { body: completion("Proxied", receipt), headers: { "Helicone-Id": "hc-req-123" } },
    ]);
    const logger = new FallbackHeliconeLogger();
    const client = new IdemcoreHeliconeClient({
      apiKey: TEST_KEY,
      heliconeApiKey: TEST_HK,
      mode: "proxy",
      fetch: fetchImpl,
      heliconeLogger: logger,
      properties: { team: "evals", api_key: "should-drop", note: "contains " + TEST_HK },
      userId: "user-123",
      sessionId: "session-456",
    });
    const r = await client.chat("Hi", { properties: { "bad key!": "a\nb" } });
    expect(calls[0]!.url).toBe("https://gateway.helicone.ai/v1/chat/completions");
    const h = calls[0]!.headers;
    expect(h["helicone-auth"]).toBe("Bearer " + TEST_HK);
    expect(h["helicone-target-url"]).toBe("https://api.idemcore.net/v1");
    expect(h.authorization).toBe("Bearer " + TEST_KEY);
    expect(h["helicone-property-team"]).toBe("evals");
    expect(h["helicone-property-api_key"]).toBeUndefined();
    expect(h["helicone-property-note"]).toBe("contains [redacted]");
    expect(h["helicone-property-bad-key"]).toBe("a b");
    expect(h["helicone-user-id"]).toBe("user-123");
    expect(h["helicone-session-id"]).toBe("session-456");
    expect(calls[0]!.body.temperature).toBe(0);
    expect(r.heliconeId).toBe("hc-req-123");
    expect(r.mode).toBe("proxy");
    expect(logger.entries).toHaveLength(1);
    expect(logger.entries[0]!.helicone_id).toBe("hc-req-123");
    expect(logger.properties[0]!["idemcore.receipt.verified"]).toBe(true);
    expect(logger.properties[0]!["idemcore.mode"]).toBe("proxy");
  });

  it("supports a custom proxy URL, which selects proxy mode", async () => {
    const { calls, fetchImpl } = jsonFetch([{ body: completion("x") }]);
    const c = new IdemcoreHeliconeClient({
      apiKey: TEST_KEY,
      heliconeApiKey: TEST_HK,
      heliconeProxyUrl: "https://proxy.example.test/v1",
      fetch: fetchImpl,
    });
    expect(c.mode).toBe("proxy");
    const r = await c.chat("hi");
    expect(calls[0]!.url).toBe("https://proxy.example.test/v1/chat/completions");
    expect(r.heliconeId).toBeNull();
    expect(c.heliconeLogger).toBeInstanceOf(FallbackHeliconeLogger);
  });

  it("records a receipt post-call after proxy mode, correlated with Helicone-Id", async () => {
    const { receipt } = makeSignedReceipt();
    const { fetchImpl } = jsonFetch([{ body: completion("x", receipt), headers: { "helicone-id": "hc-9" } }]);
    const client = new IdemcoreHeliconeClient({ apiKey: TEST_KEY, heliconeApiKey: TEST_HK, mode: "proxy", fetch: fetchImpl, heliconeLogger: null });
    const r = await client.chat("hi");
    expect(r.logged).toBe(false);
    const target = new FallbackHeliconeLogger();
    const rec = await client.recordReceipt(r.receipt, { target, heliconeId: r.heliconeId, attachReceipt: true });
    expect(rec.valid).toBe(true);
    expect(target.entries[0]!.helicone_id).toBe("hc-9");
    expect(Object.keys(target.entries[0]!.payloads as object)[0]).toBe("receipts/" + computeReceiptSha256(receipt) + ".json");
  });

  it("sanitizes property header names and values", () => {
    expect(propertyHeaderName("Helicone-Property-team")).toBe("Helicone-Property-team");
    expect(propertyHeaderName("a b/c")).toBe("Helicone-Property-a-b-c");
    const headers = propertyHeaders(
      { ok: true, token: "x", nested: { b: 2, a: 1 }, authorization: "Bearer abc", secret_value: TEST_KEY },
      { secrets: [TEST_KEY] },
    );
    expect(headers["Helicone-Property-ok"]).toBe("true");
    expect(headers["Helicone-Property-token"]).toBeUndefined();
    expect(headers["Helicone-Property-authorization"]).toBeUndefined();
    expect(headers["Helicone-Property-nested"]).toBe('{"a":1,"b":2}');
    expect(JSON.stringify(headers)).not.toContain(TEST_KEY);
  });
});

describe("receipt failures", () => {
  it("records 0.0 with a reason when the receipt is missing", async () => {
    const logger = new FallbackHeliconeLogger();
    const { fetchImpl } = jsonFetch([{ body: completion("x") }]);
    const r = await new IdemcoreHeliconeClient({ apiKey: TEST_KEY, fetch: fetchImpl, heliconeLogger: logger }).chat("hi");
    expect(r.receiptVerified).toBe(false);
    expect(r.scoreValue).toBe(0.0);
    const p = logger.properties[0]!;
    expect(p["idemcore.receipt.present"]).toBe(false);
    expect(p["idemcore.receipt.verified"]).toBe(false);
    expect(p["idemcore.receipt.reason"]).toBe("missing_receipt");
    expect(p.idemcore_receipt_verified).toBe(0.0);
  });

  it("records 0.0 for a tampered receipt", async () => {
    const { receipt } = makeSignedReceipt();
    const tampered = { ...receipt, output_preview: "changed" };
    const logger = new FallbackHeliconeLogger();
    const { fetchImpl } = jsonFetch([{ body: completion("x", tampered) }]);
    const r = await new IdemcoreHeliconeClient({ apiKey: TEST_KEY, fetch: fetchImpl, heliconeLogger: logger }).chat("hi");
    expect(r.receiptVerified).toBe(false);
    expect(r.scoreValue).toBe(0.0);
    expect(logger.properties[0]!["idemcore.receipt.reason"]).toBe("invalid_signature");
  });

  it("records 0.0 for a malformed receipt", async () => {
    const rec = await recordReceiptInHelicone(null, { signature: 12345, public_key: {} } as never, {
      receiptSha256: "not-a-digest",
    });
    expect(rec.valid).toBe(false);
    expect(rec.scoreValue).toBe(0.0);
  });

  it("fails with a wrong public key", () => {
    const { receipt } = makeSignedReceipt();
    const other = generateKeyPairSync("ed25519").publicKey.export({ format: "der", type: "spki" }).subarray(-32);
    expect(verifyReceipt(receipt, { publicKey: other }).valid).toBe(false);
  });

  it("strictReceipts records the failed properties and 0.0 score, then throws (fail-closed)", async () => {
    const logger = new FallbackHeliconeLogger();
    const { fetchImpl } = jsonFetch([{ body: completion("x") }]);
    const c = new IdemcoreHeliconeClient({ apiKey: TEST_KEY, fetch: fetchImpl, heliconeLogger: logger, strictReceipts: true });
    const err = await c.chat("hi").catch((e: unknown) => e);
    expect(err).toBeInstanceOf(IdemcoreReceiptError);
    expect(logger.entries).toHaveLength(1);
    expect(logger.scores[0]).toEqual({ idemcore_receipt_verified: 0.0 });
  });

  it("strictReceipts does not throw for a valid receipt, and strict proxy mode records then throws", async () => {
    const { receipt } = makeSignedReceipt();
    const ok = jsonFetch([{ body: completion("x", receipt) }]);
    const r = await new IdemcoreHeliconeClient({ apiKey: TEST_KEY, fetch: ok.fetchImpl, strictReceipts: true }).chat("hi");
    expect(r.receiptVerified).toBe(true);

    const logger = new FallbackHeliconeLogger();
    const bad = jsonFetch([{ body: completion("x"), headers: { "helicone-id": "hc-s" } }]);
    const c = new IdemcoreHeliconeClient({
      apiKey: TEST_KEY,
      heliconeApiKey: TEST_HK,
      mode: "proxy",
      fetch: bad.fetchImpl,
      heliconeLogger: logger,
      strictReceipts: true,
    });
    await expect(c.chat("hi")).rejects.toBeInstanceOf(IdemcoreReceiptError);
    expect(logger.entries[0]!.helicone_id).toBe("hc-s");
    expect(logger.scores[0]).toEqual({ idemcore_receipt_verified: 0.0 });
  });

  it("recordReceiptInHelicone with strictReceipts throws IdemcoreReceiptError after recording", async () => {
    const logger = new FallbackHeliconeLogger();
    await expect(recordReceiptInHelicone(logger, null, { strictReceipts: true })).rejects.toBeInstanceOf(
      IdemcoreReceiptError,
    );
    expect(logger.entries).toHaveLength(1);
  });

  it("records unverified metadata when verification is disabled", async () => {
    const { receipt } = makeSignedReceipt();
    const logger = new FallbackHeliconeLogger();
    const { fetchImpl } = jsonFetch([{ body: completion("x", receipt) }]);
    const r = await new IdemcoreHeliconeClient({
      apiKey: TEST_KEY,
      fetch: fetchImpl,
      heliconeLogger: logger,
      verifyReceipts: false,
    }).chat("hi");
    expect(r.scoreValue).toBeNull();
    expect(logger.properties[0]!["idemcore.receipt.verified"]).toBe(false);
  });
});

describe("payloads and redaction", () => {
  it("includes the redacted canonical receipt as receipts/<sha256>.json when requested", async () => {
    const { receipt } = makeSignedReceipt({ compute_device: "internal-device", authorization: "Bearer zzz" });
    const logger = new FallbackHeliconeLogger();
    const { fetchImpl } = jsonFetch([{ body: completion("x", receipt) }]);
    await new IdemcoreHeliconeClient({ apiKey: TEST_KEY, fetch: fetchImpl, heliconeLogger: logger, attachReceipts: true }).chat("hi");
    const payloads = logger.payloads();
    const key = Object.keys(payloads)[0]!;
    expect(key.endsWith("receipts/" + computeReceiptSha256(receipt) + ".json")).toBe(true);
    const content = payloads[key] as Record<string, unknown>;
    expect(content.signature).toBeUndefined();
    expect(content.public_key).toBeUndefined();
    expect(content.compute_device).toBeUndefined();
    expect(content.authorization).toBeUndefined();
    expect(content.key_id).toBe("ed25519-test-key");
  });

  it("does not include a payload by default", async () => {
    const { receipt } = makeSignedReceipt();
    const logger = new FallbackHeliconeLogger();
    const { fetchImpl } = jsonFetch([{ body: completion("x", receipt) }]);
    const r = await new IdemcoreHeliconeClient({ apiKey: TEST_KEY, fetch: fetchImpl, heliconeLogger: logger }).chat("hi");
    expect(r.payloadPath).toBeNull();
    expect(logger.entries[0]!.payloads).toBeUndefined();
  });

  it("redactedReceipt and sanitizeMetadata strip secrets and signatures", () => {
    const { receipt } = makeSignedReceipt();
    const red = redactedReceipt(receipt);
    expect(red.signature).toBeUndefined();
    expect(red.public_key).toBeUndefined();
    expect(JSON.stringify(red)).not.toContain(String(receipt.signature));
    const clean = sanitizeMetadata({ token: "a", password: "b", keep: "c", nested: { apiKey: "d", e: "Bearer abcdef" } });
    expect(clean).toEqual({ keep: "c", nested: { e: "[redacted]" } });
    expect(canonicalPayloadPath("XYZ")).toBeNull();
    expect(canonicalPayloadPath("A".repeat(64))).toBe("receipts/" + "a".repeat(64) + ".json");
  });

  it("dedicated no-API-key/secret/compute leakage check over properties, headers, logs, metadata, scores, and payloads", async () => {
    setEnv("IDEMCORE_API_KEY", TEST_KEY);
    setEnv("HELICONE_API_KEY", TEST_HK);
    const { receipt } = makeSignedReceipt({
      compute_backend: "internal-compute-value",
      internal_node: "node-secret",
      api_key: TEST_KEY,
    });
    const userProps = {
      team: "evals",
      token: "leak-token",
      api_key: TEST_KEY,
      password: "pw",
      authorization: "Bearer " + TEST_HK,
      echo: "keys " + TEST_KEY + " and " + TEST_HK,
    };
    const seen: string[] = [];

    // Proxy mode with in-memory logger.
    const proxyLogger = new FallbackHeliconeLogger();
    const p = jsonFetch([{ body: completion("answer " + TEST_KEY, receipt), headers: { "helicone-id": "hc-1" } }]);
    const pc = new IdemcoreHeliconeClient({
      apiKey: TEST_KEY,
      heliconeApiKey: TEST_HK,
      mode: "proxy",
      fetch: p.fetchImpl,
      heliconeLogger: proxyLogger,
      properties: userProps,
      attachReceipts: true,
    });
    const pr = await pc.chat("hi " + TEST_HK, { properties: userProps });
    seen.push(JSON.stringify(proxyLogger.toJSON()), JSON.stringify(pr.properties), JSON.stringify(pr.metadata), JSON.stringify(pr.entry), JSON.stringify(pr.scores));
    const sentHeaders = { ...p.calls[0]!.headers };
    delete sentHeaders.authorization;
    delete sentHeaders["helicone-auth"];
    seen.push(JSON.stringify(sentHeaders));

    // Direct mode with HTTP logging.
    const d = jsonFetch([{ body: completion("answer", receipt) }]);
    const dc = new IdemcoreHeliconeClient({ fetch: d.fetchImpl, properties: userProps, attachReceipts: true });
    const dr = await dc.chat("hi");
    seen.push(JSON.stringify(d.logs.map((l) => l.body)), JSON.stringify(dr.entry));

    // Failure paths: missing and tampered receipts, strict mode.
    const m = jsonFetch([{ body: completion("x") }]);
    const ml = new FallbackHeliconeLogger();
    await new IdemcoreHeliconeClient({ apiKey: TEST_KEY, heliconeApiKey: TEST_HK, fetch: m.fetchImpl, heliconeLogger: ml, strictReceipts: false, properties: userProps }).chat("hi");
    const t = jsonFetch([{ body: completion("x", { ...receipt, output_preview: "tampered" }) }]);
    await new IdemcoreHeliconeClient({ apiKey: TEST_KEY, heliconeApiKey: TEST_HK, fetch: t.fetchImpl, heliconeLogger: ml, attachReceipts: true }).chat("hi");
    await new IdemcoreHeliconeClient({ apiKey: TEST_KEY, heliconeApiKey: TEST_HK, fetch: m.fetchImpl, heliconeLogger: ml, strictReceipts: true })
      .chat("hi")
      .catch(() => undefined);
    seen.push(JSON.stringify(ml.toJSON()));

    // Helper on other targets.
    const dict: Record<string, unknown> = {};
    const list: unknown[] = [];
    await recordReceiptInHelicone(dict, receipt, { attachReceipt: true, extraMetadata: userProps, secrets: [TEST_KEY, TEST_HK] });
    await recordReceiptInHelicone(list, receipt, { attachReceipt: true, extraMetadata: userProps, secrets: [TEST_KEY, TEST_HK] });
    seen.push(JSON.stringify(dict), JSON.stringify(list));

    const all = seen.join("\n");
    for (const secret of [
      TEST_KEY,
      TEST_HK,
      "Bearer ",
      String(receipt.signature),
      String(receipt.public_key),
      "internal-compute-value",
      "node-secret",
      "leak-token",
    ]) {
      expect(all).not.toContain(secret);
    }
  });
});

describe("recordReceiptInHelicone targets", () => {
  it("classifies loggers, HTTP clients, collectors, and property objects", () => {
    expect(classifyTarget(new FallbackHeliconeLogger())).toBe("logger");
    expect(classifyTarget(new HeliconeLogClient("k"))).toBe("http");
    expect(classifyTarget([])).toBe("list");
    expect(classifyTarget({})).toBe("dict");
    expect(classifyTarget({ properties: {} })).toBe("properties");
    expect(classifyTarget(() => undefined)).toBe("callable");
    expect(classifyTarget(null)).toBeNull();
  });

  it("supports duck-typed loggers with log, record, logRequest, async log, and functions", async () => {
    const { receipt } = makeSignedReceipt();
    const got: unknown[] = [];
    const a = { log: (e: unknown) => (got.push(e), "log-1") };
    const b = { record: (e: unknown) => void got.push(e) };
    const c = { logRequest: async (e: unknown) => void got.push(e) };
    const d = (e: unknown) => void got.push(e);
    const ra = await recordReceiptInHelicone(a, receipt);
    await recordReceiptInHelicone(b, receipt);
    const rc = await recordReceiptInHelicone(c, receipt);
    const rd = await recordReceiptInHelicone(d, receipt);
    expect(ra.logId).toBe("log-1");
    expect(rc.recorded).toBe(true);
    expect(rd.recorded).toBe(true);
    expect(got).toHaveLength(4);
    const failing = { log: () => { throw new Error("boom"); } };
    expect((await recordReceiptInHelicone(failing, receipt)).recorded).toBe(false);
  });

  it("records into dict, list, and properties-object targets", async () => {
    const { receipt } = makeSignedReceipt();
    const dict: Record<string, unknown> = {};
    const list: unknown[] = [];
    const obj = { metadata: { existing: 1 } as Record<string, unknown> };
    expect((await recordReceiptInHelicone(dict, receipt)).recorded).toBe(true);
    expect((await recordReceiptInHelicone(list, receipt)).recorded).toBe(true);
    expect((await recordReceiptInHelicone(obj, receipt)).recorded).toBe(true);
    expect((dict.logs as unknown[]).length).toBe(1);
    expect((dict.properties as Record<string, unknown>)["idemcore.receipt.verified"]).toBe(true);
    expect(list).toHaveLength(1);
    expect(obj.metadata.existing).toBe(1);
    expect(obj.metadata.idemcore_receipt_verified).toBe(1.0);
  });

  it("posts through HeliconeLogClient with the key in the Authorization header", async () => {
    const { receipt } = makeSignedReceipt();
    const { logs, fetchImpl } = jsonFetch([]);
    const http = new HeliconeLogClient(TEST_HK, { fetch: fetchImpl });
    const rec = await recordReceiptInHelicone(http, receipt, { attachReceipt: true });
    expect(rec.recorded).toBe(true);
    expect(rec.targetKind).toBe("http");
    expect(logs[0]!.url).toBe("https://api.worker.helicone.ai/custom/v1/log");
    expect(logs[0]!.headers.authorization).toBe("Bearer " + TEST_HK);
    expect(JSON.stringify(logs[0]!.body)).not.toContain(TEST_HK);
    expect(String(http)).not.toContain(TEST_HK);
  });

  it("FallbackHeliconeLogger stores, lists, and clears entries", () => {
    const l = new FallbackHeliconeLogger();
    const id = l.record({ properties: { a: 1 }, scores: { s: 1 } });
    l.logRequest({ properties: { b: 2 } });
    expect(id).toMatch(/^helicone-log-/);
    expect(l.length).toBe(2);
    expect(l.logs).toHaveLength(2);
    expect(l.properties[0]).toEqual({ a: 1 });
    expect(l.scores[0]).toEqual({ s: 1 });
    expect(l.payloads()).toEqual({});
    l.clear();
    expect(l.length).toBe(0);
  });
});

describe("ledger, JSONL log, and offline verification", () => {
  it("writes one JSONL line per call to receiptLogPath", async () => {
    const { receipt } = makeSignedReceipt();
    const path = await tmpFile();
    const { fetchImpl } = jsonFetch([{ body: completion("x", receipt) }]);
    await new IdemcoreHeliconeClient({ apiKey: TEST_KEY, fetch: fetchImpl, receiptLogPath: path }).chat("hi");
    const lines = (await readFile(path, "utf8")).trim().split("\n");
    expect(lines).toHaveLength(1);
    const line = JSON.parse(lines[0]!);
    expect(line.receipt_sha256).toBe(computeReceiptSha256(receipt));
    expect(verifyReceipt(line.receipt).valid).toBe(true);
  });

  it("ReceiptLedger records entries and verifies offline", async () => {
    const { receipt } = makeSignedReceipt();
    const path = await tmpFile();
    const ledger = new ReceiptLedger({ receiptLogPath: path });
    const { fetchImpl } = jsonFetch([{ body: completion("x", receipt) }]);
    const c = new IdemcoreHeliconeClient({ apiKey: TEST_KEY, fetch: fetchImpl, receiptLedger: ledger });
    await Promise.all([c.chat("a"), c.chat("b"), c.chat("c")]);
    expect(ledger.receipts).toHaveLength(3);
    for (const r of ledger.receipts) expect(verifyReceipt(r).valid).toBe(true);
    expect((await readFile(path, "utf8")).trim().split("\n")).toHaveLength(3);
    const copy = ledger.receipts;
    copy.pop();
    expect(ledger.receipts).toHaveLength(3);
  });

  it("verifyReceipt fails for a tampered receipt and a missing receipt", () => {
    const { receipt } = makeSignedReceipt();
    expect(verifyReceipt(receipt).valid).toBe(true);
    expect(verifyReceipt({ ...receipt, model: "qwen3-vl-30b-a3b-fp8" }).valid).toBe(false);
    expect(verifyReceipt(null).reason).toBe("missing_receipt");
  });
});
