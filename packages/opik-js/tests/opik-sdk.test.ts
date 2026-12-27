import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { generateKeyPairSync, sign as cryptoSign } from "node:crypto";

import {
  IdemcoreOpikClient,
  canonicalReceiptBytes,
  computeReceiptSha256,
  recordReceiptInOpik,
} from "../src/index.js";

function makeSignedReceipt(extra: Record<string, unknown> = {}) {
  const { privateKey, publicKey } = generateKeyPairSync("ed25519");
  const rawPub = publicKey.export({ format: "der", type: "spki" }).subarray(-32);
  const receipt: Record<string, unknown> = {
    schema_version: "r1",
    key_id: "ed25519-test-key",
    request_id: "req_sdk",
    model: "qwen3-30b-a3b-fp8",
    public_key: rawPub.toString("base64url"),
    ...extra,
  };
  receipt.signature = cryptoSign(null, canonicalReceiptBytes(receipt), privateKey).toString("base64url");
  return receipt;
}

interface Captured {
  url: string;
  method: string;
  body: string;
}

const captured: Captured[] = [];
const realFetch = globalThis.fetch;

async function bodyText(raw: unknown): Promise<string> {
  if (typeof raw === "string") return raw;
  if (raw instanceof Uint8Array) return new TextDecoder().decode(raw);
  if (raw instanceof ArrayBuffer) return new TextDecoder().decode(new Uint8Array(raw));
  if (raw !== undefined && raw !== null && typeof (raw as Blob).text === "function") return await (raw as Blob).text();
  return "";
}

interface SdkTrace {
  data: { id: string; metadata?: Record<string, unknown> };
  span: (data: Record<string, unknown>) => SdkSpan;
  score: (s: Record<string, unknown>) => void;
  update: (u: Record<string, unknown>) => unknown;
  end: () => unknown;
}
interface SdkSpan {
  data: { id: string; traceId: string; metadata?: Record<string, unknown> };
  score: (s: Record<string, unknown>) => void;
  update: (u: Record<string, unknown>) => unknown;
  end: () => unknown;
}
interface SdkClient {
  trace: (data: Record<string, unknown>) => SdkTrace;
  flush: () => Promise<void>;
}
interface OpikModule {
  Opik: new (config: Record<string, unknown>) => SdkClient;
}

// Loaded by name so typecheck does not require the optional SDK to be installed.
const sdkName = "opik";
const sdk: OpikModule | null = await import(sdkName).then(
  (m) => m as OpikModule,
  () => null,
);

describe.skipIf(sdk === null)("real Comet Opik JS SDK (offline, mocked fetch)", () => {
  const opik = sdk as OpikModule;

  beforeAll(() => {
    globalThis.fetch = (async (input: unknown, init?: RequestInit) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.href : String((input as { url?: string }).url ?? input);
      captured.push({ url, method: init?.method ?? "GET", body: await bodyText(init?.body) });
      return new Response("{}", { status: 200, headers: { "content-type": "application/json" } });
    }) as typeof fetch;
  });

  afterAll(() => {
    globalThis.fetch = realFetch;
  });

  function makeClient(): SdkClient {
    return new opik.Opik({
      apiKey: "opik-test-placeholder",
      apiUrl: "https://opik.example.test/api",
      projectName: "idemcore-test",
      workspaceName: "idemcore-test",
    });
  }

  it("creates a trace and llm span with receipt metadata and feedback on a real client", async () => {
    const client = makeClient();
    const receipt = makeSignedReceipt();
    const rec = recordReceiptInOpik(client, receipt, { outputs: "Hello", inputs: [{ role: "user", content: "Hi" }] });
    expect(rec.targetKind).toBe("client");
    expect(rec.recorded).toBe(true);
    expect(rec.feedbackRecorded).toBe(true);
    expect(rec.metadata["idemcore.receipt.verified"]).toBe(true);
    expect(rec.spanId).toBeTruthy();
    await client.flush();
  });

  it("records metadata on a real trace through a child span", () => {
    const client = makeClient();
    const trace = client.trace({ name: "pipeline", input: { q: "hi" } });
    const receipt = makeSignedReceipt();
    const rec = recordReceiptInOpik(trace, receipt, { attachReceipt: true });
    expect(rec.targetKind).toBe("trace");
    expect(rec.recorded).toBe(true);
    expect(rec.feedbackRecorded).toBe(true);
    expect(rec.spanId).toBeTruthy();
  });

  it("records metadata on a real span", () => {
    const client = makeClient();
    const trace = client.trace({ name: "pipeline" });
    const span = trace.span({ name: "idemcore.chat", type: "llm", metadata: { existing: "yes" } });
    const receipt = makeSignedReceipt();
    const rec = recordReceiptInOpik(span, receipt, { endObservation: false });
    expect(rec.targetKind).toBe("span");
    expect(rec.recorded).toBe(true);
    expect(span.data.metadata?.existing).toBe("yes");
    expect(span.data.metadata?.["idemcore.receipt.verified"]).toBe(true);
    expect(span.data.metadata?.["idemcore.receipt.sha256"]).toBe(computeReceiptSha256(receipt));
    expect(rec.feedbackRecorded).toBe(true);
  });

  it("chat() records through a real client and sends no API key or signature to Opik", async () => {
    const client = makeClient();
    const apiKey = "test-key-placeholder-value";
    const receipt = makeSignedReceipt();
    const fetchImpl = async () =>
      new Response(
        JSON.stringify({
          id: "chatcmpl-sdk",
          model: "qwen3-30b-a3b-fp8",
          choices: [{ index: 0, message: { role: "assistant", content: "Hello" }, finish_reason: "stop" }],
          idemcore_receipt: receipt,
        }),
        { status: 200, headers: { "content-type": "application/json" } },
      );
    const idem = new IdemcoreOpikClient({ apiKey, fetch: fetchImpl, opik: client, attachReceipts: true });
    const r = await idem.chat("Hi");
    expect(r.receiptVerified).toBe(true);
    await client.flush();
    await new Promise((resolve) => setTimeout(resolve, 300));
    const sent = captured.map((c) => c.url + " " + c.body).join("\n");
    expect(sent).toContain("idemcore.receipt.verified");
    expect(sent).toContain(computeReceiptSha256(receipt));
    expect(sent).toContain("idemcore_receipt_verified");
    expect(sent).not.toContain(apiKey);
    expect(sent).not.toContain(String(receipt.signature));
    expect(sent).not.toContain(String(receipt.public_key));
  });
});
