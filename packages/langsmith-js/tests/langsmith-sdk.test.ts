import { describe, expect, it } from "vitest";
import { generateKeyPairSync, sign as cryptoSign } from "node:crypto";

import {
  IdemcoreLangsmithClient,
  canonicalReceiptBytes,
  computeReceiptSha256,
  recordReceiptInLangsmith,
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

function mockFetch(captured: Captured[]) {
  return async (input: unknown, init?: RequestInit) => {
    const url = typeof input === "string" ? input : input instanceof URL ? input.href : String((input as { url?: string }).url ?? input);
    let body = "";
    const raw = init?.body;
    if (typeof raw === "string") body = raw;
    else if (raw instanceof Uint8Array) body = new TextDecoder().decode(raw);
    else if (raw instanceof ArrayBuffer) body = new TextDecoder().decode(new Uint8Array(raw));
    else if (raw !== undefined && raw !== null && typeof (raw as Blob).text === "function") body = await (raw as Blob).text();
    captured.push({ url, method: init?.method ?? "GET", body });
    return new Response("{}", { status: 200, headers: { "content-type": "application/json" } });
  };
}

interface SdkClient {
  flush: () => Promise<void>;
}
interface SdkRunTree {
  id: string;
  extra: Record<string, unknown>;
  metadata: Record<string, unknown>;
  attachments?: Record<string, unknown>;
  postRun: () => Promise<void>;
  patchRun: () => Promise<void>;
}
interface LangsmithModule {
  Client: new (options: Record<string, unknown>) => SdkClient;
  RunTree: new (options: Record<string, unknown>) => SdkRunTree;
}
// Loaded by name so typecheck does not require the optional SDK to be installed.
const sdkName = "langsmith";
const sdk: LangsmithModule | null = await import(sdkName).then(
  (m) => m as LangsmithModule,
  () => null,
);

describe.skipIf(sdk === null)("real LangSmith JS SDK (offline, mocked fetch)", () => {
  const ls = sdk as LangsmithModule;

  function makeClient(captured: Captured[]): SdkClient {
    return new ls.Client({
      apiKey: "lsv2-test-placeholder-key",
      apiUrl: "https://langsmith.example.test",
      autoBatchTracing: false,
      fetchImplementation: mockFetch(captured),
    });
  }

  it("creates a run with receipt metadata and feedback on a real Client", async () => {
    const captured: Captured[] = [];
    const client = makeClient(captured);
    const receipt = makeSignedReceipt();
    const rec = recordReceiptInLangsmith(client, receipt, { outputs: "Hello", inputs: [{ role: "user", content: "Hi" }] });
    expect(rec.runRecorded).toBe(true);
    expect(rec.feedbackRecorded).toBe(true);
    expect(rec.metadata["idemcore.receipt.verified"]).toBe(true);
    await client.flush();
    const sent = captured.map((c) => c.body).join("\n");
    expect(sent).toContain("idemcore.receipt.sha256");
    expect(sent).toContain(computeReceiptSha256(receipt));
    expect(sent).toContain("idemcore_receipt_verified");
    expect(sent).not.toContain(String(receipt.signature));
  });

  it("attaches the redacted receipt as receipts/<sha256>.json on a real Client", async () => {
    const captured: Captured[] = [];
    const client = makeClient(captured);
    const receipt = makeSignedReceipt();
    const rec = recordReceiptInLangsmith(client, receipt, { attachReceipt: true });
    expect(rec.attachmentWritten).toBe(true);
    await client.flush();
    await new Promise((resolve) => setTimeout(resolve, 200));
    const sent = captured.map((c) => c.url + " " + c.body).join("\n");
    expect(sent).toContain("receipts");
    expect(sent).toContain(computeReceiptSha256(receipt));
  });

  it("records metadata on a real RunTree", async () => {
    const captured: Captured[] = [];
    const client = makeClient(captured);
    const tree = new ls.RunTree({ name: "idemcore.chat", run_type: "llm", inputs: {}, client });
    const receipt = makeSignedReceipt();
    const rec = recordReceiptInLangsmith(tree, receipt, { attachReceipt: true, endRun: false });
    expect(rec.runRecorded).toBe(true);
    expect(rec.run).toBe(tree);
    expect(tree.metadata["idemcore.receipt.verified"]).toBe(true);
    expect(tree.metadata["idemcore.receipt.sha256"]).toBe(computeReceiptSha256(receipt));
    expect(Object.keys(tree.attachments ?? {})).toEqual(["receipts/" + computeReceiptSha256(receipt) + ".json"]);
    await tree.postRun();
    await tree.patchRun();
    await client.flush();
    const sent = captured.map((c) => c.body).join("\n");
    expect(sent).toContain("idemcore.receipt.verified");
    expect(sent).not.toContain(String(receipt.signature));
    expect(sent).not.toContain(String(receipt.public_key));
  });

  it("chat() records through a real Client without leaking the API key", async () => {
    const captured: Captured[] = [];
    const lsClient = makeClient(captured);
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
    const client = new IdemcoreLangsmithClient({ apiKey, fetch: fetchImpl, langsmith: lsClient, attachReceipts: true });
    const r = await client.chat("Hi");
    expect(r.receiptVerified).toBe(true);
    await client.flush();
    await new Promise((resolve) => setTimeout(resolve, 200));
    const sent = captured.map((c) => c.url + " " + c.body).join("\n");
    expect(sent).toContain("idemcore.receipt.verified");
    expect(sent).not.toContain(apiKey);
    expect(sent).not.toContain(String(receipt.signature));
  });
});
