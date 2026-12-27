import { describe, expect, it } from "vitest";
import { generateKeyPairSync, sign as cryptoSign } from "node:crypto";

import {
  IdemcoreBraintrustClient,
  canonicalReceiptBytes,
  computeReceiptSha256,
  recordReceiptInBraintrust,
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

interface SdkSpan {
  log: (event: Record<string, unknown>) => unknown;
  end: () => unknown;
}
interface SdkLogger {
  startSpan: (args?: { name?: string }) => SdkSpan;
}
interface SdkAttachment {
  reference: { filename?: string };
  data: () => Promise<Blob>;
}
interface BraintrustModule {
  initLogger: (options?: { projectName?: string }) => SdkLogger;
  Attachment: new (options: unknown) => SdkAttachment;
}
// Loaded by name so typecheck does not require the optional SDK to be installed.
const sdkName = "braintrust";
const braintrust: BraintrustModule | null = await import(sdkName).then(
  (m) => m as BraintrustModule,
  () => null,
);

describe.skipIf(braintrust === null)("real Braintrust JS SDK (offline, no login)", () => {
  const bt = braintrust as BraintrustModule;
  it("records receipt metadata and score on spans of a real logger", async () => {
    const logger = bt.initLogger({ projectName: "idemcore-offline-test" });
    const receipt = makeSignedReceipt();
    const rec = recordReceiptInBraintrust(logger, receipt);
    expect(rec.logged).toBe(true);
    expect(rec.span).not.toBeNull();
    const ev = (rec.event.metadata ?? {}) as Record<string, unknown>;
    expect(ev["idemcore.receipt.verified"]).toBe(true);
    expect(rec.scoreValue).toBe(1.0);
  });

  it("uses a Braintrust Attachment built from a Blob for the redacted receipt", async () => {
    const receipt = makeSignedReceipt();
    const logger = bt.initLogger({ projectName: "idemcore-offline-test" }) as unknown as Record<string, unknown>;
    logger.Attachment = bt.Attachment;
    const rec = recordReceiptInBraintrust(logger, receipt, { attachReceipt: true });
    const out = rec.event.output as Record<string, unknown>;
    const att = out.idemcore_receipt as InstanceType<typeof bt.Attachment>;
    expect(att).toBeInstanceOf(bt.Attachment);
    expect(att.reference.filename).toBe("receipts/" + computeReceiptSha256(receipt) + ".json");
    const blob = await att.data();
    const text = await blob.text();
    expect(text).not.toContain(String(receipt.signature));
    expect(text).not.toContain(String(receipt.public_key));
    expect(JSON.parse(text).request_id).toBe("req_sdk");
  });

  it("chat() logs through a real Braintrust span without leaking the API key", async () => {
    const apiKey = "test-key-placeholder-value";
    const receipt = makeSignedReceipt();
    const logger = bt.initLogger({ projectName: "idemcore-offline-test" });
    const captured: Array<Record<string, unknown>> = [];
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
    const wrapper = {
      startSpan(args: { name?: string }) {
        const span = logger.startSpan(args);
        const original = span.log.bind(span);
        span.log = (event: Record<string, unknown>) => {
          captured.push(event);
          return original(event);
        };
        return span;
      },
    };
    const client = new IdemcoreBraintrustClient({ apiKey, fetch: fetchImpl, braintrust: wrapper });
    const r = await client.chat("Hi");
    expect(r.receiptVerified).toBe(true);
    expect(captured.length).toBe(1);
    const text = JSON.stringify(captured);
    expect(text).toContain("idemcore.receipt.verified");
    expect(text).not.toContain(apiKey);
    expect(text).not.toContain(String(receipt.signature));
  });
});
