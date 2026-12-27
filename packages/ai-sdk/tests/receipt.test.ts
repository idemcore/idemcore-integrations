import { describe, expect, it } from "vitest";
import { b64u, b64uDecode, keyIdFor, signingPayload, type Jwk, type Receipt } from "@idemcore/sdk";
import {
  buildProviderMetadata,
  computeReceiptSha256,
  extractReceiptFromPayload,
  verifyReceipt,
} from "../src/receipt.js";

async function createSignedR2Receipt(): Promise<{ receipt: Receipt; publicJwk: Jwk }> {
  const keyPair = await globalThis.crypto.subtle.generateKey(
    { name: "Ed25519" },
    true,
    ["sign", "verify"],
  );
  const rawPub = (await globalThis.crypto.subtle.exportKey(
    "jwk",
    keyPair.publicKey,
  )) as { kty: "OKP"; crv: "Ed25519"; x: string };

  const kid = await keyIdFor(b64uDecode(rawPub.x));
  const publicJwk: Jwk = {
    kty: "OKP",
    crv: "Ed25519",
    x: rawPub.x,
    kid,
  };

  const unsigned: Receipt = {
    tenant_id: "00000000-0000-0000-0000-000000000001",
    model_id: "qwen3-vl-30b-a3b-fp8",
    weights_hash: "a".repeat(64),
    engine_version: "public",
    engine_build: "b".repeat(64),
    privacy: "hash_only",
    prompt_hash: "c".repeat(64),
    params_hash: "d".repeat(64),
    variant: 0,
    decoding: "greedy",
    prompt_tokens: 12,
    output_tokens: 6,
    output_token_hash: "e".repeat(64),
    chain_digest: "f".repeat(64),
    chain_check: "1234567890abcdef",
    log_ref: "idemcore://logs/test",
    receipt_version: "r2",
    output_text_hash: "0".repeat(64),
    finish_reason: "stop",
    receipt_id: "rcpt_test_01",
    issued_at: "2026-12-18T00:00:00.000Z",
    key_id: kid,
  };

  const payload = signingPayload(unsigned);
  const payloadCopy = new Uint8Array(payload.byteLength);
  payloadCopy.set(payload);
  const sigBuf = await globalThis.crypto.subtle.sign("Ed25519", keyPair.privateKey, payloadCopy);
  const receipt: Receipt = {
    ...unsigned,
    signature: b64u(new Uint8Array(sigBuf)),
  };

  return { receipt, publicJwk };
}

describe("receipt helpers and Ed25519 verification", () => {
  it("computes a canonical, key-order-independent receipt_sha256", async () => {
    const a = { receipt_id: "rcpt_1", model_id: "qwen3-vl-30b-a3b-fp8", output_tokens: 5 };
    const b = { output_tokens: 5, model_id: "qwen3-vl-30b-a3b-fp8", receipt_id: "rcpt_1" };

    const shaA = await computeReceiptSha256(a);
    const shaB = await computeReceiptSha256(b);

    expect(shaA).toMatch(/^[0-9a-f]{64}$/);
    expect(shaA).toBe(shaB);
  });

  it("extracts receipts from idemcore_receipt, idemcore.receipt, and receipt fields", () => {
    const sample = { receipt_id: "rcpt_abc" };
    expect(extractReceiptFromPayload({ idemcore_receipt: sample })).toEqual(sample);
    expect(extractReceiptFromPayload({ idemcore: { receipt: sample } })).toEqual(sample);
    expect(extractReceiptFromPayload({ receipt: sample })).toEqual(sample);
    expect(extractReceiptFromPayload({ id: "cmpl_1" })).toBeNull();
  });

  it("builds providerMetadata with receipt and computed receipt_sha256", async () => {
    const { receipt } = await createSignedR2Receipt();
    const meta = await buildProviderMetadata({
      id: "chatcmpl_1",
      model: "qwen3-vl-30b-a3b-fp8",
      idemcore_receipt: receipt,
      idemcore_salt: "salt_val",
    });

    expect(meta?.idemcore?.receipt).toEqual(receipt);
    expect(meta?.idemcore?.receipt_sha256).toBe(await computeReceiptSha256(receipt));
    expect(meta?.idemcore?.receiptId).toBe("rcpt_test_01");
    expect(meta?.idemcore?.salt).toBe("salt_val");
  });

  it("prefers explicit X-Idemcore-Receipt-Sha256 response header when provided", async () => {
    const { receipt } = await createSignedR2Receipt();
    const explicit = "9".repeat(64);
    const meta = await buildProviderMetadata(
      { idemcore_receipt: receipt },
      { "x-idemcore-receipt-sha256": explicit },
    );
    expect(meta?.idemcore?.receipt_sha256).toBe(explicit);
  });

  it("verifies a valid Ed25519 r2 receipt directly and via providerMetadata", async () => {
    const { receipt, publicJwk } = await createSignedR2Receipt();

    const direct = await verifyReceipt(receipt, { keys: publicJwk });
    expect(direct.ok).toBe(true);
    expect(direct.levels.L1?.ok).toBe(true);

    const meta = await buildProviderMetadata({ idemcore_receipt: receipt });
    expect(meta).toBeDefined();
    const fromMeta = await verifyReceipt(meta!, { keys: publicJwk });
    expect(fromMeta.ok).toBe(true);
  });

  it("rejects a tampered receipt", async () => {
    const { receipt, publicJwk } = await createSignedR2Receipt();
    const tampered: Receipt = { ...receipt, output_tokens: 99 };

    const result = await verifyReceipt(tampered, { keys: publicJwk });
    expect(result.ok).toBe(false);
    expect(result.levels.L1?.ok).toBe(false);
  });

  it("returns ok: false when receipt is missing", async () => {
    const result = await verifyReceipt({ receipt: null, receipt_sha256: null });
    expect(result.ok).toBe(false);
    expect(result.levels.L1?.errors).toContain("Missing receipt object.");
  });
});
