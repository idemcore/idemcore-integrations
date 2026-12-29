// Test signing key and receipt builder for the integration tests.
import { createPrivateKey, createPublicKey, sign, type KeyObject } from "node:crypto";
import { afterAll, beforeAll } from "vitest";
import { DEFAULT_TRUSTED_KEYS } from "../src/receipt-l1.js";

export const TEST_KEY_ID = "ed25519:56475aa75463474c";
const seed = Buffer.from(Array.from({ length: 32 }, (_, i) => i));
const privateKey = createPrivateKey({
  key: Buffer.concat([Buffer.from("302e020100300506032b657004220420", "hex"), seed]),
  format: "der",
  type: "pkcs8",
});
const publicKey = createPublicKey(privateKey);

/** Trust the test key while the importing test file runs. */
export function useTestKey(): void {
  const saved = [...DEFAULT_TRUSTED_KEYS];
  beforeAll(() => {
    DEFAULT_TRUSTED_KEYS.splice(0, DEFAULT_TRUSTED_KEYS.length, { kty: "OKP", crv: "Ed25519", x: "A6EHv_POEL4dcN0Y50vAmWfk1jCbpQ1fHdyGZBJVMbg", kid: TEST_KEY_ID });
  });
  afterAll(() => {
    DEFAULT_TRUSTED_KEYS.splice(0, DEFAULT_TRUSTED_KEYS.length, ...saved);
  });
}

export function testKeyPair(): { privateKey: KeyObject; publicKey: KeyObject } {
  return { privateKey, publicKey };
}

/** Unsigned r1 receipt. The two extra r1 string fields are chain_check and model. */
export function receiptBody(fields: Record<string, unknown> = {}): Record<string, unknown> {
  const model = fields.model ?? "qwen3-30b-a3b-fp8";
  return {
    receipt_version: "r1",
    receipt_id: "rcpt_test",
    issued_at: "2026-12-01T00:00:00Z",
    tenant_id: "tenant-test",
    model_id: model,
    weights_hash: "1".repeat(64),
    engine_build: "build-test",
    privacy: "hash_only",
    prompt_hash: "2".repeat(64),
    params_hash: "3".repeat(64),
    decoding: "greedy",
    prompt_tokens: 8,
    output_tokens: 4,
    output_token_hash: "4".repeat(64),
    chain_digest: "5".repeat(64),
    log_ref: "idemcore://logs/rcpt_test",
    key_id: TEST_KEY_ID,
    seed: 0,
    chain_check: "6".repeat(16),
    model,
    ...fields,
  };
}

export function signBody(key: KeyObject, body: Record<string, unknown>): Buffer {
  const keys = Object.keys(body).filter((k) => k !== "signature").sort();
  const canonical = "{" + keys.map((k) => JSON.stringify(k) + ":" + JSON.stringify(body[k])).join(",") + "}";
  return sign(null, Buffer.from("idemcore-receipt/r1\n" + canonical), key);
}
