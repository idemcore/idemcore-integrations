import { canonicalJson, utf8Bytes, base64UrlEncode, sha256Hex } from "./canonical";
import { importSigningKey, keyIdFromRawPublic, parseSigningJwk, rawPublicFromX } from "./keys";

export const RECEIPT_VERSION = "r2";
export const SIGNING_DOMAIN = "idemcore-receipt/r1\n";
export const MOCK_RECEIPT_ID = "rcpt_000000000000000000000000";
export const MOCK_ISSUED_AT = "2026-01-01T00:00:00.000Z";
export const MOCK_TENANT_ID = "sandbox-nonprod";

const ZERO64 = "0".repeat(64);
const ZERO16 = "0".repeat(16);

export type UnsignedReceipt = {
  receipt_version: "r2";
  receipt_id: string;
  issued_at: string;
  tenant_id: string;
  model_id: string;
  weights_hash: string;
  engine_version: string;
  engine_build: string;
  privacy: "hash_only";
  prompt_hash: string;
  params_hash: string;
  variant: number;
  decoding: "greedy";
  prompt_tokens: number;
  output_tokens: number;
  output_token_hash: string;
  output_text_hash: string;
  chain_digest: string;
  chain_check: string;
  log_ref: string;
  finish_reason: "stop";
  key_id: string;
};

export type SignedReceipt = UnsignedReceipt & { signature: string };

export async function buildUnsignedReceipt(modelId: string, publicX: string): Promise<UnsignedReceipt> {
  const keyId = await keyIdFromRawPublic(rawPublicFromX(publicX));
  const promptHash = await sha256Hex(utf8Bytes("idemcore-sandbox-mock-prompt"));
  const paramsHash = await sha256Hex(utf8Bytes("idemcore-sandbox-mock-params"));
  const outputTokenHash = await sha256Hex(utf8Bytes("idemcore-sandbox-mock-tokens"));
  const outputTextHash = await sha256Hex(utf8Bytes("Red, green and blue."));
  const chainDigest = await sha256Hex(utf8Bytes("idemcore-sandbox-mock-chain"));
  return {
    receipt_version: "r2",
    receipt_id: MOCK_RECEIPT_ID,
    issued_at: MOCK_ISSUED_AT,
    tenant_id: MOCK_TENANT_ID,
    model_id: modelId,
    weights_hash: ZERO64.replace(/0/g, "a"),
    engine_version: "sandbox-mock",
    engine_build: ZERO64.replace(/0/g, "b"),
    privacy: "hash_only",
    prompt_hash: promptHash,
    params_hash: paramsHash,
    variant: 0,
    decoding: "greedy",
    prompt_tokens: 8,
    output_tokens: 5,
    output_token_hash: outputTokenHash,
    output_text_hash: outputTextHash,
    chain_digest: chainDigest,
    chain_check: ZERO16.replace(/0/g, "c"),
    log_ref: `idemcore://logs/${MOCK_RECEIPT_ID}`,
    finish_reason: "stop",
    key_id: keyId,
  };
}

export async function signReceipt(unsigned: UnsignedReceipt, signingSecret: string): Promise<SignedReceipt> {
  const jwk = parseSigningJwk(signingSecret);
  const key = await importSigningKey(jwk);
  const payload = utf8Bytes(SIGNING_DOMAIN + canonicalJson(unsigned));
  const signature = await crypto.subtle.sign({ name: "Ed25519" }, key, payload);
  return { ...unsigned, signature: base64UrlEncode(signature) };
}

export function signingPayloadBytes(receipt: Record<string, unknown>): Uint8Array {
  const unsigned: Record<string, unknown> = {};
  for (const [key, value] of Object.entries(receipt)) {
    if (key !== "signature") unsigned[key] = value;
  }
  return utf8Bytes(SIGNING_DOMAIN + canonicalJson(unsigned));
}
