import type {
  JSONObject,
  LanguageModelV1ProviderMetadata,
} from "@ai-sdk/provider";
import {
  canonicalBytes,
  verifyReceipt as sdkVerifyReceipt,
  type Receipt,
  type VerificationResult,
  type VerifyOptions,
} from "@idemcore/sdk";
import type { IdemcoreReceiptMetadata } from "./types.js";

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function bytesToHex(bytes: Uint8Array): string {
  let out = "";
  for (let i = 0; i < bytes.length; i += 1) {
    out += (bytes[i] ?? 0).toString(16).padStart(2, "0");
  }
  return out;
}

/**
 * Compute the lowercase hex SHA-256 digest of a receipt's canonical JSON bytes.
 */
export async function computeReceiptSha256(receipt: Record<string, unknown>): Promise<string> {
  const bytes = canonicalBytes(receipt);
  const copy = new Uint8Array(bytes.byteLength);
  copy.set(bytes);
  const digest = await globalThis.crypto.subtle.digest("SHA-256", copy.buffer);
  return bytesToHex(new Uint8Array(digest));
}

/**
 * Extract the raw Idemcore receipt object from a chat completion payload or stream chunk.
 */
export function extractReceiptFromPayload(payload: unknown): JSONObject | null {
  if (!isRecord(payload)) return null;
  if (isRecord(payload.idemcore_receipt)) {
    return payload.idemcore_receipt as JSONObject;
  }
  if (isRecord(payload.idemcore) && isRecord(payload.idemcore.receipt)) {
    return payload.idemcore.receipt as JSONObject;
  }
  if (isRecord(payload.receipt)) {
    return payload.receipt as JSONObject;
  }
  return null;
}

/**
 * Build `providerMetadata` carrying `idemcore.receipt` and `idemcore.receipt_sha256`.
 */
export async function buildProviderMetadata(
  payload: Record<string, unknown>,
  responseHeaders?: Record<string, string>,
): Promise<LanguageModelV1ProviderMetadata | undefined> {
  const receipt = extractReceiptFromPayload(payload);
  const headerSha =
    responseHeaders?.["x-idemcore-receipt-sha256"] ??
    responseHeaders?.["X-Idemcore-Receipt-Sha256"] ??
    null;

  const idemObj = isRecord(payload.idemcore) ? payload.idemcore : null;
  const disclosureObj = idemObj && isRecord(idemObj.disclosure) ? idemObj.disclosure : null;

  const explicitSha =
    typeof payload.receipt_sha256 === "string"
      ? payload.receipt_sha256
      : idemObj && typeof idemObj.receipt_sha256 === "string"
        ? idemObj.receipt_sha256
        : headerSha;

  if (!receipt && !explicitSha) {
    return undefined;
  }

  const receiptSha256 =
    explicitSha ?? (receipt ? await computeReceiptSha256(receipt) : null);

  const meta: Record<string, JSONObject | string | null> = {
    receipt,
    receipt_sha256: receiptSha256,
  };

  if (receipt && typeof receipt.receipt_id === "string" && receipt.receipt_id.length > 0) {
    meta.receiptId = receipt.receipt_id;
  }
  if (typeof payload.idemcore_salt === "string") {
    meta.salt = payload.idemcore_salt;
  } else if (disclosureObj && typeof disclosureObj.salt === "string") {
    meta.salt = disclosureObj.salt;
  }
  if (receipt && typeof receipt.privacy === "string" && receipt.privacy.length > 0) {
    meta.privacy = receipt.privacy;
  }
  if (typeof payload.model === "string" && payload.model.length > 0) {
    meta.model = payload.model;
  }
  if (typeof payload.id === "string" && payload.id.length > 0) {
    meta.id = payload.id;
  }

  return {
    idemcore: meta,
  };
}

/**
 * Input accepted by `verifyReceipt`: a raw receipt object, an `IdemcoreReceiptMetadata`
 * object, or a full `LanguageModelV1ProviderMetadata` object from `doGenerate` / `doStream`.
 */
export type VerifyReceiptInput =
  | Receipt
  | IdemcoreReceiptMetadata
  | LanguageModelV1ProviderMetadata;

function unwrapReceipt(input: VerifyReceiptInput): Receipt | null {
  if (!isRecord(input)) return null;
  if (isRecord(input.idemcore) && "receipt" in input.idemcore) {
    return isRecord(input.idemcore.receipt) ? (input.idemcore.receipt as Receipt) : null;
  }
  if ("receipt" in input && !("receipt_id" in input)) {
    return isRecord(input.receipt) ? (input.receipt as Receipt) : null;
  }
  return input as Receipt;
}

/**
 * Verify an Idemcore receipt offline using `@idemcore/sdk` (WebCrypto Ed25519 L1 signature,
 * optional L2 token-log chain, and optional disclosure checks).
 */
export async function verifyReceipt(
  input: VerifyReceiptInput,
  options?: VerifyOptions,
): Promise<VerificationResult> {
  const receipt = unwrapReceipt(input);
  if (!receipt) {
    return {
      ok: false,
      levels: {
        L1: {
          level: "L1",
          ok: false,
          errors: ["Missing receipt object."],
        },
      },
      warnings: [],
    };
  }
  return sdkVerifyReceipt(receipt, options);
}
