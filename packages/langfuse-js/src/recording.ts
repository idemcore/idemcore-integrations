/**
 * Record Idemcore signed-receipt metadata and verification scores on Langfuse JS objects.
 */
import type { KeyObject } from "node:crypto";
import { isCallable, observationIds, safeCall } from "./langfuse.js";
import {
  computeReceiptSha256,
  verifyReceipt,
  type IdemcoreReceipt,
  type ReceiptVerificationResult,
} from "./receipts.js";

export const META_RECEIPT_PRESENT = "idemcore_receipt_present";
export const META_RECEIPT_SHA256 = "idemcore_receipt_sha256";
export const META_RECEIPT_VERIFIED = "idemcore_receipt_verified";
export const META_RECEIPT_KEY_ID = "idemcore_receipt_key_id";
export const META_RECEIPT_REASON = "idemcore_receipt_reason";
export const SCORE_RECEIPT_VERIFIED = "idemcore_receipt_verified";

export const RECEIPT_METADATA_KEYS = [
  META_RECEIPT_PRESENT,
  META_RECEIPT_SHA256,
  META_RECEIPT_VERIFIED,
  META_RECEIPT_KEY_ID,
  META_RECEIPT_REASON,
] as const;

const SENSITIVE_KEY =
  /(api[_-]?key|authorization|auth[_-]?token|secret|password|passwd|signature|public[_-]?key|private[_-]?key|bearer|credential|access[_-]?token|compute|internal|hardware|device|backend[_-]?id|node[_-]?id|host[_-]?id)/i;
const SENSITIVE_VALUE =
  /(bearer\s+\S+|\b(?:ick|ictk|idsa|idt|idc_live)_[A-Za-z0-9]{12,}\b)/gi;
export const REDACTED = "[redacted]";

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/**
 * Return a copy of `value` with secret-looking keys and values removed.
 * Keys that look like API keys, authorization headers, signatures, public or private keys,
 * or internal compute fields are dropped. Strings that look like bearer tokens or Idemcore
 * credentials are replaced with `[redacted]`.
 */
export function sanitizeMetadata(value: unknown, depth = 0): unknown {
  if (depth > 12) return null;
  if (Array.isArray(value)) return value.map((v) => sanitizeMetadata(v, depth + 1));
  if (isRecord(value)) {
    const out: Record<string, unknown> = {};
    for (const [k, v] of Object.entries(value)) {
      if (SENSITIVE_KEY.test(k)) continue;
      out[k] = sanitizeMetadata(v, depth + 1);
    }
    return out;
  }
  if (typeof value === "string") return value.replace(SENSITIVE_VALUE, REDACTED);
  if (value === null || value === undefined) return value ?? null;
  if (typeof value === "boolean" || typeof value === "number") return value;
  if (value instanceof Date) return value.toISOString();
  return String(value);
}

function presentReceipt(receipt: unknown): receipt is IdemcoreReceipt {
  return isRecord(receipt) && Object.keys(receipt).length > 0;
}

/** Build the Idemcore receipt metadata attached to a Langfuse generation. */
export function receiptMetadata(
  receipt: unknown,
  verification: ReceiptVerificationResult,
  receiptSha256?: string | null,
): Record<string, unknown> {
  const present = presentReceipt(receipt);
  let digest = receiptSha256 || verification.receiptSha256;
  if (!digest && present) {
    try {
      digest = computeReceiptSha256(receipt);
    } catch {
      digest = null;
    }
  }
  const verified = Boolean(verification.valid);
  const metadata: Record<string, unknown> = {
    [META_RECEIPT_PRESENT]: present,
    [META_RECEIPT_SHA256]: present ? digest ?? null : null,
    [META_RECEIPT_VERIFIED]: verified,
    [META_RECEIPT_KEY_ID]: present ? verification.keyId : null,
  };
  if (!verified) metadata[META_RECEIPT_REASON] = verification.reason;
  return metadata;
}

/** Write metadata onto a duck-typed Langfuse observation or a plain object. Returns true on success. */
export function mergeMetadata(target: unknown, metadata: Record<string, unknown>): boolean {
  if (target === null || target === undefined) return false;
  if (isRecord(target) && isCallable(target, "update")) {
    try {
      safeCall(target, "update", { metadata: { ...metadata } });
      return true;
    } catch {
      // fall through to direct property access
    }
  }
  if (isRecord(target)) {
    const existing = target.metadata;
    if (isRecord(existing)) {
      Object.assign(existing, metadata);
      return true;
    }
    try {
      target.metadata = { ...metadata };
      return true;
    } catch {
      return false;
    }
  }
  return false;
}

function recordScore(
  target: unknown,
  name: string,
  value: number,
  comment: string | null,
  langfuse: unknown,
): boolean {
  const body: Record<string, unknown> = { name, value, dataType: "NUMERIC" };
  if (comment) body.comment = comment;
  if (isRecord(target) && isCallable(target, "score")) {
    safeCall(target, "score", body);
    return true;
  }
  if (isRecord(target) && !isCallable(target, "update") && !isCallable(target, "generation") && !isCallable(target, "end")) {
    // Plain object target (e.g. a recorded body): keep scores on the object.
    const scores = Array.isArray(target.scores) ? target.scores : [];
    scores.push({ ...body });
    target.scores = scores;
    return true;
  }
  if (langfuse !== null && langfuse !== undefined && isCallable(langfuse, "score")) {
    const { traceId, observationId } = observationIds(target);
    const extra: Record<string, unknown> = {};
    if (traceId !== null) extra.traceId = traceId;
    if (observationId !== null && observationId !== traceId) extra.observationId = observationId;
    safeCall(langfuse, "score", { ...body, ...extra });
    return true;
  }
  return false;
}

export interface RecordReceiptOptions {
  /** Expected SHA-256 digest of the canonical receipt, compared during verification. */
  receiptSha256?: string | null;
  /** Ed25519 public key to verify against; defaults to the bundled Idemcore production keys. */
  publicKey?: string | Uint8Array | KeyObject;
  /** Verify the receipt (default true). When false, metadata is recorded without a verification result or score. */
  verify?: boolean;
  /** Langfuse client used to create a generation or record the score when the observation cannot. */
  langfuse?: unknown;
  /** Parent trace; used to create a generation when `generation` is null, or as a score fallback. */
  trace?: unknown;
  /** Extra metadata merged before the receipt metadata (sanitized). */
  extraMetadata?: Record<string, unknown>;
  /** Record the numeric `idemcore_receipt_verified` score (default true). */
  recordScore?: boolean;
  /** Fail closed: after recording the failed metadata and 0 score, throw IdemcoreReceiptRecordError. */
  strictReceipts?: boolean;
}

/** Raised by {@link recordReceiptOnGeneration} in strict mode when verification fails. */
export class IdemcoreReceiptRecordError extends Error {
  readonly verification: ReceiptVerificationResult;
  constructor(message: string, verification: ReceiptVerificationResult) {
    super(message);
    this.name = "IdemcoreReceiptError";
    this.verification = verification;
  }
}

/**
 * Attach Idemcore receipt metadata and a verification score to a Langfuse object.
 *
 * `generation` may be a duck-typed Langfuse generation, trace or span, or a plain object.
 * Metadata keys: `idemcore_receipt_present`, `idemcore_receipt_sha256`,
 * `idemcore_receipt_verified`, `idemcore_receipt_key_id` (plus `idemcore_receipt_reason`
 * on failure). A numeric score named `idemcore_receipt_verified` is recorded with value
 * `1` when the receipt verifies and `0` when it is missing, malformed or tampered.
 * Secrets are never written.
 */
export function recordReceiptOnGeneration(
  generation: unknown,
  receipt: unknown,
  options: RecordReceiptOptions = {},
): ReceiptVerificationResult {
  const verify = options.verify ?? true;
  let target = generation;
  if (target === null || target === undefined) {
    const creator = options.trace ?? options.langfuse;
    if (creator !== undefined && creator !== null) {
      target = safeCall(creator, "generation", { name: "idemcore.chat" }) ?? null;
      if ((target === null || target === undefined) && options.trace) {
        target = options.trace;
      }
    }
  }

  let verification: ReceiptVerificationResult;
  if (verify) {
    const vopts: { publicKey?: string | Uint8Array | KeyObject; expectedSha256?: string } = {};
    if (options.publicKey !== undefined) vopts.publicKey = options.publicKey;
    if (presentReceipt(receipt) && typeof options.receiptSha256 === "string" && options.receiptSha256) {
      vopts.expectedSha256 = options.receiptSha256;
    }
    verification = verifyReceipt(receipt, vopts);
  } else {
    const present = presentReceipt(receipt);
    let digest: string | null = options.receiptSha256 ?? null;
    if (!digest && present) {
      try {
        digest = computeReceiptSha256(receipt);
      } catch {
        digest = null;
      }
    }
    const keyIdVal = present ? receipt.key_id ?? receipt.kid : undefined;
    verification = {
      valid: false,
      reason: "not_verified",
      receiptSha256: digest,
      keyId: keyIdVal !== undefined && keyIdVal !== null ? String(keyIdVal) : null,
      signatureVerified: false,
      hashVerified: false,
    };
  }
  const verified = Boolean(verification.valid);

  let metadata = receiptMetadata(receipt, verification, options.receiptSha256);
  if (!verify) {
    metadata[META_RECEIPT_VERIFIED] = null;
    delete metadata[META_RECEIPT_REASON];
  }
  if (options.extraMetadata) {
    const clean = sanitizeMetadata(options.extraMetadata);
    if (isRecord(clean)) metadata = { ...clean, ...metadata };
  }
  mergeMetadata(target, sanitizeMetadata(metadata) as Record<string, unknown>);

  if ((options.recordScore ?? true) && verify) {
    const comment = verified ? null : "receipt verification failed: " + verification.reason;
    const value = verified ? 1 : 0;
    let recorded = recordScore(target, SCORE_RECEIPT_VERIFIED, value, comment, null);
    const trace = options.trace;
    if (!recorded && trace !== undefined && trace !== null && trace !== target) {
      recorded = recordScore(trace, SCORE_RECEIPT_VERIFIED, value, comment, null);
    }
    if (!recorded && options.langfuse !== undefined && options.langfuse !== null) {
      recordScore(target ?? trace ?? null, SCORE_RECEIPT_VERIFIED, value, comment, options.langfuse);
    }
  }

  if (options.strictReceipts && verify && !verified) {
    throw new IdemcoreReceiptRecordError(
      "Idemcore receipt verification failed: " + verification.reason,
      verification,
    );
  }
  return verification;
}
