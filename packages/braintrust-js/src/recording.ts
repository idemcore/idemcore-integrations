/**
 * Record Idemcore signed-receipt metadata, scores, and redacted attachments in Braintrust.
 */
import type { KeyObject } from "node:crypto";
import { FallbackAttachment, FallbackBraintrustLogger, FallbackSpan, isCallable, safeCall } from "./braintrust.js";
import {
  canonicalReceiptBytes,
  computeReceiptSha256,
  verifyReceipt,
  type IdemcoreReceipt,
  type ReceiptVerificationResult,
} from "./receipts.js";

export const KEY_RECEIPT_PRESENT = "idemcore.receipt.present";
export const KEY_RECEIPT_SHA256 = "idemcore.receipt.sha256";
export const KEY_RECEIPT_VERIFIED = "idemcore.receipt.verified";
export const KEY_RECEIPT_KEY_ID = "idemcore.receipt.key_id";
export const KEY_RECEIPT_REASON = "idemcore.receipt.reason";
export const SCORE_RECEIPT_VERIFIED = "idemcore_receipt_verified";
export const DEFAULT_SPAN_NAME = "idemcore.chat";
export const RECEIPT_ATTACHMENT_KEY = "idemcore_receipt";
export const ATTACHMENT_CONTENT_TYPE = "application/json";
export const ARTIFACT_DIR = "receipts";
export const REDACTED = "[redacted]";

export const RECEIPT_METADATA_KEYS = [
  KEY_RECEIPT_PRESENT,
  KEY_RECEIPT_SHA256,
  KEY_RECEIPT_VERIFIED,
  KEY_RECEIPT_KEY_ID,
  KEY_RECEIPT_REASON,
] as const;

const SHA256_RE = /^[0-9a-f]{64}$/;
const SENSITIVE_KEY =
  /(api[_-]?key|authorization|auth[_-]?token|secret|password|passwd|private[_-]?key|bearer|credential|access[_-]?token|compute|internal|hardware|device|backend[_-]?id|node[_-]?id|host[_-]?id)/i;
const SIGNATURE_OR_KEY = /(signature|^sig$|public[_-]?key)/i;
const SENSITIVE_VALUE =
  /(bearer\s+\S+|\b(?:ick|ictk|idsa|idt|idc_live|wandb|braintrust)_[A-Za-z0-9_-]{12,}\b|\bsk-[A-Za-z0-9_-]{12,}\b)/gi;
const MAX_DEPTH = 16;

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

export interface SanitizeOptions {
  /** Drop signature and public key fields (default true). */
  dropSignature?: boolean;
  /** Extra literal secret strings to replace with `[redacted]`. */
  secrets?: Iterable<string>;
}

function scrubber(secrets?: Iterable<string>): Set<string> {
  const out = new Set<string>();
  if (secrets) {
    for (const s of secrets) {
      if (typeof s === "string" && s.trim().length >= 8) out.add(s.trim());
    }
  }
  return out;
}

function sanitizeString(value: string, secrets: Set<string>): string {
  let out = value.replace(SENSITIVE_VALUE, REDACTED);
  for (const s of secrets) {
    if (out.includes(s)) out = out.split(s).join(REDACTED);
  }
  return out;
}

/**
 * Return a copy of `value` with secret-looking keys and values removed.
 * Keys that look like API keys, authorization headers, signatures, public or private keys,
 * or internal compute fields are dropped. Strings that look like bearer tokens or
 * credentials, and any literal secret passed in `secrets`, are replaced with `[redacted]`.
 */
export function sanitizeMetadata(value: unknown, options: SanitizeOptions = {}, depth = 0): unknown {
  const dropSignature = options.dropSignature ?? true;
  const secrets = scrubber(options.secrets);
  const walk = (v: unknown, d: number): unknown => {
    if (d > MAX_DEPTH) return REDACTED;
    if (Array.isArray(v)) return v.map((x) => walk(x, d + 1));
    if (isRecord(v) && !(v instanceof Date)) {
      const out: Record<string, unknown> = {};
      for (const [k, item] of Object.entries(v)) {
        if (SENSITIVE_KEY.test(k)) continue;
        if (dropSignature && SIGNATURE_OR_KEY.test(k)) continue;
        out[k] = walk(item, d + 1);
      }
      return out;
    }
    if (typeof v === "string") return sanitizeString(v, secrets);
    if (v === null || v === undefined) return v ?? null;
    if (typeof v === "boolean" || typeof v === "number") return v;
    if (v instanceof Date) return v.toISOString();
    return sanitizeString(String(v), secrets);
  };
  return walk(value, depth);
}

/** Literal signature and embedded public key strings of a receipt. */
export function receiptSecrets(receipt: unknown): string[] {
  const out: string[] = [];
  if (isRecord(receipt)) {
    for (const key of ["signature", "sig", "public_key"]) {
      const v = receipt[key];
      if (typeof v === "string" && v.trim().length >= 8) out.push(v.trim());
    }
  }
  return out;
}

function presentReceipt(receipt: unknown): receipt is IdemcoreReceipt {
  return isRecord(receipt) && Object.keys(receipt).length > 0;
}

/** Return `receipts/<sha256>.json` when digest is a valid 64-hex SHA-256. */
export function canonicalArtifactPath(digest: string | null | undefined): string | null {
  if (typeof digest !== "string") return null;
  const normalized = digest.trim().toLowerCase();
  if (!SHA256_RE.test(normalized)) return null;
  return ARTIFACT_DIR + "/" + normalized + ".json";
}

/**
 * Return the redacted canonical receipt content for the optional Braintrust attachment.
 *
 * The attachment stores the canonical signed payload fields without the raw signature,
 * embedded public key, credentials, or internal compute fields. The file name
 * `receipts/<sha256>.json` carries the canonical SHA-256 digest of the receipt.
 * The raw signature stays in the in-memory `ReceiptLedger` and the optional JSONL
 * receipt log for offline verification.
 */
export function artifactReceipt(receipt: IdemcoreReceipt): Record<string, unknown> {
  let payload: unknown;
  try {
    payload = JSON.parse(new TextDecoder().decode(canonicalReceiptBytes(receipt)));
  } catch {
    return {};
  }
  const cleaned = sanitizeMetadata(payload, { dropSignature: true, secrets: receiptSecrets(receipt) });
  return isRecord(cleaned) ? cleaned : {};
}

export const redactedReceipt = artifactReceipt;

/** Build the Idemcore receipt metadata attached to a Braintrust span or eval row. */
export function receiptMetadata(
  receipt: unknown,
  verification: ReceiptVerificationResult,
  options: { receiptSha256?: string | null; verify?: boolean } = {},
): Record<string, unknown> {
  const verify = options.verify ?? true;
  const present = presentReceipt(receipt);
  let digest = options.receiptSha256 || verification.receiptSha256;
  if (!digest && present) {
    try {
      digest = computeReceiptSha256(receipt);
    } catch {
      digest = null;
    }
  }
  const secrets = receiptSecrets(receipt);
  const clean = (v: string): string => sanitizeString(v, scrubber(secrets));
  const metadata: Record<string, unknown> = {
    [KEY_RECEIPT_PRESENT]: present,
    [KEY_RECEIPT_SHA256]: present && digest ? clean(String(digest)) : "",
    [KEY_RECEIPT_VERIFIED]: verify ? Boolean(verification.valid) : false,
    [KEY_RECEIPT_KEY_ID]: present && verification.keyId ? clean(String(verification.keyId)) : "",
  };
  if (verify && !verification.valid) metadata[KEY_RECEIPT_REASON] = clean(String(verification.reason));
  return metadata;
}

/** Outcome of recording an Idemcore receipt in Braintrust. */
export interface BraintrustRecordResult {
  verification: ReceiptVerificationResult;
  metadata: Record<string, unknown>;
  scores: Record<string, number>;
  scoreValue: number | null;
  /** The event that was logged. */
  event: Record<string, unknown>;
  span: unknown;
  spanId: string | null;
  attachmentPath: string | null;
  attachmentWritten: boolean;
  logged: boolean;
  valid: boolean;
  reason: string;
  receiptSha256: string | null;
  keyId: string | null;
}

export interface RecordReceiptOptions {
  receiptSha256?: string | null;
  publicKey?: string | Uint8Array | KeyObject;
  /** Verify the receipt offline (default true). */
  verify?: boolean;
  /** Precomputed verification result. */
  verification?: ReceiptVerificationResult;
  input?: unknown;
  output?: unknown;
  expected?: unknown;
  model?: string | null;
  responseId?: string | null;
  /** Name of the span opened when the target supports `startSpan` (default "idemcore.chat"). */
  spanName?: string;
  /** Open a child span on targets that support `startSpan` (default true). */
  startSpan?: boolean;
  /** Record the `idemcore_receipt_verified` score (default true). */
  recordScore?: boolean;
  /** Attach the redacted canonical receipt as `receipts/<sha256>.json` (default false). */
  attachReceipt?: boolean;
  extraMetadata?: Record<string, unknown>;
  /** Fail closed: record the failed metadata and 0.0 score, then throw {@link IdemcoreReceiptRecordError}. */
  strictReceipts?: boolean;
}

/** Raised by {@link recordReceiptInBraintrust} with `strictReceipts: true` when verification fails. */
export class IdemcoreReceiptRecordError extends Error {
  readonly verification: ReceiptVerificationResult;
  readonly record: BraintrustRecordResult | null;
  constructor(message: string, verification: ReceiptVerificationResult, record: BraintrustRecordResult | null = null) {
    super(message);
    this.name = "IdemcoreReceiptRecordError";
    this.verification = verification;
    this.record = record;
  }
}

function logEvent(target: unknown, event: Record<string, unknown>): boolean {
  if (target === null || target === undefined) return false;
  if (isRecord(target) && !isCallable(target, "log")) {
    // Plain object target: collect rows under `rows`.
    const rows = Array.isArray(target.rows) ? (target.rows as unknown[]) : [];
    rows.push(JSON.parse(JSON.stringify(event)));
    target.rows = rows;
    return true;
  }
  if (!isCallable(target, "log")) return false;
  const fn = (target as Record<string, unknown>).log as (...a: unknown[]) => unknown;
  try {
    fn.call(target, { ...event });
    return true;
  } catch (err) {
    if (!(err instanceof TypeError)) return false;
  }
  try {
    fn.call(target, event.input, event.output);
    return true;
  } catch {
    return false;
  }
}

function isFallbackTarget(target: unknown): boolean {
  return (
    target instanceof FallbackBraintrustLogger ||
    target instanceof FallbackSpan
  );
}

function makeAttachment(target: unknown, text: string, filename: string): unknown {
  if (!isFallbackTarget(target) && target !== null && target !== undefined) {
    const ctor = isRecord(target) ? target.Attachment : undefined;
    if (typeof ctor === "function") {
      try {
        // The Braintrust JS SDK treats string attachment data as a file path, so pass a Blob.
        const data = typeof Blob !== "undefined" ? new Blob([text], { type: ATTACHMENT_CONTENT_TYPE }) : text;
        return new (ctor as new (o: unknown) => unknown)({
          data,
          filename,
          contentType: ATTACHMENT_CONTENT_TYPE,
        });
      } catch {
        // fall back to the in-memory attachment
      }
    }
  }
  return new FallbackAttachment({ data: text, filename, contentType: ATTACHMENT_CONTENT_TYPE });
}

function closeSpan(span: unknown): void {
  for (const method of ["end", "close"]) {
    if (isCallable(span, method)) {
      try {
        ((span as Record<string, unknown>)[method] as () => unknown).call(span);
        return;
      } catch {
        // try the next method
      }
    }
  }
}

/**
 * Record Idemcore receipt metadata and the verification score in Braintrust.
 *
 * `target` may be a Braintrust experiment, logger, or span, a `FallbackBraintrustLogger`,
 * a `FallbackSpan`, a plain object, or null.
 *
 * When the target can start spans and `startSpan` is true, a child span named `spanName`
 * is opened, logged, and closed. Otherwise the event is logged on the target itself.
 *
 * Records metadata `idemcore.receipt.present`, `idemcore.receipt.sha256`,
 * `idemcore.receipt.verified`, `idemcore.receipt.key_id` (and `idemcore.receipt.reason` on
 * failure), and score `idemcore_receipt_verified` (1.0 when verified, 0.0 when missing,
 * malformed, or tampered). When `attachReceipt` is true, the redacted canonical receipt is
 * attached as `receipts/<sha256>.json` under `output.idemcore_receipt`.
 *
 * API keys, authorization headers, raw signatures, embedded public keys, and internal
 * compute fields are never written.
 */
export function recordReceiptInBraintrust(
  target: unknown,
  receipt: unknown,
  options: RecordReceiptOptions = {},
): BraintrustRecordResult {
  const verify = options.verify ?? true;
  let verification: ReceiptVerificationResult;
  if (options.verification) {
    verification = options.verification;
  } else if (verify) {
    verification = verifyReceipt(receipt, {
      ...(options.publicKey !== undefined ? { publicKey: options.publicKey } : {}),
      ...(typeof options.receiptSha256 === "string" && presentReceipt(receipt)
        ? { expectedSha256: options.receiptSha256 }
        : {}),
    });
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

  const secrets = receiptSecrets(receipt);
  const clean = (v: string): string => sanitizeString(v, scrubber(secrets));
  const meta = receiptMetadata(receipt, verification, { receiptSha256: options.receiptSha256, verify });
  if (options.model !== undefined && options.model !== null) meta["idemcore.model"] = clean(String(options.model));
  if (options.responseId !== undefined && options.responseId !== null) {
    meta["idemcore.response_id"] = clean(String(options.responseId));
  }
  if (options.extraMetadata) {
    const extra = sanitizeMetadata(options.extraMetadata, { dropSignature: true, secrets });
    if (isRecord(extra)) {
      for (const [k, v] of Object.entries(extra)) {
        if (!(RECEIPT_METADATA_KEYS as readonly string[]).includes(k)) meta[k] = v;
      }
    }
  }

  const scoreValue: number | null =
    (options.recordScore ?? true) && verify ? (verification.valid ? 1.0 : 0.0) : null;
  const scores: Record<string, number> = scoreValue !== null ? { [SCORE_RECEIPT_VERIFIED]: scoreValue } : {};

  const event: Record<string, unknown> = { metadata: { ...meta } };
  if (scoreValue !== null) event.scores = { ...scores };
  const sopts: SanitizeOptions = { dropSignature: true, secrets };
  if (options.input !== undefined) event.input = sanitizeMetadata(options.input, sopts);
  if (options.output !== undefined) event.output = sanitizeMetadata(options.output, sopts);
  if (options.expected !== undefined) event.expected = sanitizeMetadata(options.expected, sopts);

  let attachmentPath: string | null = null;
  if (options.attachReceipt && presentReceipt(receipt)) {
    let digest: string | null = verification.receiptSha256 ?? options.receiptSha256 ?? null;
    if (!digest) {
      try {
        digest = computeReceiptSha256(receipt);
      } catch {
        digest = null;
      }
    }
    attachmentPath = canonicalArtifactPath(digest);
  }

  let span: unknown = null;
  if (
    (options.startSpan ?? true) &&
    target !== null &&
    target !== undefined &&
    isCallable(target, "startSpan")
  ) {
    span = safeCall(target, "startSpan", { name: options.spanName ?? DEFAULT_SPAN_NAME }) ?? null;
  }
  const logTarget = span !== null ? span : target;

  if (attachmentPath !== null && presentReceipt(receipt)) {
    const redacted = artifactReceipt(receipt);
    const text = JSON.stringify(sortKeysDeep(redacted));
    const attachment = makeAttachment(target, text, attachmentPath);
    const outField = event.output;
    if (isRecord(outField)) {
      event.output = { ...outField, [RECEIPT_ATTACHMENT_KEY]: attachment };
    } else if (outField === undefined || outField === null) {
      event.output = { [RECEIPT_ATTACHMENT_KEY]: attachment };
    } else {
      event.output = { output: outField, [RECEIPT_ATTACHMENT_KEY]: attachment };
    }
  }

  const logged = logEvent(logTarget, event);
  const spanIdRaw = span !== null && isRecord(span) ? span.id : undefined;
  const result: BraintrustRecordResult = {
    verification,
    metadata: meta,
    scores,
    scoreValue,
    event,
    span,
    spanId: spanIdRaw !== undefined && spanIdRaw !== null ? String(spanIdRaw) : null,
    attachmentPath,
    attachmentWritten: attachmentPath !== null && logged,
    logged,
    valid: Boolean(verification.valid),
    reason: verification.reason,
    receiptSha256: verification.receiptSha256,
    keyId: verification.keyId,
  };

  if (span !== null) closeSpan(span);

  if (options.strictReceipts && verify && !verification.valid) {
    throw new IdemcoreReceiptRecordError(
      "Idemcore receipt verification failed: " + verification.reason,
      verification,
      result,
    );
  }
  return result;
}

function sortKeysDeep(value: unknown): unknown {
  if (Array.isArray(value)) return value.map((v) => sortKeysDeep(v));
  if (isRecord(value)) {
    const out: Record<string, unknown> = {};
    for (const k of Object.keys(value).sort()) out[k] = sortKeysDeep(value[k]);
    return out;
  }
  return value;
}
