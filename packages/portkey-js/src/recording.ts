/**
 * Record Idemcore signed-receipt metadata, feedback, and redacted payloads in Portkey.
 */
import type { KeyObject } from "node:crypto";
import { FallbackPortkeyLogger, PortkeyFeedbackClient, isCallable, plain, safeCall } from "./portkey.js";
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
export const FEEDBACK_WEIGHT = 1.0;
export const HEADER_PORTKEY_METADATA = "x-portkey-metadata";
export const PAYLOAD_DIR = "receipts";
export const PAYLOAD_CONTENT_TYPE = "application/json";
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
  /(api[_-]?key|authorization|auth[_-]?token|secret|password|passwd|private[_-]?key|bearer|credential|access[_-]?token|portkey[_-]?api[_-]?key|token|compute|internal|hardware|device|backend[_-]?id|node[_-]?id|host[_-]?id)/i;
const SIGNATURE_OR_KEY = /(signature|^sig$|public[_-]?key)/i;
const SENSITIVE_VALUE =
  /(bearer\s+\S+|\b(?:ick|ictk|idsa|idt|idc_live|portkey)_[A-Za-z0-9_-]{12,}\b|\bsk-[A-Za-z0-9_-]{12,}\b)/gi;
const MAX_DEPTH = 16;

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

export interface SanitizeOptions {
  /** Drop signature and public key fields (default true). */
  dropSignature?: boolean;
  /** Extra literal secret strings (configured API keys) to replace with `[redacted]`. */
  secrets?: Iterable<string>;
}

function scrubber(secrets?: Iterable<string>): Set<string> {
  const out = new Set<string>();
  if (secrets) {
    for (const s of secrets) {
      if (typeof s === "string" && s.trim().length >= 4) out.add(s.trim());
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
 * Keys that look like API keys, tokens, authorization values, passwords, signatures,
 * public or private keys, or internal compute fields are dropped. Strings that look like
 * bearer tokens or credentials, and any literal secret passed in `secrets`, are replaced
 * with `[redacted]`.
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
    if (v instanceof Uint8Array) return sanitizeString(new TextDecoder().decode(v), secrets);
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
export function canonicalPayloadPath(digest: string | null | undefined): string | null {
  if (typeof digest !== "string") return null;
  const normalized = digest.trim().toLowerCase();
  if (!SHA256_RE.test(normalized)) return null;
  return PAYLOAD_DIR + "/" + normalized + ".json";
}

/**
 * Return the redacted canonical receipt content for the optional Portkey payload.
 *
 * The payload stores the canonical signed payload fields without the raw signature,
 * embedded public key, credentials, or internal compute fields. The name
 * `receipts/<sha256>.json` carries the canonical SHA-256 digest of the receipt.
 * The raw signature stays in the in-memory `ReceiptLedger` and the optional JSONL
 * receipt log for offline verification.
 */
export function payloadReceipt(receipt: IdemcoreReceipt): Record<string, unknown> {
  let payload: unknown;
  try {
    payload = JSON.parse(new TextDecoder().decode(canonicalReceiptBytes(receipt)));
  } catch {
    return {};
  }
  const cleaned = sanitizeMetadata(payload, { dropSignature: true, secrets: receiptSecrets(receipt) });
  return isRecord(cleaned) ? cleaned : {};
}

export const redactedReceipt = payloadReceipt;

/** Build the Idemcore receipt fields written to Portkey metadata and feedback. */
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
  const secrets = scrubber(receiptSecrets(receipt));
  const clean = (v: string): string => sanitizeString(v, secrets);
  const metadata: Record<string, unknown> = {
    [KEY_RECEIPT_PRESENT]: present,
    [KEY_RECEIPT_SHA256]: present && digest ? clean(String(digest)) : "",
    [KEY_RECEIPT_VERIFIED]: verify ? Boolean(verification.valid) : false,
    [KEY_RECEIPT_KEY_ID]: present && verification.keyId ? clean(String(verification.keyId)) : "",
  };
  if (verify && !verification.valid) metadata[KEY_RECEIPT_REASON] = clean(String(verification.reason));
  return metadata;
}

// eslint-disable-next-line no-control-regex
const HEADER_VALUE_BAD = /[\r\n\x00-\x1f\x7f]/g;

function sortKeysDeep(value: unknown): unknown {
  if (Array.isArray(value)) return value.map((v) => sortKeysDeep(v));
  if (isRecord(value)) {
    const out: Record<string, unknown> = {};
    for (const k of Object.keys(value).sort()) out[k] = sortKeysDeep(value[k]);
    return out;
  }
  return value;
}

function latin1(text: string): string {
  return Array.from(text)
    .map((ch) => ((ch.codePointAt(0) ?? 0) > 255 ? "?" : ch))
    .join("");
}

/** Return the sanitized JSON string for the `x-portkey-metadata` header. */
export function metadataHeaderValue(
  metadata: Record<string, unknown> | null | undefined,
  options: { secrets?: Iterable<string> } = {},
): string {
  const cleaned = sanitizeMetadata({ ...(metadata ?? {}) }, { dropSignature: true, secrets: options.secrets });
  const text = JSON.stringify(sortKeysDeep(plain(isRecord(cleaned) ? cleaned : {}))) ?? "{}";
  return latin1(text.replace(HEADER_VALUE_BAD, " "));
}

/** Return a header-safe, sanitized string for the optional `x-portkey-config` header. */
export function configHeaderValue(
  config: string | Record<string, unknown>,
  options: { secrets?: Iterable<string> } = {},
): string {
  const secrets = scrubber(options.secrets);
  let text: string;
  if (typeof config === "string") {
    text = sanitizeString(config, secrets);
  } else {
    const cleaned = sanitizeMetadata({ ...config }, { dropSignature: true, secrets: options.secrets });
    text = JSON.stringify(sortKeysDeep(plain(isRecord(cleaned) ? cleaned : {}))) ?? "{}";
  }
  return latin1(text.replace(HEADER_VALUE_BAD, " "));
}

/** Build a weighted feedback record compatible with Portkey /v1/feedback. */
export function buildFeedback(
  metadata: Record<string, unknown>,
  value: number,
  options: { traceId?: string | null; weight?: number } = {},
): Record<string, unknown> {
  const body: Record<string, unknown> = {};
  if (options.traceId) body.trace_id = String(options.traceId);
  body.value = Math.trunc(value);
  body.weight = options.weight ?? FEEDBACK_WEIGHT;
  body.metadata = { ...metadata };
  return body;
}

export type PortkeyTargetKind = "http" | "logger" | "callable" | "dict" | "list" | "properties" | null;

/** Outcome of recording an Idemcore receipt in Portkey. */
export interface PortkeyRecordResult {
  verification: ReceiptVerificationResult;
  /** Receipt fields (plus sanitized extra metadata keys when supplied through `metadata`). */
  metadata: Record<string, unknown>;
  /** Portkey metadata: sanitized extra metadata plus the receipt fields and feedback score field. */
  portkeyMetadata: Record<string, unknown>;
  /** Weighted feedback record (`value` 1 or 0, `weight` 1.0, `metadata`, optional `trace_id`). */
  feedback: Record<string, unknown>;
  scoreValue: number | null;
  entry: Record<string, unknown>;
  logId: string | null;
  traceId: string | null;
  target: unknown;
  targetKind: PortkeyTargetKind;
  payloadPath: string | null;
  /** Redacted canonical receipt content of the optional payload, when requested. */
  payloadContent: Record<string, unknown> | null;
  recorded: boolean;
  payloadWritten: boolean;
  reasonText: string | null;
  valid: boolean;
  reason: string;
  receiptSha256: string | null;
  keyId: string | null;
  /** Alias of payloadPath. */
  attachmentPath: string | null;
}

export interface RecordReceiptOptions {
  receiptSha256?: string | null;
  publicKey?: string | Uint8Array | KeyObject;
  /** Verify the receipt offline (default true). */
  verify?: boolean;
  /** Precomputed verification result. */
  verification?: ReceiptVerificationResult;
  inputs?: unknown;
  outputs?: unknown;
  model?: string | null;
  responseId?: string | null;
  /** Portkey trace id (`x-portkey-trace-id`) used to correlate a post-call feedback record. */
  traceId?: string | null;
  /** Include the redacted canonical receipt payload receipts/<sha256>.json (default false). */
  attachReceipt?: boolean;
  extraMetadata?: Record<string, unknown>;
  /** Configured API keys to scrub from recorded data. */
  secrets?: Iterable<string>;
  /** Fail closed: record the failed metadata and the 0 feedback value, then throw IdemcoreReceiptError. */
  strictReceipts?: boolean;
}

/** Raised by recordReceiptInPortkey with strictReceipts: true when verification fails. */
export class IdemcoreReceiptError extends Error {
  readonly verification: ReceiptVerificationResult;
  readonly record: PortkeyRecordResult | null;
  constructor(message: string, verification: ReceiptVerificationResult, record: PortkeyRecordResult | null = null) {
    super(message);
    this.name = "IdemcoreReceiptError";
    this.verification = verification;
    this.record = record;
  }
}

const LOGGER_METHODS = ["log", "record", "addFeedback", "add_feedback", "feedback"] as const;

/** Classify a Portkey logging target. */
export function classifyTarget(target: unknown): PortkeyTargetKind {
  if (target === null || target === undefined) return null;
  if (target instanceof PortkeyFeedbackClient) return "http";
  if (Array.isArray(target)) return "list";
  if (isRecord(target)) {
    for (const name of LOGGER_METHODS) {
      if (isCallable(target, name)) return "logger";
    }
    if (isRecord(target.metadata) || isRecord(target.properties)) return "properties";
    return "dict";
  }
  if (typeof target === "function") return "callable";
  return null;
}

async function logToLogger(target: Record<string, unknown>, entry: Record<string, unknown>): Promise<[boolean, unknown]> {
  for (const name of LOGGER_METHODS) {
    if (!isCallable(target, name)) continue;
    let [called, result] = safeCall(target, name, { ...entry });
    if (!called) [called, result] = safeCall(target, name, { entry: { ...entry } });
    if (called) {
      try {
        result = await result;
        return [true, result];
      } catch {
        return [false, null];
      }
    }
  }
  return [false, null];
}

function mergeMetadataObj(target: Record<string, unknown>, values: Record<string, unknown>): boolean {
  let wrote = false;
  for (const name of ["metadata", "properties"]) {
    const current = target[name];
    if (isRecord(current)) {
      try {
        Object.assign(current, values);
        wrote = true;
      } catch {
        // duck-typed mapping that rejects writes
      }
    }
  }
  return wrote;
}

/**
 * Verify an Idemcore receipt offline and record it on a Portkey logging target.
 *
 * Records `idemcore.receipt.present`, `idemcore.receipt.sha256`, `idemcore.receipt.verified`,
 * `idemcore.receipt.key_id` (plus `idemcore.receipt.reason` on failure) in Portkey metadata,
 * the weighted feedback `idemcore_receipt_verified` (`value` 1 or 0, `weight` 1.0), and
 * optionally the redacted canonical receipt payload `receipts/<sha256>.json`.
 *
 * Targets: `FallbackPortkeyLogger` or any duck-typed logger with `log()`, `record()`,
 * `addFeedback()`, or `feedback()`; a `PortkeyFeedbackClient` (HTTP POST /v1/feedback);
 * a plain object or array collector; an object exposing `metadata`/`properties` objects;
 * a function. When target is null or undefined, nothing is written.
 *
 * With `strictReceipts: true` the failed metadata and the 0 feedback value are recorded before
 * `IdemcoreReceiptError` is thrown (fail-closed).
 */
export async function recordReceiptInPortkey(
  target: unknown,
  receipt: IdemcoreReceipt | null | undefined,
  options: RecordReceiptOptions = {},
): Promise<PortkeyRecordResult> {
  const verify = options.verify ?? true;
  let verification = options.verification;
  if (!verification) {
    if (verify) {
      verification = verifyReceipt(receipt ?? null, {
        ...(options.publicKey !== undefined ? { publicKey: options.publicKey } : {}),
        ...(options.receiptSha256 ? { expectedSha256: options.receiptSha256 } : {}),
      });
    } else {
      verification = {
        valid: false,
        reason: "verification_disabled",
        receiptSha256: options.receiptSha256 ?? null,
        keyId: isRecord(receipt) && receipt.key_id ? String(receipt.key_id) : null,
        signatureVerified: false,
        hashVerified: false,
      };
    }
  }

  const present = presentReceipt(receipt);
  const rSecrets = receiptSecrets(receipt);
  let meta = receiptMetadata(receipt, verification, {
    receiptSha256: options.receiptSha256 ?? null,
    verify,
  });
  const keyScrub = [...scrubber(options.secrets)];
  const scrubAll = [...rSecrets, ...keyScrub];
  const extra = options.extraMetadata ? sanitizeMetadata({ ...options.extraMetadata }, { secrets: scrubAll }) : {};
  const portkeyMetadata: Record<string, unknown> = {};
  if (isRecord(extra)) Object.assign(portkeyMetadata, extra);
  Object.assign(portkeyMetadata, meta);

  let scoreValue: number | null = null;
  let reasonText: string | null = null;
  if (verify) {
    scoreValue = verification.valid ? 1 : 0;
    if (!verification.valid) reasonText = sanitizeString(String(verification.reason), scrubber(rSecrets));
  }
  if (scoreValue !== null) portkeyMetadata[SCORE_RECEIPT_VERIFIED] = scoreValue;

  const digest =
    typeof meta[KEY_RECEIPT_SHA256] === "string" && meta[KEY_RECEIPT_SHA256] ? (meta[KEY_RECEIPT_SHA256] as string) : null;
  const payloadPath = options.attachReceipt && present ? canonicalPayloadPath(digest) : null;
  const payloadContent = payloadPath && present ? payloadReceipt(receipt as IdemcoreReceipt) : null;

  const cleanTrace = options.traceId ? sanitizeString(String(options.traceId), scrubber(scrubAll)) : null;
  if (keyScrub.length) {
    const m = sanitizeMetadata(meta, { dropSignature: false, secrets: keyScrub });
    if (isRecord(m)) meta = m;
    if (reasonText) reasonText = sanitizeString(reasonText, scrubber(keyScrub));
    const p = sanitizeMetadata(portkeyMetadata, { dropSignature: false, secrets: keyScrub });
    if (isRecord(p)) {
      for (const k of Object.keys(portkeyMetadata)) delete portkeyMetadata[k];
      Object.assign(portkeyMetadata, p);
    }
  }
  const feedback = buildFeedback(portkeyMetadata, scoreValue ?? 0, { traceId: cleanTrace });

  const entry: Record<string, unknown> = { metadata: { ...portkeyMetadata }, feedback: plain(feedback) };
  if (cleanTrace) entry.trace_id = cleanTrace;
  if (options.responseId) entry.response_id = sanitizeString(String(options.responseId), scrubber(scrubAll));
  if (options.model) entry.model = String(options.model);
  if (reasonText) entry.feedback_reason = reasonText;
  if (options.inputs !== undefined && options.inputs !== null) {
    entry.request = sanitizeMetadata(plain(options.inputs), { secrets: scrubAll });
  }
  if (options.outputs !== undefined && options.outputs !== null) {
    entry.response = sanitizeMetadata(plain(options.outputs), { secrets: scrubAll });
  }
  let cleanedPayload: Record<string, unknown> | null = null;
  if (payloadPath && payloadContent) {
    const cp = sanitizeMetadata(payloadContent, { secrets: keyScrub });
    cleanedPayload = isRecord(cp) ? cp : {};
    entry.payloads = { [payloadPath]: cleanedPayload };
  }

  const result: PortkeyRecordResult = {
    verification,
    metadata: meta,
    portkeyMetadata,
    feedback,
    scoreValue,
    entry,
    logId: null,
    traceId: cleanTrace,
    target,
    targetKind: null,
    payloadPath,
    payloadContent: cleanedPayload,
    recorded: false,
    payloadWritten: false,
    reasonText,
    valid: Boolean(verification.valid),
    reason: verification.reason,
    receiptSha256: verification.receiptSha256,
    keyId: verification.keyId,
    attachmentPath: payloadPath,
  };

  const kind = classifyTarget(target);
  result.targetKind = kind;
  if (kind === "http") {
    result.recorded = Boolean(await (target as PortkeyFeedbackClient).log(entry));
    result.payloadWritten = result.recorded && payloadPath !== null;
  } else if (kind === "logger") {
    const [called, logId] = await logToLogger(target as Record<string, unknown>, entry);
    result.recorded = called;
    result.logId = typeof logId === "string" ? logId : null;
    result.payloadWritten = called && payloadPath !== null;
  } else if (kind === "callable") {
    try {
      await (target as (e: Record<string, unknown>) => unknown)({ ...entry });
      result.recorded = true;
      result.payloadWritten = payloadPath !== null;
    } catch {
      result.recorded = false;
    }
  } else if (kind === "dict") {
    const t = target as Record<string, unknown>;
    if (!Array.isArray(t.logs)) t.logs = [];
    if (Array.isArray(t.logs)) {
      (t.logs as unknown[]).push(plain(entry));
      result.recorded = true;
      result.payloadWritten = payloadPath !== null;
    }
    if (!isRecord(t.metadata)) t.metadata = {};
    if (isRecord(t.metadata)) Object.assign(t.metadata, portkeyMetadata);
  } else if (kind === "list") {
    (target as unknown[]).push(plain(entry));
    result.recorded = true;
    result.payloadWritten = payloadPath !== null;
  } else if (kind === "properties") {
    const values: Record<string, unknown> = { ...portkeyMetadata };
    if (payloadPath && cleanedPayload) values[payloadPath] = { ...cleanedPayload };
    result.recorded = mergeMetadataObj(target as Record<string, unknown>, values);
    result.payloadWritten = result.recorded && payloadPath !== null;
  }

  if (options.strictReceipts && !verification.valid) {
    throw new IdemcoreReceiptError(
      "Idemcore receipt verification failed: " + verification.reason,
      verification,
      result,
    );
  }
  return result;
}

export { FallbackPortkeyLogger };
