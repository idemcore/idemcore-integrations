/**
 * Record Idemcore signed-receipt properties in PostHog LLM Analytics $ai_generation events.
 */
import type { KeyObject } from "node:crypto";
import {
  AI_GENERATION_EVENT,
  classifyTarget,
  emitEvent,
  newId,
  plain,
  type PostHogEvent,
  type PostHogTargetKind,
} from "./posthog.js";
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
export const PAYLOAD_DIR = "receipts";
export const PAYLOAD_CONTENT_TYPE = "application/json";
export const REDACTED = "[redacted]";
export const DEFAULT_DISTINCT_ID = "idemcore";

export const AI_TRACE_ID = "$ai_trace_id";
export const AI_SPAN_ID = "$ai_span_id";
export const AI_PARENT_ID = "$ai_parent_id";
export const AI_MODEL = "$ai_model";
export const AI_PROVIDER = "$ai_provider";
export const AI_INPUT = "$ai_input";
export const AI_OUTPUT_CHOICES = "$ai_output_choices";
export const AI_HTTP_STATUS = "$ai_http_status";
export const AI_PROVIDER_VALUE = "idemcore";

export const AI_PROPERTY_KEYS = [
  AI_TRACE_ID,
  AI_SPAN_ID,
  AI_MODEL,
  AI_PROVIDER,
  AI_INPUT,
  AI_OUTPUT_CHOICES,
  AI_HTTP_STATUS,
] as const;

export const RECEIPT_METADATA_KEYS = [
  KEY_RECEIPT_PRESENT,
  KEY_RECEIPT_SHA256,
  KEY_RECEIPT_VERIFIED,
  KEY_RECEIPT_KEY_ID,
  KEY_RECEIPT_REASON,
] as const;

const SHA256_RE = /^[0-9a-f]{64}$/;
const SENSITIVE_KEY =
  /(api[_-]?key|authorization|auth[_-]?token|secret|password|passwd|private[_-]?key|bearer|credential|access[_-]?token|posthog[_-]?api[_-]?key|token|compute|internal|hardware|device|backend[_-]?id|node[_-]?id|host[_-]?id)/i;
const SIGNATURE_OR_KEY = /(signature|^sig$|public[_-]?key)/i;
const SENSITIVE_VALUE =
  /(bearer\s+\S+|\b(?:ick|ictk|idsa|idt|idc_live|phc|phx)_[A-Za-z0-9_-]{12,}\b|\bsk-[A-Za-z0-9_-]{12,}\b)/gi;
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
 * Return the redacted canonical receipt content for the optional PostHog payload.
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

/** Build the Idemcore receipt properties written to PostHog $ai_generation events. */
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

export interface BuildEventOptions {
  receiptSha256?: string | null;
  model?: string | null;
  aiInput?: unknown;
  outputChoices?: unknown;
  httpStatus?: number | null;
  traceId?: string | null;
  spanId?: string | null;
  parentId?: string | null;
  distinctId?: string | null;
  /** Omit $ai_input and $ai_output_choices while keeping receipt proofs (default false). */
  privacyMode?: boolean;
  /** Attach the redacted canonical receipt payload as property receipts/<sha256>.json (default false). */
  attachReceipt?: boolean;
  /** Custom properties (sanitized). */
  properties?: Record<string, unknown>;
  /** Configured API keys to scrub from recorded data. */
  secrets?: Iterable<string>;
  verify?: boolean;
}

/**
 * Build a redacted PostHog LLM Analytics $ai_generation event.
 *
 * The event carries the standard PostHog LLM Analytics properties ($ai_trace_id,
 * $ai_span_id, $ai_model, $ai_provider "idemcore", $ai_input, $ai_output_choices,
 * $ai_http_status), the signed receipt properties (idemcore.receipt.present, .sha256,
 * .verified, .key_id, plus .reason on failure), and the numeric score
 * idemcore_receipt_verified (1.0 verified, 0.0 otherwise). With privacyMode: true,
 * $ai_input and $ai_output_choices are omitted while receipt hashes and proofs stay.
 */
export function buildAiGenerationEvent(
  receipt: IdemcoreReceipt | null | undefined,
  verification: ReceiptVerificationResult,
  options: BuildEventOptions = {},
): PostHogEvent {
  const scrubAll = [...receiptSecrets(receipt), ...scrubber(options.secrets)];
  const present = presentReceipt(receipt);
  const meta = receiptMetadata(receipt, verification, {
    receiptSha256: options.receiptSha256 ?? null,
    verify: options.verify ?? true,
  });
  const props: Record<string, unknown> = {};
  if (options.properties) {
    const cleaned = sanitizeMetadata(plain({ ...options.properties }), { secrets: scrubAll });
    if (isRecord(cleaned)) Object.assign(props, cleaned);
  }
  props[AI_TRACE_ID] = options.traceId ? String(options.traceId) : newId();
  props[AI_SPAN_ID] = options.spanId ? String(options.spanId) : newId();
  if (options.parentId !== undefined && options.parentId !== null) props[AI_PARENT_ID] = String(options.parentId);
  props[AI_MODEL] = options.model !== undefined && options.model !== null ? String(options.model) : "";
  props[AI_PROVIDER] = AI_PROVIDER_VALUE;
  if (options.httpStatus !== undefined && options.httpStatus !== null) props[AI_HTTP_STATUS] = Math.trunc(Number(options.httpStatus));
  if (options.privacyMode) {
    delete props[AI_INPUT];
    delete props[AI_OUTPUT_CHOICES];
  } else {
    if (options.aiInput !== undefined && options.aiInput !== null) props[AI_INPUT] = plain(options.aiInput);
    if (options.outputChoices !== undefined && options.outputChoices !== null) {
      props[AI_OUTPUT_CHOICES] = plain(options.outputChoices);
    }
  }
  Object.assign(props, meta);
  props[SCORE_RECEIPT_VERIFIED] = meta[KEY_RECEIPT_VERIFIED] ? 1.0 : 0.0;
  if (options.attachReceipt && present) {
    const digest = typeof meta[KEY_RECEIPT_SHA256] === "string" && meta[KEY_RECEIPT_SHA256]
      ? (meta[KEY_RECEIPT_SHA256] as string)
      : computeReceiptSha256(receipt as IdemcoreReceipt);
    const path = canonicalPayloadPath(digest);
    if (path !== null) props[path] = payloadReceipt(receipt as IdemcoreReceipt);
  }
  const cleanedProps = sanitizeMetadata(props, { dropSignature: true, secrets: scrubAll });
  let distinctId: string = options.distinctId !== undefined && options.distinctId !== null
    ? String(options.distinctId)
    : DEFAULT_DISTINCT_ID;
  distinctId = sanitizeString(distinctId, scrubber(scrubAll));
  return {
    event: AI_GENERATION_EVENT,
    distinct_id: distinctId,
    properties: isRecord(cleanedProps) ? cleanedProps : {},
  };
}

export interface RecordReceiptOptions extends BuildEventOptions {
  publicKey?: string | Uint8Array | KeyObject;
  expectedSha256?: string | null;
  /** Precomputed verification result. */
  verification?: ReceiptVerificationResult;
  /** Fail closed: emit the failed event, then throw IdemcoreReceiptError. */
  strictReceipts?: boolean;
}

export interface PostHogRecordResult {
  event: string;
  distinctId: string | null;
  properties: Record<string, unknown>;
  /** Places the event was written to. */
  written: string[];
  verification: ReceiptVerificationResult;
  targetKind: PostHogTargetKind;
  valid: boolean;
  reason: string;
}

/** Raised with strictReceipts: true when verification fails. */
export class IdemcoreReceiptError extends Error {
  readonly verification: ReceiptVerificationResult;
  readonly event: PostHogEvent | null;
  constructor(message: string, verification: ReceiptVerificationResult, event: PostHogEvent | null = null) {
    super(message);
    this.name = "IdemcoreReceiptError";
    this.verification = verification;
    this.event = event;
  }
}

/**
 * Verify an Idemcore receipt offline and emit a PostHog $ai_generation event with the
 * signed receipt properties.
 *
 * Targets: a duck-typed PostHog client with capture(), PostHogCaptureClient (HTTP POST
 * /capture/), FallbackPostHogRecorder, arrays, object collectors, or functions. When the
 * target is null or undefined, nothing is written.
 *
 * With strictReceipts: true the failed event (idemcore.receipt.verified false,
 * idemcore_receipt_verified 0.0) is emitted before IdemcoreReceiptError is thrown (fail-closed).
 */
export async function recordReceiptInPostHog(
  target: unknown,
  receipt: IdemcoreReceipt | null | undefined,
  options: RecordReceiptOptions = {},
): Promise<PostHogRecordResult> {
  const verify = options.verify ?? true;
  let verification = options.verification;
  const expected = options.expectedSha256 ?? options.receiptSha256 ?? null;
  if (!verification) {
    if (verify) {
      verification = verifyReceipt(receipt ?? null, {
        ...(options.publicKey !== undefined ? { publicKey: options.publicKey } : {}),
        ...(expected ? { expectedSha256: expected } : {}),
      });
    } else {
      verification = {
        valid: false,
        reason: "verification_disabled",
        receiptSha256: expected,
        keyId: isRecord(receipt) && receipt.key_id ? String(receipt.key_id) : null,
        signatureVerified: false,
        hashVerified: false,
      };
    }
  }
  const event = buildAiGenerationEvent(receipt, verification, { ...options, receiptSha256: expected });
  const written = await emitEvent(target, event);
  const result: PostHogRecordResult = {
    event: String(event.event),
    distinctId: typeof event.distinct_id === "string" ? event.distinct_id : null,
    properties: isRecord(event.properties) ? { ...event.properties } : {},
    written,
    verification,
    targetKind: classifyTarget(target),
    valid: Boolean(verification.valid),
    reason: verification.reason,
  };
  if (options.strictReceipts && !verification.valid) {
    throw new IdemcoreReceiptError(
      "Idemcore receipt verification failed: " + verification.reason,
      verification,
      { ...event, written },
    );
  }
  return result;
}
