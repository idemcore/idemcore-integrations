/**
 * Attach Idemcore signed-receipt metadata to Sentry AI monitoring GenAI spans,
 * breadcrumbs, and contexts.
 */
import type { KeyObject } from "node:crypto";
import {
  GEN_AI_SYSTEM,
  SPAN_OP,
  BREADCRUMB_CATEGORY,
  CONTEXT_NAME,
  FallbackSentrySpan,
  classifyTarget,
  isCallable,
  plain,
  type SentryBreadcrumb,
  type SentryTargetKind,
  type Dict,
} from "./sentry.js";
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
export const KEY_RECEIPT_ID = "idemcore.receipt.id";
export const KEY_RECEIPT_ID_ALIAS = "receipt_id";
export const KEY_RECEIPT_REASON = "idemcore.receipt.reason";
export const KEY_CHAIN_DIGEST = "chain_digest";
export const KEY_MODEL = "model";
export const KEY_VERIFIED = "verified";
export const KEY_PROVIDER = "model_provider";
export const SCORE_RECEIPT_VERIFIED = "idemcore_receipt_verified";
export const PAYLOAD_DIR = "receipts";
export const REDACTED = "[redacted]";

export const RECEIPT_METADATA_KEYS = [
  KEY_RECEIPT_PRESENT,
  KEY_RECEIPT_SHA256,
  KEY_RECEIPT_VERIFIED,
  KEY_RECEIPT_KEY_ID,
  KEY_RECEIPT_ID,
  KEY_RECEIPT_ID_ALIAS,
  KEY_CHAIN_DIGEST,
  KEY_MODEL,
  KEY_VERIFIED,
  KEY_RECEIPT_REASON,
] as const;

const RECEIPT_ID_FIELDS = ["receipt_id", "id"];
const SHA256_RE = /^[0-9a-f]{64}$/;
const SENSITIVE_KEY =
  /(api[_-]?key|authorization|auth[_-]?token|secret|password|passwd|private[_-]?key|bearer|credential|access[_-]?token|token|dsn|compute|internal|hardware|device|backend[_-]?id|node[_-]?id|host[_-]?id)/i;
const SIGNATURE_OR_KEY = /(signature|^sig$|public[_-]?key)/i;
const SENSITIVE_VALUE =
  /(bearer\s+\S+|\b(?:ick|ictk|idsa|idt|idc_live)_[A-Za-z0-9_-]{12,}\b|\bsk-[A-Za-z0-9_-]{12,}\b)/gi;
const MAX_DEPTH = 16;

export function isRecord(value: unknown): value is Dict {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/** Raised in strict mode when a receipt is missing, malformed, or fails verification. */
export class IdemcoreReceiptError extends Error {
  readonly verification: ReceiptVerificationResult;
  readonly spanRecord: SentrySpanRecord | null;
  constructor(message: string, verification: ReceiptVerificationResult, spanRecord: SentrySpanRecord | null = null) {
    super(message);
    this.name = "IdemcoreReceiptError";
    this.verification = verification;
    this.spanRecord = spanRecord;
  }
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
      const out: Dict = {};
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

function receiptField(receipt: unknown, names: string[]): unknown {
  if (!isRecord(receipt)) return undefined;
  for (const name of names) {
    const v = receipt[name];
    if (v !== undefined && v !== null && typeof v !== "object") return v;
  }
  return undefined;
}

/** Return `receipts/<sha256>.json` when digest is a valid 64-hex SHA-256. */
export function canonicalPayloadPath(digest: string | null | undefined): string | null {
  if (typeof digest !== "string") return null;
  const normalized = digest.trim().toLowerCase();
  if (!SHA256_RE.test(normalized)) return null;
  return PAYLOAD_DIR + "/" + normalized + ".json";
}

/**
 * Return the redacted canonical receipt content for the optional payload.
 *
 * The payload stores the canonical signed payload fields without the raw signature,
 * embedded public key, credentials, or internal compute fields. The name
 * `receipts/<sha256>.json` carries the canonical SHA-256 digest of the receipt.
 * The raw signature stays in the in-memory `ReceiptLedger` and the optional JSONL
 * receipt log for offline verification.
 */
export function payloadReceipt(receipt: IdemcoreReceipt): Dict {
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

/** Build the Idemcore receipt fields written to Sentry GenAI span data. */
export function receiptMetadata(
  receipt: unknown,
  verification: ReceiptVerificationResult,
  options: { receiptSha256?: string | null; verify?: boolean } = {},
): Dict {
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
  const metadata: Dict = {
    [KEY_RECEIPT_PRESENT]: present,
    [KEY_RECEIPT_SHA256]: present && digest ? clean(String(digest)) : "",
    [KEY_RECEIPT_VERIFIED]: verify ? Boolean(verification.valid) : false,
    [KEY_RECEIPT_KEY_ID]: present && verification.keyId ? clean(String(verification.keyId)) : "",
  };
  if (verify && !verification.valid) metadata[KEY_RECEIPT_REASON] = clean(String(verification.reason));
  return metadata;
}


export interface BuildSpanRecordOptions {
  receiptSha256?: string | null;
  /** Response model (defaults to the receipt model). */
  model?: string | null;
  /** Requested model (defaults to the response model). */
  requestModel?: string | null;
  /** Token usage of the response (prompt_tokens / completion_tokens / total_tokens). */
  usage?: Dict | null;
  inputData?: unknown;
  outputData?: unknown;
  /** Replace prompt and output content with [redacted] while keeping receipt proofs (default false). */
  privacyMode?: boolean;
  /** Attach the redacted canonical receipt payload as span data receipts/<sha256>.json (default false). */
  attachReceipt?: boolean;
  /** Extra span data (sanitized). */
  metadata?: Dict;
  /** Extra span tags (sanitized). */
  tags?: Dict;
  /** Configured API keys or DSNs to scrub from recorded data. */
  secrets?: Iterable<string>;
  verify?: boolean;
  spanName?: string;
  /** Error type name when the call failed. */
  errorType?: string | null;
}

/** Redacted GenAI span record built for a Sentry target. */
export interface SentrySpanRecord {
  op: string;
  name: string;
  modelName: string;
  modelProvider: string;
  inputData: unknown;
  outputData: unknown;
  /** Span attributes / data (gen_ai.* plus Idemcore receipt fields). */
  data: Dict;
  /** Idemcore receipt metadata subset of data. */
  metadata: Dict;
  tags: Record<string, string>;
  status: string;
  breadcrumb: SentryBreadcrumb;
  context: Dict;
  verified: boolean;
  privacyMode: boolean;
  errorType: string | null;
  verification: ReceiptVerificationResult;
  written: string[];
  spanObject: unknown;
  targetKind: SentryTargetKind;
}

export const STATUS_OK = "ok";
export const STATUS_DATA_LOSS = "data_loss";
export const STATUS_INTERNAL_ERROR = "internal_error";
export const KEY_INPUT = "idemcore.input";
export const KEY_OUTPUT = "idemcore.output";
export const KEY_ERROR_TYPE = "idemcore.error.type";
export const GEN_AI_SYSTEM_KEY = "gen_ai.system";
export const GEN_AI_OPERATION_KEY = "gen_ai.operation.name";
export const GEN_AI_REQUEST_MODEL_KEY = "gen_ai.request.model";
export const GEN_AI_RESPONSE_MODEL_KEY = "gen_ai.response.model";
export const GEN_AI_USAGE_INPUT_KEY = "gen_ai.usage.input_tokens";
export const GEN_AI_USAGE_OUTPUT_KEY = "gen_ai.usage.output_tokens";
export const GEN_AI_USAGE_TOTAL_KEY = "gen_ai.usage.total_tokens";

function tagValue(value: unknown): string {
  if (typeof value === "boolean") return value ? "true" : "false";
  return String(value);
}

function usageValue(usage: unknown, names: string[]): number | null {
  if (!isRecord(usage)) return null;
  for (const n of names) {
    const v = usage[n];
    if (typeof v === "number" && Number.isFinite(v)) return v;
  }
  return null;
}

function stringify(value: unknown): string {
  return typeof value === "string" ? value : JSON.stringify(value);
}

/**
 * Build the redacted Sentry GenAI span record (span data, tags, status, breadcrumb, context).
 *
 * Span data carries gen_ai.system ("idemcore"), gen_ai.operation.name ("chat"),
 * gen_ai.request.model, gen_ai.response.model, gen_ai.usage.* token counts,
 * idemcore.receipt.present, .sha256, .verified, .key_id, idemcore.receipt.id / receipt_id,
 * chain_digest (when the receipt has one), model, verified, and idemcore.receipt.reason on
 * failure. Tags mirror the receipt fields as strings. The breadcrumb uses category
 * "gen_ai.idemcore" and the structured context is written as "idemcore_receipt".
 * With privacyMode: true the input and output content is replaced by [redacted] while
 * receipt hashes, proofs, and the verification status stay.
 */
export function buildSpanRecord(
  receipt: IdemcoreReceipt | null | undefined,
  verification: ReceiptVerificationResult,
  options: BuildSpanRecordOptions = {},
): SentrySpanRecord {
  const scrubAll = [...receiptSecrets(receipt), ...scrubber(options.secrets)];
  const present = presentReceipt(receipt);
  const meta = receiptMetadata(receipt, verification, {
    receiptSha256: options.receiptSha256 ?? null,
    verify: options.verify ?? true,
  });
  const verified = Boolean(meta[KEY_RECEIPT_VERIFIED]);
  const spanMeta: Dict = {};
  if (options.metadata) {
    const extra = sanitizeMetadata(plain({ ...options.metadata }), { secrets: scrubAll });
    if (isRecord(extra)) Object.assign(spanMeta, extra);
  }
  Object.assign(spanMeta, meta);
  const receiptId = receiptField(receipt, RECEIPT_ID_FIELDS);
  if (present && receiptId !== undefined) {
    const rid = sanitizeMetadata(String(receiptId), { secrets: scrubAll });
    spanMeta[KEY_RECEIPT_ID] = rid;
    spanMeta[KEY_RECEIPT_ID_ALIAS] = rid;
  }
  const chain = receiptField(receipt, [KEY_CHAIN_DIGEST]);
  if (present && chain !== undefined) {
    spanMeta[KEY_CHAIN_DIGEST] = sanitizeMetadata(String(chain), { secrets: scrubAll });
  }
  const resolvedModel =
    options.model !== undefined && options.model !== null ? options.model : receiptField(receipt, ["model"]);
  spanMeta[KEY_MODEL] = resolvedModel !== undefined && resolvedModel !== null ? String(resolvedModel) : "";
  spanMeta[KEY_VERIFIED] = verified;
  spanMeta[KEY_PROVIDER] = GEN_AI_SYSTEM;
  spanMeta[SCORE_RECEIPT_VERIFIED] = verified ? 1 : 0;

  if (options.attachReceipt && present) {
    const digest =
      typeof meta[KEY_RECEIPT_SHA256] === "string" && meta[KEY_RECEIPT_SHA256]
        ? (meta[KEY_RECEIPT_SHA256] as string)
        : computeReceiptSha256(receipt as IdemcoreReceipt);
    const path = canonicalPayloadPath(digest);
    if (path) spanMeta[path] = payloadReceipt(receipt as IdemcoreReceipt);
  }

  const cleaned = sanitizeMetadata(spanMeta, { dropSignature: true, secrets: scrubAll });
  const cleanedMeta: Dict = isRecord(cleaned) ? cleaned : {};

  const privacy = Boolean(options.privacyMode);
  let spanInput: unknown = null;
  let spanOutput: unknown = null;
  if (options.inputData !== undefined && options.inputData !== null) {
    spanInput = privacy
      ? REDACTED
      : sanitizeMetadata(plain(options.inputData), { dropSignature: false, secrets: scrubAll });
  }
  if (options.outputData !== undefined && options.outputData !== null) {
    spanOutput = privacy
      ? REDACTED
      : sanitizeMetadata(plain(options.outputData), { dropSignature: false, secrets: scrubAll });
  }

  const responseModel = String(cleanedMeta[KEY_MODEL] ?? "");
  const requestModel =
    options.requestModel !== undefined && options.requestModel !== null ? String(options.requestModel) : responseModel;
  const data: Dict = {
    [GEN_AI_SYSTEM_KEY]: GEN_AI_SYSTEM,
    [GEN_AI_OPERATION_KEY]: "chat",
    [GEN_AI_REQUEST_MODEL_KEY]: String(sanitizeMetadata(requestModel, { secrets: scrubAll })),
    [GEN_AI_RESPONSE_MODEL_KEY]: responseModel,
  };
  const usageFields: Array<[string, string[]]> = [
    [GEN_AI_USAGE_INPUT_KEY, ["prompt_tokens", "input_tokens"]],
    [GEN_AI_USAGE_OUTPUT_KEY, ["completion_tokens", "output_tokens"]],
    [GEN_AI_USAGE_TOTAL_KEY, ["total_tokens"]],
  ];
  for (const [key, names] of usageFields) {
    const v = usageValue(options.usage, names);
    if (v !== null) data[key] = v;
  }
  Object.assign(data, cleanedMeta);
  if (spanInput !== null) data[KEY_INPUT] = stringify(spanInput);
  if (spanOutput !== null) data[KEY_OUTPUT] = stringify(spanOutput);
  const errorType = options.errorType ? String(sanitizeMetadata(String(options.errorType), { secrets: scrubAll })) : null;
  if (errorType) data[KEY_ERROR_TYPE] = errorType;

  const tags: Record<string, string> = {};
  if (options.tags) {
    const t = sanitizeMetadata(plain({ ...options.tags }), { secrets: scrubAll });
    if (isRecord(t)) for (const [k, v] of Object.entries(t)) tags[k] = tagValue(v);
  }
  tags[GEN_AI_SYSTEM_KEY] = GEN_AI_SYSTEM;
  for (const [k, v] of Object.entries(cleanedMeta)) {
    if (k.startsWith(PAYLOAD_DIR + "/") || (typeof v === "object" && v !== null)) continue;
    if (k === SCORE_RECEIPT_VERIFIED) continue;
    tags[k === KEY_MODEL || k === KEY_VERIFIED ? "idemcore." + k : k] = tagValue(v);
  }

  let status: string;
  if (errorType) status = STATUS_INTERNAL_ERROR;
  else if (verified) status = STATUS_OK;
  else status = present ? STATUS_DATA_LOSS : STATUS_INTERNAL_ERROR;

  let level: string;
  if (errorType) level = "error";
  else if (verified) level = "info";
  else level = "warning";
  const crumbData: Dict = {};
  for (const [k, v] of Object.entries(data)) {
    if (k === KEY_INPUT || k === KEY_OUTPUT || (typeof v === "object" && v !== null)) continue;
    crumbData[k] = v;
  }
  const breadcrumb: SentryBreadcrumb = {
    category: BREADCRUMB_CATEGORY,
    type: level === "info" ? "info" : "error",
    level,
    message:
      "Idemcore chat " + responseModel + ": receipt " + (verified ? "verified" : "not verified") +
      (errorType ? " (" + errorType + ")" : ""),
    data: crumbData,
  };

  const context: Dict = {};
  for (const [k, v] of Object.entries(cleanedMeta)) context[k] = plain(v);
  for (const k of [
    GEN_AI_SYSTEM_KEY,
    GEN_AI_OPERATION_KEY,
    GEN_AI_REQUEST_MODEL_KEY,
    GEN_AI_RESPONSE_MODEL_KEY,
    GEN_AI_USAGE_INPUT_KEY,
    GEN_AI_USAGE_OUTPUT_KEY,
    GEN_AI_USAGE_TOTAL_KEY,
    KEY_ERROR_TYPE,
  ]) {
    if (k in data) context[k] = data[k];
  }
  context.status = status;

  return {
    op: SPAN_OP,
    name: options.spanName ?? ("chat " + responseModel).trim(),
    modelName: responseModel,
    modelProvider: GEN_AI_SYSTEM,
    inputData: spanInput,
    outputData: spanOutput,
    data,
    metadata: cleanedMeta,
    tags,
    status,
    breadcrumb,
    context,
    verified,
    privacyMode: privacy,
    errorType,
    verification,
    written: [],
    spanObject: null,
    targetKind: "unknown",
  };
}

function safeCall<T>(fn: () => T): T | undefined {
  try {
    return fn();
  } catch {
    return undefined;
  }
}

async function safeAwait<T>(fn: () => T | Promise<T>): Promise<T | undefined> {
  try {
    return await fn();
  } catch {
    return undefined;
  }
}

function isHub(target: unknown): boolean {
  return (
    isCallable(target, "startSpan") ||
    isCallable(target, "startInactiveSpan") ||
    isCallable(target, "startTransaction") ||
    isCallable(target, "addBreadcrumb") ||
    isCallable(target, "setContext")
  );
}

function isSpan(target: unknown): boolean {
  return (
    isCallable(target, "setAttribute") ||
    isCallable(target, "setAttributes") ||
    isCallable(target, "setData") ||
    isCallable(target, "setStatus") ||
    isCallable(target, "setTag")
  );
}

function statusCode(status: string): number {
  return status === STATUS_OK ? 1 : 2;
}

/** Write the record to a Sentry-style span via setAttributes / setAttribute / setData, setTag, setStatus. */
export function applyToSpan(span: unknown, record: SentrySpanRecord): boolean {
  if (span === null || span === undefined || !isSpan(span)) return false;
  const s = span as Dict;
  const entries = Object.entries(record.data).map(([k, v]) =>
    k.startsWith(PAYLOAD_DIR + "/") && typeof v === "object" && v !== null ? [k, JSON.stringify(v)] : [k, plain(v)],
  ) as Array<[string, unknown]>;
  let wroteData = false;
  if (isCallable(span, "setAttributes")) {
    const attrs: Dict = {};
    for (const [k, v] of entries) attrs[k] = v;
    wroteData =
      safeCall(() => {
        (s.setAttributes as (a: Dict) => unknown).call(span, attrs);
        return true;
      }) === true;
  }
  if (!wroteData) {
    const setter = isCallable(span, "setAttribute")
      ? "setAttribute"
      : isCallable(span, "setData")
        ? "setData"
        : null;
    if (setter) {
      for (const [k, v] of entries) {
        const ok =
          safeCall(() => {
            (s[setter] as (k: string, v: unknown) => unknown).call(span, k, v);
            return true;
          }) === true;
        if (ok) wroteData = true;
      }
    }
  }
  if (isCallable(span, "setTag")) {
    for (const [k, v] of Object.entries(record.tags)) {
      safeCall(() => (s.setTag as (k: string, v: unknown) => unknown).call(span, k, v));
    }
  }
  if (isCallable(span, "setStatus")) {
    // Sentry v7 style accepts a string status; OpenTelemetry-style spans expect { code, message }.
    const ok =
      safeCall(() => {
        (s.setStatus as (st: unknown) => unknown).call(span, record.status);
        return true;
      }) === true;
    if (!ok) {
      safeCall(() =>
        (s.setStatus as (st: unknown) => unknown).call(span, {
          code: statusCode(record.status),
          message: record.status,
        }),
      );
    }
  }
  return wroteData || isCallable(span, "setTag") || isCallable(span, "setStatus");
}

function writeBreadcrumb(hub: unknown, record: SentrySpanRecord): boolean {
  if (!isCallable(hub, "addBreadcrumb")) return false;
  const h = hub as Dict;
  const crumb = record.breadcrumb;
  const payload = { category: crumb.category, message: crumb.message, level: crumb.level, data: plain(crumb.data) };
  const ok =
    safeCall(() => {
      (h.addBreadcrumb as (b: unknown) => unknown).call(hub, payload);
      return true;
    }) === true;
  if (ok) return true;
  return (
    safeCall(() => {
      (h.addBreadcrumb as (...a: unknown[]) => unknown).call(hub, crumb.category, crumb.message, crumb.data);
      return true;
    }) === true
  );
}

function writeContext(hub: unknown, record: SentrySpanRecord): boolean {
  if (!isCallable(hub, "setContext")) return false;
  return (
    safeCall(() => {
      ((hub as Dict).setContext as (n: string, c: unknown) => unknown).call(hub, CONTEXT_NAME, plain(record.context));
      return true;
    }) === true
  );
}

function writeTags(hub: unknown, record: SentrySpanRecord): boolean {
  if (!isCallable(hub, "setTag")) return false;
  let ok = false;
  for (const [k, v] of Object.entries(record.tags)) {
    if (!k.startsWith("idemcore.")) continue;
    const r =
      safeCall(() => {
        ((hub as Dict).setTag as (k: string, v: unknown) => unknown).call(hub, k, v);
        return true;
      }) === true;
    ok = r || ok;
  }
  return ok;
}

function capture(hub: unknown, record: SentrySpanRecord, error: unknown): string | null {
  const h = hub as Dict;
  if (error !== undefined && error !== null && isCallable(hub, "captureException")) {
    safeCall(() => (h.captureException as (e: unknown) => unknown).call(hub, error));
    return "captureException";
  }
  if (isCallable(hub, "captureMessage")) {
    const reason = String(record.metadata[KEY_RECEIPT_REASON] ?? "unknown");
    const message = "Idemcore receipt not verified: " + reason;
    const level = error !== undefined && error !== null ? "error" : "warning";
    const ok =
      safeCall(() => {
        (h.captureMessage as (m: string, l: string) => unknown).call(hub, message, level);
        return true;
      }) === true;
    if (!ok) safeCall(() => (h.captureMessage as (m: string) => unknown).call(hub, message));
    return "captureMessage";
  }
  return null;
}

interface OpenedSpan {
  span: unknown;
  /** Finish the opened span (callback style resolves through the callback return). */
  finish: (() => void) | null;
  viaCallback: boolean;
}

/**
 * Open a GenAI span on a hub-like target. Supports the @sentry/node v8+ callback form
 * startSpan({ op, name, attributes }, (span) => ...), the form without a callback that returns a
 * span, and startInactiveSpan / startTransaction.
 */
async function openSpan(hub: unknown, record: SentrySpanRecord): Promise<OpenedSpan | null> {
  const h = hub as Dict;
  const options: Dict = {
    op: record.op,
    name: record.name,
    attributes: {
      [GEN_AI_SYSTEM_KEY]: GEN_AI_SYSTEM,
      [GEN_AI_OPERATION_KEY]: "chat",
      [GEN_AI_REQUEST_MODEL_KEY]: record.data[GEN_AI_REQUEST_MODEL_KEY],
    },
  };
  if (isCallable(hub, "startSpan")) {
    let resolveDone: () => void = () => {};
    const gate = new Promise<void>((resolve) => {
      resolveDone = resolve;
    });
    let spanRef: unknown = undefined;
    let called = false;
    let callbackError: unknown = undefined;
    const cb = (span: unknown): Promise<void> => {
      called = true;
      spanRef = span ?? null;
      return gate;
    };
    let returned: unknown;
    let threw = false;
    try {
      returned = (h.startSpan as (o: Dict, c: (s: unknown) => unknown) => unknown).call(hub, options, cb);
    } catch {
      threw = true;
    }
    if (!threw && called) {
      const pending = returned && typeof (returned as Promise<unknown>).then === "function" ? (returned as Promise<unknown>) : null;
      return {
        span: spanRef,
        viaCallback: true,
        finish: () => {
          resolveDone();
          if (pending) pending.catch(() => undefined);
        },
      };
    }
    // Form without a callback: startSpan(options) returns the span (or a promise of it).
    let direct: unknown = threw ? undefined : returned;
    if (!threw && !called && direct === undefined) {
      direct = undefined;
    }
    if (direct === undefined || direct === null) {
      try {
        direct = (h.startSpan as (o: Dict) => unknown).call(hub, options);
      } catch {
        direct = undefined;
      }
    }
    if (direct && typeof (direct as Promise<unknown>).then === "function") {
      direct = await safeAwait(() => direct as Promise<unknown>);
    }
    if (direct !== undefined && direct !== null) return { span: direct, viaCallback: false, finish: ender(direct) };
  }
  for (const name of ["startInactiveSpan", "startTransaction"]) {
    if (!isCallable(hub, name)) continue;
    let direct = safeCall(() => (h[name] as (o: Dict) => unknown).call(hub, options));
    if (direct && typeof (direct as Promise<unknown>).then === "function") {
      direct = await safeAwait(() => direct as Promise<unknown>);
    }
    if (direct !== undefined && direct !== null) return { span: direct, viaCallback: false, finish: ender(direct) };
  }
  return null;
}

function ender(span: unknown): (() => void) | null {
  if (isCallable(span, "end")) return () => void safeCall(() => ((span as Dict).end as () => unknown).call(span));
  if (isCallable(span, "finish")) return () => void safeCall(() => ((span as Dict).finish as () => unknown).call(span));
  return null;
}

export interface EmitOptions {
  /** Existing span to write to instead of opening a new one. */
  span?: unknown;
  spanName?: string;
  /** Error that ended the call. */
  error?: unknown;
  /** Call captureException / captureMessage when the call failed or the receipt is not verified. */
  captureErrors?: boolean;
}

/**
 * Write a span record to a duck-typed Sentry target or a plain Sentry span.
 *
 * A hub-like target (@sentry/node / @sentry/core module, a scope, or a FallbackSentryHub)
 * opens a GenAI span with startSpan({ op: "gen_ai.chat", ... }), receives span data, tags,
 * and status, a breadcrumb (category "gen_ai.idemcore"), and the "idemcore_receipt" context.
 * A plain span (setAttribute / setAttributes / setData / setTag / setStatus) receives the
 * record directly. When both a hub and a span are supplied, the span is written and the hub
 * receives the breadcrumb and context. NoOpSentryHub and null write nothing.
 */
export async function emitSpanRecord(
  target: unknown,
  record: SentrySpanRecord,
  options: EmitOptions = {},
): Promise<SentrySpanRecord> {
  const written: string[] = [];
  record.targetKind = classifyTarget(target);
  let span: unknown = options.span ?? null;
  if (record.targetKind === "noop" && span === null) {
    record.written = written;
    return record;
  }
  if (record.targetKind === "noop") target = null;
  let hub: unknown = target;
  if (span === null && target !== null && target !== undefined && isSpan(target) && !isHub(target)) {
    span = target;
    hub = null;
  }
  if (span === null && hub !== null && hub !== undefined && isHub(hub)) {
    const current = isCallable(hub, "getActiveSpan")
      ? "getActiveSpan"
      : isCallable(hub, "getCurrentSpan")
        ? "getCurrentSpan"
        : null;
    if (current && !isCallable(hub, "startSpan") && !isCallable(hub, "startInactiveSpan")) {
      span = safeCall(() => ((hub as Dict)[current] as () => unknown).call(hub)) ?? null;
    }
  }
  let opened: OpenedSpan | null = null;
  if (span === null && hub !== null && hub !== undefined) {
    opened = await openSpan(hub, record);
    if (opened) {
      written.push("startSpan");
      span = opened.span;
    }
  }
  try {
    if (span !== null && span !== undefined && applyToSpan(span, record)) {
      written.push("span_data");
      record.spanObject = span;
    }
  } finally {
    if (opened?.finish) opened.finish();
  }
  if (hub !== null && hub !== undefined) {
    if (writeBreadcrumb(hub, record)) written.push("addBreadcrumb");
    if (writeContext(hub, record)) written.push("setContext");
    if (writeTags(hub, record)) written.push("setTag");
    if (options.captureErrors && (options.error !== undefined && options.error !== null || !record.verified)) {
      const c = capture(hub, record, options.error);
      if (c) written.push(c);
    }
  }
  record.written = written;
  return record;
}

export interface RecordReceiptOptions extends BuildSpanRecordOptions, EmitOptions {
  /** Precomputed verification result; verified offline when omitted. */
  verification?: ReceiptVerificationResult;
  publicKey?: string | Uint8Array | KeyObject;
  expectedSha256?: string;
  /** Fail closed: write failure span data, breadcrumb, and context, then throw IdemcoreReceiptError. */
  strictReceipts?: boolean;
}

/**
 * Attach signed receipt metadata to a Sentry GenAI span, breadcrumb, and context.
 *
 * Verifies the receipt offline with Ed25519 and canonical SHA-256 (unless verification is
 * supplied), builds the redacted span record, and writes it to a duck-typed @sentry/node /
 * @sentry/core target, a plain Sentry-style span, or a FallbackSentryHub. The optional redacted
 * canonical receipt payload is attached as span data receipts/<sha256>.json.
 *
 * With strictReceipts: true, the failure span data, warning breadcrumb, and context are
 * written before IdemcoreReceiptError is thrown (fail-closed).
 */
export async function recordReceiptInSentry(
  target: unknown,
  receipt: IdemcoreReceipt | null | undefined,
  options: RecordReceiptOptions = {},
): Promise<SentrySpanRecord> {
  let verification = options.verification;
  const expected = options.expectedSha256 ?? options.receiptSha256 ?? null;
  const verify = options.verify ?? true;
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
  const record = buildSpanRecord(receipt, verification, { ...options, receiptSha256: expected, verify });
  await emitSpanRecord(target, record, options);
  if (options.strictReceipts && !verification.valid) {
    throw new IdemcoreReceiptError(
      "Idemcore receipt verification failed: " + verification.reason,
      verification,
      record,
    );
  }
  return record;
}
