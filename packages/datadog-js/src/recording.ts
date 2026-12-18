/**
 * Attach Idemcore signed-receipt metadata, tags, metrics, and the verification evaluation
 * to Datadog LLM Observability spans.
 */
import type { KeyObject } from "node:crypto";
import {
  MODEL_PROVIDER,
  DEFAULT_SPAN_NAME,
  FallbackDatadogLLMObs,
  FallbackLLMSpan,
  classifyTarget,
  isCallable,
  plain,
  type DatadogTargetKind,
  type Dict,
  type LLMEvaluation,
} from "./datadog.js";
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
  /(api[_-]?key|authorization|auth[_-]?token|secret|password|passwd|private[_-]?key|bearer|credential|access[_-]?token|token|compute|internal|hardware|device|backend[_-]?id|node[_-]?id|host[_-]?id)/i;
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
  readonly spanRecord: DatadogSpanRecord | null;
  constructor(message: string, verification: ReceiptVerificationResult, spanRecord: DatadogSpanRecord | null = null) {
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

/** Build the Idemcore receipt fields written to Datadog LLM span metadata. */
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
  model?: string | null;
  inputData?: unknown;
  outputData?: unknown;
  /** Replace prompt and output content with `[redacted]` while keeping receipt proofs (default false). */
  privacyMode?: boolean;
  /** Attach the redacted canonical receipt payload as metadata `receipts/<sha256>.json` (default false). */
  attachReceipt?: boolean;
  /** Extra span metadata (sanitized). */
  metadata?: Dict;
  /** Extra span tags (sanitized). */
  tags?: Dict;
  /** Configured API keys to scrub from recorded data. */
  secrets?: Iterable<string>;
  verify?: boolean;
  spanName?: string;
  mlApp?: string | null;
}

/** Redacted LLM span record built for a Datadog target. */
export interface DatadogSpanRecord {
  spanName: string;
  mlApp: string | null;
  modelName: string;
  modelProvider: string;
  inputData: unknown;
  outputData: unknown;
  metadata: Dict;
  tags: Record<string, string>;
  metrics: Record<string, number>;
  evaluation: LLMEvaluation;
  verified: boolean;
  privacyMode: boolean;
  verification: ReceiptVerificationResult;
  written: string[];
  spanContext: { spanId: string; traceId: string } | null;
  targetKind: DatadogTargetKind;
}

function tagValue(value: unknown): string {
  if (typeof value === "boolean") return value ? "true" : "false";
  return String(value);
}

/**
 * Build the redacted LLM span record (input/output, metadata, tags, metrics, evaluation).
 *
 * Metadata carries `idemcore.receipt.present`, `.sha256`, `.verified`, `.key_id`,
 * `idemcore.receipt.id` / `receipt_id`, `chain_digest` (when the receipt has one),
 * `model`, `verified`, and `idemcore.receipt.reason` on failure. Tags mirror the metadata
 * as strings, metrics carry `idemcore_receipt_verified` (1 / 0), and the evaluation is
 * `{ label: "idemcore_receipt_verified", metricType: "score", value: 1 or 0 }`.
 * With `privacyMode: true`, input and output content is replaced by `[redacted]`.
 */
export function buildSpanRecord(
  receipt: IdemcoreReceipt | null | undefined,
  verification: ReceiptVerificationResult,
  options: BuildSpanRecordOptions = {},
): DatadogSpanRecord {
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
  spanMeta[KEY_PROVIDER] = MODEL_PROVIDER;
  const score = verified ? 1 : 0;
  spanMeta[SCORE_RECEIPT_VERIFIED] = score;

  if (options.attachReceipt && present) {
    const digest = typeof meta[KEY_RECEIPT_SHA256] === "string" && meta[KEY_RECEIPT_SHA256]
      ? (meta[KEY_RECEIPT_SHA256] as string)
      : computeReceiptSha256(receipt as IdemcoreReceipt);
    const path = canonicalPayloadPath(digest);
    if (path) spanMeta[path] = payloadReceipt(receipt as IdemcoreReceipt);
  }

  const cleaned = sanitizeMetadata(spanMeta, { dropSignature: true, secrets: scrubAll });
  const cleanedMeta: Dict = isRecord(cleaned) ? cleaned : {};

  const tags: Record<string, string> = {};
  if (options.tags) {
    const t = sanitizeMetadata(plain({ ...options.tags }), { secrets: scrubAll });
    if (isRecord(t)) for (const [k, v] of Object.entries(t)) tags[k] = tagValue(v);
  }
  for (const [k, v] of Object.entries(cleanedMeta)) {
    if (k.startsWith(PAYLOAD_DIR + "/") || (typeof v === "object" && v !== null)) continue;
    tags[k] = tagValue(v);
  }

  const privacy = Boolean(options.privacyMode);
  let inputData: unknown = null;
  let outputData: unknown = null;
  if (options.inputData !== undefined && options.inputData !== null) {
    inputData = privacy ? REDACTED : sanitizeMetadata(plain(options.inputData), { dropSignature: false, secrets: scrubAll });
  }
  if (options.outputData !== undefined && options.outputData !== null) {
    outputData = privacy ? REDACTED : sanitizeMetadata(plain(options.outputData), { dropSignature: false, secrets: scrubAll });
  }

  const evalTags: Record<string, string> = {};
  for (const k of [KEY_RECEIPT_SHA256, KEY_MODEL]) {
    const v = cleanedMeta[k];
    if (v !== undefined && v !== null && v !== "") evalTags[k] = tagValue(v);
  }

  return {
    spanName: options.spanName ?? DEFAULT_SPAN_NAME,
    mlApp: options.mlApp ?? null,
    modelName: String(cleanedMeta[KEY_MODEL] ?? ""),
    modelProvider: MODEL_PROVIDER,
    inputData,
    outputData,
    metadata: cleanedMeta,
    tags,
    metrics: { [SCORE_RECEIPT_VERIFIED]: score },
    evaluation: { label: SCORE_RECEIPT_VERIFIED, metricType: "score", value: score, tags: evalTags },
    verified,
    privacyMode: privacy,
    verification,
    written: [],
    spanContext: null,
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

function isSpan(target: unknown): boolean {
  return isCallable(target, "setTag") || isCallable(target, "addTags") || isCallable(target, "setTags");
}

function isLLMObs(target: unknown): boolean {
  return (isCallable(target, "trace") || isCallable(target, "llm")) && isCallable(target, "annotate");
}

function annotation(record: DatadogSpanRecord): Dict {
  const data: Dict = {
    metadata: { ...record.metadata },
    tags: { ...record.tags },
    metrics: { ...record.metrics },
  };
  if (record.inputData !== null && record.inputData !== undefined) data.inputData = record.inputData;
  if (record.outputData !== null && record.outputData !== undefined) data.outputData = record.outputData;
  return data;
}

async function annotate(llmobs: Dict, span: unknown, record: DatadogSpanRecord): Promise<string[]> {
  const written: string[] = [];
  const data = annotation(record);
  let ok = false;
  if (span !== null && span !== undefined) {
    ok = (await safeAwait(async () => {
      await (llmobs.annotate as (s: unknown, d: Dict) => unknown)(span, data);
      return true;
    })) === true;
    if (!ok) {
      // Some wrappers accept a single object with a span field.
      ok = (await safeAwait(async () => {
        await (llmobs.annotate as (d: Dict) => unknown)({ span, ...data });
        return true;
      })) === true;
    }
  } else {
    ok = (await safeAwait(async () => {
      await (llmobs.annotate as (d: Dict) => unknown)(data);
      return true;
    })) === true;
  }
  if (ok) written.push("annotate");
  if (isCallable(llmobs, "submitEvaluation")) {
    const ev = record.evaluation;
    const payload = { label: ev.label, metricType: ev.metricType, value: ev.value, tags: { ...(ev.tags ?? {}) } };
    let ctx: unknown = span ?? null;
    if (isCallable(llmobs, "exportSpan") && span !== null && span !== undefined) {
      const exported = await safeAwait(() => (llmobs.exportSpan as (s: unknown) => unknown)(span));
      if (exported !== undefined && exported !== null) ctx = exported;
    }
    let submitted = (await safeAwait(async () => {
      await (llmobs.submitEvaluation as (c: unknown, e: unknown) => unknown)(ctx, payload);
      return true;
    })) === true;
    if (!submitted) {
      // Python-style keyword form: submit_evaluation(span=..., label=..., metric_type=..., value=...).
      submitted = (await safeAwait(async () => {
        await (llmobs.submitEvaluation as (e: unknown) => unknown)({
          span: span ?? null,
          spanContext: ctx,
          label: ev.label,
          metric_type: ev.metricType,
          metricType: ev.metricType,
          value: ev.value,
          tags: payload.tags,
        });
        return true;
      })) === true;
    }
    if (submitted) written.push("submit_evaluation");
  }
  return written;
}

function spanTags(record: DatadogSpanRecord): Dict {
  const tags: Dict = {};
  for (const [k, v] of Object.entries(record.tags)) tags[k === KEY_MODEL ? "idemcore.model" : k] = v;
  tags[SCORE_RECEIPT_VERIFIED] = String(record.metrics[SCORE_RECEIPT_VERIFIED] ?? 0);
  if (record.privacyMode) {
    tags["idemcore.input"] = REDACTED;
    tags["idemcore.output"] = REDACTED;
  } else {
    if (record.inputData !== null && record.inputData !== undefined) tags["idemcore.input"] = JSON.stringify(record.inputData);
    if (record.outputData !== null && record.outputData !== undefined) tags["idemcore.output"] = JSON.stringify(record.outputData);
  }
  for (const [k, v] of Object.entries(record.metadata)) {
    if (k.startsWith(PAYLOAD_DIR + "/")) tags[k] = JSON.stringify(v);
  }
  return tags;
}

/** Write the record to a plain dd-trace-style span via addTags / setTags / setTag. */
function applyToSpan(span: unknown, record: DatadogSpanRecord): boolean {
  if (!isRecord(span) && typeof span !== "function") return false;
  const tags = spanTags(record);
  const s = span as Dict;
  for (const method of ["addTags", "setTags"]) {
    if (typeof s[method] === "function") {
      const r = safeCall(() => {
        (s[method] as (t: Dict) => unknown).call(span, tags);
        return true;
      });
      if (r) {
        if (record.verified === false && typeof s.setTag === "function" && record.metadata[KEY_RECEIPT_REASON]) {
          safeCall(() => (s.setTag as (k: string, v: unknown) => unknown).call(span, "error", false));
        }
        return true;
      }
    }
  }
  if (typeof s.setTag === "function") {
    let any = false;
    for (const [k, v] of Object.entries(tags)) {
      const r = safeCall(() => {
        (s.setTag as (k: string, v: unknown) => unknown).call(span, k, v);
        return true;
      });
      if (r) any = true;
    }
    return any;
  }
  return false;
}

function spanContextOf(value: unknown): { spanId: string; traceId: string } | null {
  if (!isRecord(value)) return null;
  const spanId = value.spanId ?? (typeof value.toSpanId === "function" ? safeCall(() => (value.toSpanId as () => unknown)()) : undefined);
  const traceId = value.traceId ?? (typeof value.toTraceId === "function" ? safeCall(() => (value.toTraceId as () => unknown)()) : undefined);
  if (spanId === undefined || spanId === null) return null;
  return { spanId: String(spanId), traceId: traceId === undefined || traceId === null ? "" : String(traceId) };
}

export interface EmitOptions {
  /** Existing span to annotate instead of opening a new one. */
  span?: unknown;
  spanName?: string;
  mlApp?: string | null;
  /** Error that ended the call, forwarded to the span when supported. */
  error?: unknown;
}

/**
 * Write a span record to a duck-typed LLMObs target or a plain span.
 *
 * When the target exposes `trace(options, fn)` and `annotate(span, data)`, a new LLM span is
 * opened with `modelProvider: "idemcore"` unless an existing span is supplied; the span is
 * annotated, evaluated with `submitEvaluation`, and exported with `exportSpan` when available.
 * A plain span (`setTag` / `addTags`) receives the record as tags.
 * {@link NoOpDatadogLLMObs} and null write nothing.
 */
export async function emitSpanRecord(
  target: unknown,
  record: DatadogSpanRecord,
  options: EmitOptions = {},
): Promise<DatadogSpanRecord> {
  const written: string[] = [];
  record.targetKind = classifyTarget(target);
  let span = options.span ?? null;
  if (record.targetKind === "noop") {
    record.written = written;
    return record;
  }
  if (span === null && isSpan(target) && !isLLMObs(target)) {
    span = target ?? null;
    target = null;
  }
  if (target !== null && target !== undefined && isLLMObs(target)) {
    const llmobs = target as Dict;
    if (span !== null) {
      written.push(...(await annotate(llmobs, span, record)));
      if (isSpan(span)) {
        applyToSpan(span, record);
        written.push("span_tags");
      }
    } else if (isCallable(llmobs, "trace")) {
      const opts: Dict = {
        kind: "llm",
        name: options.spanName ?? record.spanName ?? DEFAULT_SPAN_NAME,
        modelName: record.modelName,
        modelProvider: MODEL_PROVIDER,
      };
      const mlApp = options.mlApp ?? record.mlApp;
      if (mlApp) opts.mlApp = mlApp;
      let opened = false;
      let spanRef: unknown = null;
      const run = async (s: unknown): Promise<void> => {
        opened = true;
        spanRef = s ?? null;
        written.push(...(await annotate(llmobs, spanRef, record)));
        if (isSpan(spanRef)) applyToSpan(spanRef, record);
        if (isCallable(llmobs, "exportSpan") && spanRef !== null) {
          const ctx = spanContextOf(await safeAwait(() => (llmobs.exportSpan as (s: unknown) => unknown)(spanRef)));
          if (ctx) record.spanContext = ctx;
        } else if (spanRef instanceof FallbackLLMSpan) {
          record.spanContext = { spanId: spanRef.spanId, traceId: spanRef.traceId };
        }
      };
      let result = await safeAwait(() => (llmobs.trace as (o: Dict, f: (s: unknown) => unknown) => unknown)(opts, run));
      if (!opened && result === undefined) {
        const { mlApp: _drop, ...rest } = opts;
        result = await safeAwait(() => (llmobs.trace as (o: Dict, f: (s: unknown) => unknown) => unknown)(rest, run));
      }
      if (result && typeof (result as Promise<unknown>).then === "function") await safeAwait(() => result as Promise<unknown>);
      if (opened) written.unshift("trace");
    } else if (isCallable(llmobs, "llm")) {
      // Python ddtrace-style LLMObs.llm(...) context manager is not used by Node.js dd-trace.
      written.push(...(await annotate(llmobs, null, record)));
    }
  } else if (span !== null) {
    if (applyToSpan(span, record)) written.push("span_tags");
  } else if (target !== null && target !== undefined && isCallable(target, "annotate")) {
    written.push(...(await annotate(target as Dict, null, record)));
  } else if (target instanceof FallbackDatadogLLMObs) {
    // unreachable: fallback is llmobs
  }
  record.written = written;
  return record;
}

export interface RecordReceiptOptions extends BuildSpanRecordOptions, EmitOptions {
  /** Precomputed verification result; verified offline when omitted. */
  verification?: ReceiptVerificationResult;
  publicKey?: string | Uint8Array | KeyObject;
  expectedSha256?: string;
  /** Verify the receipt offline (default true). */
  verify?: boolean;
  /** Fail closed: write failure metadata and the 0 evaluation, then throw IdemcoreReceiptError. */
  strictReceipts?: boolean;
}

/**
 * Attach signed receipt metadata and the verification evaluation to a Datadog LLM span.
 *
 * Verifies the receipt offline with Ed25519 and canonical SHA-256 (unless `verification` is
 * supplied), builds the redacted span record, and writes it to a duck-typed `dd-trace` LLMObs
 * target (`trace` / `annotate` / `submitEvaluation` / `exportSpan`), a plain `dd-trace`-style
 * span, or a {@link FallbackDatadogLLMObs}. The optional redacted canonical receipt payload is
 * attached as metadata `receipts/<sha256>.json`.
 *
 * With `strictReceipts: true`, the failure metadata and the 0 evaluation are written before
 * {@link IdemcoreReceiptError} is thrown (fail-closed).
 */
export async function recordReceiptInDatadog(
  target: unknown,
  receipt: IdemcoreReceipt | null | undefined,
  options: RecordReceiptOptions = {},
): Promise<DatadogSpanRecord> {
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
