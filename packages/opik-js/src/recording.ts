/**
 * Record Idemcore signed-receipt metadata, feedback scores, and redacted attachments in Comet Opik.
 */
import type { KeyObject } from "node:crypto";
import {
  FallbackOpikClient,
  FallbackOpikSpan,
  FallbackOpikTrace,
  isCallable,
  safeCall,
  type OpikAttachment,
} from "./opik.js";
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
export const DEFAULT_TRACE_NAME = "idemcore.chat";
export const DEFAULT_SPAN_NAME = "idemcore.chat";
export const DEFAULT_SPAN_TYPE = "llm";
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
  /(bearer\s+\S+|\b(?:ick|ictk|idsa|idt|idc_live|wandb|braintrust|langsmith|lsv2)_[A-Za-z0-9_-]{12,}\b|\bsk-[A-Za-z0-9_-]{12,}\b)/gi;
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

function sortKeysDeep(value: unknown): unknown {
  if (Array.isArray(value)) return value.map((v) => sortKeysDeep(v));
  if (isRecord(value)) {
    const out: Record<string, unknown> = {};
    for (const k of Object.keys(value).sort()) out[k] = sortKeysDeep(value[k]);
    return out;
  }
  return value;
}

/**
 * Return the redacted canonical receipt content for the optional Opik attachment.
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

/** Build the Idemcore receipt metadata written to Opik trace or span metadata `extra.metadata`. */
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


export type OpikTargetKind = "client" | "trace" | "span" | "dict" | null;

/** Outcome of recording an Idemcore receipt in Comet Opik. */
export interface OpikRecordResult {
  verification: ReceiptVerificationResult;
  metadata: Record<string, unknown>;
  scoreValue: number | null;
  feedbackReason: string | null;
  traceId: string | null;
  spanId: string | null;
  target: unknown;
  targetKind: OpikTargetKind;
  inputs: Record<string, unknown>;
  outputs: Record<string, unknown>;
  attachmentPath: string | null;
  /** Redacted canonical receipt JSON text of the attachment, when requested. */
  attachmentText: string | null;
  recorded: boolean;
  feedbackRecorded: boolean;
  attachmentWritten: boolean;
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
  inputs?: unknown;
  outputs?: unknown;
  model?: string | null;
  responseId?: string | null;
  /** Name of a new trace created on a client target (default "idemcore.chat"). */
  traceName?: string;
  /** Name of a new span (default "idemcore.chat"). */
  spanName?: string;
  /** Type of a new span (default "llm"). */
  spanType?: string;
  /** Create an llm span under a client or trace target (default true). */
  createSpan?: boolean;
  projectName?: string | null;
  /** Record the idemcore_receipt_verified feedback score (default true). */
  recordFeedback?: boolean;
  /** Attach the redacted canonical receipt as receipts/<sha256>.json (default false). */
  attachReceipt?: boolean;
  /** End created traces and spans after recording (default true). */
  endObservation?: boolean;
  extraMetadata?: Record<string, unknown>;
  /** Opik client used to log feedback scores when the observation itself cannot. */
  client?: unknown;
  /** Fail closed: record the failed metadata and 0.0 feedback score, then throw IdemcoreReceiptRecordError. */
  strictReceipts?: boolean;
}

/** Raised by recordReceiptInOpik with strictReceipts: true when verification fails. */
export class IdemcoreReceiptRecordError extends Error {
  readonly verification: ReceiptVerificationResult;
  readonly record: OpikRecordResult | null;
  constructor(message: string, verification: ReceiptVerificationResult, record: OpikRecordResult | null = null) {
    super(message);
    this.name = "IdemcoreReceiptRecordError";
    this.verification = verification;
    this.record = record;
  }
}

function asMappingInputs(value: unknown): Record<string, unknown> {
  if (value === undefined || value === null) return {};
  if (isRecord(value)) return { ...value };
  if (Array.isArray(value)) return { messages: [...value] };
  return { input: value };
}

function asMappingOutputs(value: unknown): Record<string, unknown> {
  if (value === undefined || value === null) return {};
  if (isRecord(value)) return { ...value };
  return { output: value };
}

function prop(obj: unknown, name: string): unknown {
  if (obj === null || obj === undefined || (typeof obj !== "object" && typeof obj !== "function")) return undefined;
  try {
    return (obj as Record<string, unknown>)[name];
  } catch {
    return undefined;
  }
}

/** Trace id of a span, looking through the SDK data container when needed. */
function traceIdOf(obj: unknown): unknown {
  const direct = prop(obj, "traceId") ?? prop(obj, "trace_id");
  if (direct !== undefined && direct !== null) return direct;
  const data = prop(obj, "data");
  if (isRecord(data)) {
    const v = data.traceId ?? data.trace_id;
    if (v !== undefined && v !== null) return v;
  }
  return undefined;
}

function obsId(obj: unknown): string | null {
  let id = prop(obj, "id");
  if (id === undefined || id === null) {
    const data = prop(obj, "data");
    if (isRecord(data)) id = data.id;
  }
  return id !== undefined && id !== null ? String(id) : null;
}

/** Classify a duck-typed Opik target as client, span, trace, dict, or null. */
export function classifyTarget(target: unknown): OpikTargetKind {
  if (target === null || target === undefined || typeof target !== "object") return null;
  if (target instanceof FallbackOpikClient) return "client";
  if (target instanceof FallbackOpikSpan) return "span";
  if (target instanceof FallbackOpikTrace) return "trace";
  if (isCallable(target, "trace")) return "client";
  if (traceIdOf(target) !== undefined) return "span";
  if (
    isCallable(target, "span") ||
    isCallable(target, "score") ||
    isCallable(target, "update") ||
    isCallable(target, "logFeedbackScore") ||
    isCallable(target, "log_feedback_score") ||
    isRecord(prop(target, "metadata")) ||
    isRecord(prop(target, "data"))
  ) {
    return "trace";
  }
  if (isRecord(target) && !Array.isArray(target)) return "dict";
  return null;
}

function attachmentObject(path: string, text: string): OpikAttachment {
  return { file_name: path, content_type: ATTACHMENT_CONTENT_TYPE, data: text };
}

/** Store an attachment on a fallback object or a duck-typed object that keeps an attachments container. */
function storeAttachmentLocally(obs: unknown, path: string, text: string): boolean {
  if (obs === null || obs === undefined || typeof obs !== "object") return false;
  if (isCallable(obs, "addAttachments")) {
    const [ok] = safeCall(obs, "addAttachments", [attachmentObject(path, text)]);
    if (ok) return true;
  }
  const current = prop(obs, "attachments");
  try {
    if (isRecord(current)) {
      current[path] = { content_type: ATTACHMENT_CONTENT_TYPE, data: text };
      return true;
    }
    if (Array.isArray(current)) {
      current.push(attachmentObject(path, text));
      return true;
    }
  } catch {
    return false;
  }
  return false;
}

/** Metadata of an observation, looking through the SDK data container when needed. */
function metadataContainer(obs: Record<string, unknown>): Record<string, unknown> | null {
  if (isRecord(obs.metadata)) return obs.metadata;
  if (isRecord(obs.data) && isRecord(obs.data.metadata)) return obs.data.metadata;
  return null;
}

function setMetadata(obs: unknown, metadata: Record<string, unknown>, output: Record<string, unknown> | null): boolean {
  if (obs === null || obs === undefined || typeof obs !== "object") return false;
  const o = obs as Record<string, unknown>;
  // Merge with existing metadata so earlier keys are kept.
  const existing = metadataContainer(o);
  const merged = { ...(existing ?? {}), ...metadata };
  const update: Record<string, unknown> = { metadata: merged };
  if (output && Object.keys(output).length) update.output = { ...output };
  if (isCallable(obs, "update")) {
    const [ok] = safeCall(obs, "update", update);
    if (ok) return true;
  }
  try {
    if (isRecord(o.metadata)) Object.assign(o.metadata, metadata);
    else if (isRecord(o.data) && isRecord(o.data.metadata)) Object.assign(o.data.metadata, metadata);
    else if (isRecord(o.data)) o.data.metadata = { ...metadata };
    else o.metadata = { ...metadata };
    if (output && Object.keys(output).length) {
      if (isRecord(o.output)) Object.assign(o.output, output);
      else if (isRecord(o.data)) o.data.output = { ...output };
      else o.output = { ...output };
    }
    return true;
  } catch {
    return false;
  }
}

function endObservation(obs: unknown, output: Record<string, unknown> | null): void {
  if (output && Object.keys(output).length) {
    const [ok] = safeCall(obs, "end", { output: { ...output } });
    if (ok) return;
  }
  safeCall(obs, "end");
}

/** Log a feedback score on an observation using score(), logFeedbackScore(), or log_feedback_score(). */
function feedbackOnObservation(obs: unknown, score: number, reason: string | null): boolean {
  if (obs === null || obs === undefined) return false;
  const obj: Record<string, unknown> = { name: SCORE_RECEIPT_VERIFIED, value: score };
  if (reason !== null) obj.reason = reason;
  if (isCallable(obs, "score")) {
    const [ok] = safeCall(obs, "score", { ...obj });
    if (ok) return true;
  }
  for (const name of ["logFeedbackScore", "log_feedback_score"]) {
    if (!isCallable(obs, name)) continue;
    let [ok] = safeCall(obs, name, SCORE_RECEIPT_VERIFIED, score, null, reason);
    if (ok) return true;
    [ok] = safeCall(obs, name, { ...obj });
    if (ok) return true;
  }
  return false;
}

function feedbackViaClient(client: unknown, kind: "trace" | "span", id: string | null, score: number, reason: string | null): boolean {
  if (client === null || client === undefined || id === null) return false;
  const entry: Record<string, unknown> = { id, name: SCORE_RECEIPT_VERIFIED, value: score };
  if (reason !== null) entry.reason = reason;
  const names =
    kind === "span"
      ? ["logSpansFeedbackScores", "log_spans_feedback_scores"]
      : ["logTracesFeedbackScores", "log_traces_feedback_scores"];
  for (const name of names) {
    const [ok] = safeCall(client, name, [{ ...entry }]);
    if (ok) return true;
  }
  return false;
}

interface RecordCtx {
  metadata: Record<string, unknown>;
  output: Record<string, unknown> | null;
  attachmentPath: string | null;
  attachmentText: string | null;
  end: boolean;
  scoreValue: number | null;
  reason: string | null;
  client: unknown;
  result: OpikRecordResult;
}

function recordOnObservation(obs: unknown, kind: "trace" | "span", ctx: RecordCtx): void {
  ctx.result.recorded = setMetadata(obs, ctx.metadata, ctx.output);
  if (ctx.attachmentPath !== null && ctx.attachmentText !== null) {
    ctx.result.attachmentWritten = storeAttachmentLocally(obs, ctx.attachmentPath, ctx.attachmentText);
  }
  if (ctx.end) endObservation(obs, ctx.output);
  if (ctx.scoreValue !== null) {
    let ok = feedbackOnObservation(obs, ctx.scoreValue, ctx.reason);
    if (!ok) ok = feedbackViaClient(ctx.client, kind, obsId(obs), ctx.scoreValue, ctx.reason);
    ctx.result.feedbackRecorded = ok;
  }
}

function createSpan(
  owner: unknown,
  kwargs: Record<string, unknown>,
  wantAttachment: boolean,
): { span: unknown; attached: boolean } {
  let [ok, span] = safeCall(owner, "span", { ...kwargs });
  let attached = ok && wantAttachment && kwargs.attachments !== undefined;
  if (!ok && wantAttachment) {
    const { attachments: _a, ...rest } = kwargs;
    void _a;
    [ok, span] = safeCall(owner, "span", rest);
    attached = false;
  }
  if (!ok) {
    const minimal: Record<string, unknown> = {};
    for (const k of ["name", "metadata", "type"]) if (kwargs[k] !== undefined) minimal[k] = kwargs[k];
    [ok, span] = safeCall(owner, "span", minimal);
    attached = false;
  }
  return { span: ok ? span : null, attached };
}

/**
 * Record Idemcore receipt metadata and the verification feedback score in Comet Opik.
 *
 * target may be a Comet Opik JS client (or any duck-typed object with trace()), an Opik
 * trace (object with span()), an Opik span (object with traceId), a FallbackOpikClient,
 * FallbackOpikTrace, FallbackOpikSpan, a plain object, or null.
 *
 * With a client, a new trace is created; when createSpan is true an llm span is created
 * under it and receives the receipt metadata, otherwise the trace does. With a trace, a
 * child span is created (when createSpan is true) or the trace metadata is updated. With a
 * span, the span metadata is updated.
 *
 * Records metadata idemcore.receipt.present, idemcore.receipt.sha256,
 * idemcore.receipt.verified, idemcore.receipt.key_id (and idemcore.receipt.reason on
 * failure), and feedback score idemcore_receipt_verified (1.0 when verified, 0.0 when
 * missing, malformed, or tampered). When attachReceipt is true, the redacted canonical
 * receipt is attached as receipts/<sha256>.json on objects that keep attachments (the
 * in-memory fallback objects and duck-typed objects with an attachments container).
 *
 * API keys, authorization values, raw signatures, embedded public keys, and internal
 * compute fields are never written.
 */
export function recordReceiptInOpik(
  target: unknown,
  receipt: unknown,
  options: RecordReceiptOptions = {},
): OpikRecordResult {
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
  const metadata = receiptMetadata(receipt, verification, { receiptSha256: options.receiptSha256, verify });
  if (options.model !== undefined && options.model !== null) metadata["idemcore.model"] = clean(String(options.model));
  if (options.responseId !== undefined && options.responseId !== null) {
    metadata["idemcore.response_id"] = clean(String(options.responseId));
  }
  if (options.extraMetadata) {
    const extra = sanitizeMetadata(options.extraMetadata, { dropSignature: true, secrets });
    if (isRecord(extra)) {
      for (const [k, v] of Object.entries(extra)) {
        if (!(RECEIPT_METADATA_KEYS as readonly string[]).includes(k)) metadata[k] = v;
      }
    }
  }

  const scoreValue: number | null =
    (options.recordFeedback ?? true) && verify ? (verification.valid ? 1.0 : 0.0) : null;
  const feedbackReason: string | null =
    scoreValue === 0.0 ? clean("Idemcore receipt not verified: " + verification.reason) : null;

  const sopts: SanitizeOptions = { dropSignature: true, secrets };
  const inputs = asMappingInputs(options.inputs !== undefined ? sanitizeMetadata(options.inputs, sopts) : undefined);
  const outputs = asMappingOutputs(options.outputs !== undefined ? sanitizeMetadata(options.outputs, sopts) : undefined);

  let attachmentPath: string | null = null;
  let attachmentText: string | null = null;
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
    if (attachmentPath !== null) attachmentText = JSON.stringify(sortKeysDeep(artifactReceipt(receipt)));
    else attachmentPath = null;
  }
  const wantAttachment = attachmentPath !== null && attachmentText !== null;

  const kind = classifyTarget(target);
  const result: OpikRecordResult = {
    verification,
    metadata,
    scoreValue,
    feedbackReason,
    traceId: null,
    spanId: null,
    target,
    targetKind: kind,
    inputs,
    outputs,
    attachmentPath,
    attachmentText,
    recorded: false,
    feedbackRecorded: false,
    attachmentWritten: false,
    valid: Boolean(verification.valid),
    reason: verification.reason,
    receiptSha256: verification.receiptSha256,
    keyId: verification.keyId,
  };

  const createChild = options.createSpan ?? true;
  const endFlag = options.endObservation ?? true;
  const spanName = options.spanName ?? DEFAULT_SPAN_NAME;
  const traceName = options.traceName ?? DEFAULT_TRACE_NAME;
  const spanType = options.spanType ?? DEFAULT_SPAN_TYPE;
  const ctx: RecordCtx = {
    metadata,
    output: Object.keys(outputs).length ? outputs : null,
    attachmentPath,
    attachmentText,
    end: endFlag,
    scoreValue,
    reason: feedbackReason,
    client: options.client ?? null,
    result,
  };

  const spanKwargs = (): Record<string, unknown> => {
    const k: Record<string, unknown> = { name: spanName, type: spanType, metadata: { ...metadata } };
    if (Object.keys(inputs).length) k.input = { ...inputs };
    if (Object.keys(outputs).length) k.output = { ...outputs };
    if (wantAttachment) k.attachments = [attachmentObject(attachmentPath as string, attachmentText as string)];
    if (options.model !== undefined && options.model !== null) k.model = clean(String(options.model));
    return k;
  };

  if (kind === "client") {
    const traceKwargs: Record<string, unknown> = { name: traceName };
    if (Object.keys(inputs).length) traceKwargs.input = { ...inputs };
    if (!createChild) {
      traceKwargs.metadata = { ...metadata };
      if (Object.keys(outputs).length) traceKwargs.output = { ...outputs };
      if (wantAttachment) traceKwargs.attachments = [attachmentObject(attachmentPath as string, attachmentText as string)];
    }
    if (options.projectName !== undefined && options.projectName !== null) traceKwargs.projectName = options.projectName;
    let [ok, trace] = safeCall(target, "trace", traceKwargs);
    if (!ok && !createChild && wantAttachment) {
      const { attachments: _a, ...rest } = traceKwargs;
      void _a;
      [ok, trace] = safeCall(target, "trace", rest);
    }
    if (!ok) [ok, trace] = safeCall(target, "trace", { name: traceName });
    if (!ok || trace === null || trace === undefined) return finishStrict(result, options, verify);
    result.traceId = obsId(trace);
    result.recorded = true;
    if (createChild) {
      const { span, attached } = createSpan(trace, spanKwargs(), wantAttachment);
      if (span !== null && span !== undefined) {
        result.spanId = obsId(span);
        result.attachmentWritten =
          attached || (wantAttachment && storeAttachmentLocally(span, attachmentPath as string, attachmentText as string));
        if (endFlag) endObservation(span, ctx.output);
        if (scoreValue !== null) {
          let okFb = feedbackOnObservation(span, scoreValue, feedbackReason);
          if (!okFb) okFb = feedbackViaClient(target, "span", result.spanId, scoreValue, feedbackReason);
          result.feedbackRecorded = okFb;
        }
      } else {
        recordOnObservation(trace, "trace", { ...ctx, end: false, client: target });
      }
    } else {
      result.attachmentWritten =
        wantAttachment &&
        (traceKwargs.attachments !== undefined ||
          storeAttachmentLocally(trace, attachmentPath as string, attachmentText as string));
      if (scoreValue !== null) {
        let okFb = feedbackOnObservation(trace, scoreValue, feedbackReason);
        if (!okFb) okFb = feedbackViaClient(target, "trace", result.traceId, scoreValue, feedbackReason);
        result.feedbackRecorded = okFb;
      }
    }
    if (endFlag) endObservation(trace, createChild ? null : ctx.output);
    return finishStrict(result, options, verify);
  }

  if (kind === "trace") {
    result.traceId = obsId(target);
    let span: unknown = null;
    let attached = false;
    if (createChild) {
      const created = createSpan(target, spanKwargs(), wantAttachment);
      span = created.span;
      attached = created.attached;
    }
    if (span !== null && span !== undefined) {
      result.spanId = obsId(span);
      result.recorded = true;
      result.attachmentWritten =
        attached || (wantAttachment && storeAttachmentLocally(span, attachmentPath as string, attachmentText as string));
      if (endFlag) endObservation(span, ctx.output);
      if (scoreValue !== null) {
        let okFb = feedbackOnObservation(span, scoreValue, feedbackReason);
        if (!okFb) okFb = feedbackViaClient(options.client ?? null, "span", result.spanId, scoreValue, feedbackReason);
        result.feedbackRecorded = okFb;
      }
      return finishStrict(result, options, verify);
    }
    recordOnObservation(target, "trace", { ...ctx, client: options.client ?? null });
    return finishStrict(result, options, verify);
  }

  if (kind === "span") {
    result.spanId = obsId(target);
    const tid = traceIdOf(target);
    result.traceId = tid !== undefined && tid !== null ? String(tid) : null;
    recordOnObservation(target, "span", ctx);
    return finishStrict(result, options, verify);
  }

  if (kind === "dict") {
    const d = target as Record<string, unknown>;
    const rows = Array.isArray(d.traces) ? (d.traces as unknown[]) : [];
    const row: Record<string, unknown> = { input: { ...inputs }, output: { ...outputs }, metadata: { ...metadata } };
    if (wantAttachment) {
      row.attachments = { [attachmentPath as string]: attachmentText };
      result.attachmentWritten = true;
    }
    rows.push(row);
    d.traces = rows;
    result.recorded = true;
    if (scoreValue !== null) {
      const fb = Array.isArray(d.feedback_scores) ? (d.feedback_scores as unknown[]) : [];
      const entry: Record<string, unknown> = { name: SCORE_RECEIPT_VERIFIED, value: scoreValue };
      if (feedbackReason !== null) entry.reason = feedbackReason;
      fb.push(entry);
      d.feedback_scores = fb;
      result.feedbackRecorded = true;
    }
    return finishStrict(result, options, verify);
  }

  return finishStrict(result, options, verify);
}

function finishStrict(result: OpikRecordResult, options: RecordReceiptOptions, verify: boolean): OpikRecordResult {
  if (options.strictReceipts && verify && !result.verification.valid) {
    throw new IdemcoreReceiptRecordError(
      "Idemcore receipt verification failed: " + result.verification.reason,
      result.verification,
      result,
    );
  }
  return result;
}

export { FallbackOpikClient, FallbackOpikSpan, FallbackOpikTrace };
