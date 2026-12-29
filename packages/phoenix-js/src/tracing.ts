/**
 * OpenInference LLM span attributes, Idemcore receipt attributes, evaluation
 * annotations, and redacted receipt payload events for Arize Phoenix.
 * Attribute names match the Python counterpart idemcore-phoenix.
 */
import type { KeyObject } from "node:crypto";
import {
  SpanStatusCode,
  type AttributeValue,
  type Attributes,
  type SpanLike,
} from "./otel.js";
import {
  canonicalReceiptBytes,
  computeReceiptSha256,
  verifyReceipt,
  type IdemcoreReceipt,
  type ReceiptVerificationResult,
} from "./receipts.js";

export const LLM_PROVIDER = "idemcore";
export const SPAN_KIND_LLM = "LLM";

// OpenInference semantic conventions (LLM spans).
export const ATTR_OPENINFERENCE_SPAN_KIND = "openinference.span.kind";
export const ATTR_LLM_PROVIDER = "llm.provider";
export const ATTR_LLM_SYSTEM = "llm.system";
export const ATTR_LLM_MODEL_NAME = "llm.model_name";
export const ATTR_LLM_INVOCATION_PARAMETERS = "llm.invocation_parameters";
export const ATTR_LLM_TOKEN_COUNT_PROMPT = "llm.token_count.prompt";
export const ATTR_LLM_TOKEN_COUNT_COMPLETION = "llm.token_count.completion";
export const ATTR_LLM_TOKEN_COUNT_TOTAL = "llm.token_count.total";
export const ATTR_INPUT_VALUE = "input.value";
export const ATTR_INPUT_MIME_TYPE = "input.mime_type";
export const ATTR_OUTPUT_VALUE = "output.value";
export const ATTR_OUTPUT_MIME_TYPE = "output.mime_type";
export const ATTR_LLM_INPUT_MESSAGES = "llm.input_messages";
export const ATTR_LLM_OUTPUT_MESSAGES = "llm.output_messages";
export const MESSAGE_ROLE = "message.role";
export const MESSAGE_CONTENT = "message.content";

// Idemcore receipt attributes.
export const ATTR_RECEIPT_PRESENT = "idemcore.receipt.present";
export const ATTR_RECEIPT_SHA256 = "idemcore.receipt.sha256";
export const ATTR_RECEIPT_VERIFIED = "idemcore.receipt.verified";
export const ATTR_RECEIPT_KEY_ID = "idemcore.receipt.key_id";
export const ATTR_RECEIPT_REASON = "idemcore.receipt.reason";
export const ATTR_RECEIPT_SCORE = "idemcore_receipt_verified";
export const ATTR_ERROR_TYPE = "error.type";

export const SCORE_RECEIPT_VERIFIED = "idemcore_receipt_verified";
export const EVENT_RECEIPT_VERIFICATION_FAILED = "idemcore.receipt.verification_failed";
export const EVENT_RECEIPT_PAYLOAD = "idemcore.receipt.payload";
export const ANNOTATION_KIND = "idemcore.receipt";
export const ARTIFACT_DIR = "receipts";
export const DETERMINISTIC_TEMPERATURE = 0;
export const REDACTED = "[redacted]";

export const OPENINFERENCE_ATTRIBUTES: readonly string[] = [
  ATTR_OPENINFERENCE_SPAN_KIND,
  ATTR_LLM_PROVIDER,
  ATTR_LLM_SYSTEM,
  ATTR_LLM_MODEL_NAME,
  ATTR_LLM_INVOCATION_PARAMETERS,
  ATTR_LLM_TOKEN_COUNT_PROMPT,
  ATTR_LLM_TOKEN_COUNT_COMPLETION,
  ATTR_LLM_TOKEN_COUNT_TOTAL,
  ATTR_INPUT_VALUE,
  ATTR_OUTPUT_VALUE,
];

export const RECEIPT_ATTRIBUTES: readonly string[] = [
  ATTR_RECEIPT_PRESENT,
  ATTR_RECEIPT_SHA256,
  ATTR_RECEIPT_VERIFIED,
  ATTR_RECEIPT_KEY_ID,
  ATTR_RECEIPT_REASON,
  ATTR_RECEIPT_SCORE,
];

const SHA256_RE = /^[0-9a-f]{64}$/;
const SENSITIVE_KEY =
  /(api[_-]?key|authorization|auth[_-]?token|secret|password|passwd|private[_-]?key|bearer|credential|access[_-]?token|compute|internal|hardware|device|backend[_-]?id|node[_-]?id|host[_-]?id)/i;
const SIGNATURE_OR_KEY = /(signature|^sig$|public[_-]?key)/i;
const SENSITIVE_VALUE =
  /(bearer\s+\S+|\b(?:ick|ictk|idsa|idt|idc_live)_[A-Za-z0-9_-]{12,}\b|\bsk-[A-Za-z0-9_-]{12,}\b)/gi;
const MAX_DEPTH = 16;

function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

function clone<T>(v: T): T {
  return v === undefined ? v : (JSON.parse(JSON.stringify(v)) as T);
}

export interface SanitizeOptions {
  /** Drop signature and public key fields (default true). */
  dropSignature?: boolean;
  /** Extra literal secret strings to replace with "[redacted]". */
  secrets?: Iterable<string>;
}

function secretSet(secrets?: Iterable<string>): string[] {
  const out = new Set<string>();
  if (secrets) {
    for (const s of secrets) {
      if (typeof s === "string" && s.trim().length >= 8) out.add(s.trim());
    }
  }
  return [...out].sort((a, b) => b.length - a.length);
}

function sanitizeString(value: string, secrets: string[]): string {
  let out = value.replace(SENSITIVE_VALUE, REDACTED);
  for (const s of secrets) {
    if (out.includes(s)) out = out.split(s).join(REDACTED);
  }
  return out;
}

/**
 * Return a copy of the value with secret-looking keys and values removed.
 * Keys that look like API keys, authorization headers, signatures, public or private keys,
 * or internal compute fields are dropped. Strings that look like bearer tokens or
 * credentials, and any literal secret passed in secrets, are replaced with "[redacted]".
 */
export function sanitizeValue(value: unknown, options: SanitizeOptions = {}): unknown {
  const dropSignature = options.dropSignature ?? true;
  const secrets = secretSet(options.secrets);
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
  return walk(value, 0);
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

/** Return "receipts/<sha256>.json" when digest is a valid 64-hex SHA-256. */
export function canonicalArtifactPath(digest: string | null | undefined): string | null {
  if (typeof digest !== "string") return null;
  const normalized = digest.trim().toLowerCase();
  if (!SHA256_RE.test(normalized)) return null;
  return ARTIFACT_DIR + "/" + normalized + ".json";
}

/**
 * Return the redacted canonical receipt payload for the optional receipt span event.
 *
 * The payload keeps the canonical signed fields but omits the raw signature,
 * the embedded public key, API keys, authorization values, and internal compute
 * fields. The full signed receipt stays in the in-memory ReceiptLedger and the
 * optional JSONL receipt log for offline verification.
 */
export function redactedReceipt(receipt: IdemcoreReceipt): Record<string, unknown> {
  let payload: unknown;
  try {
    payload = JSON.parse(new TextDecoder().decode(canonicalReceiptBytes(receipt)));
  } catch {
    return {};
  }
  const cleaned = sanitizeValue(payload, { dropSignature: true, secrets: receiptSecrets(receipt) });
  return isRecord(cleaned) ? cleaned : {};
}

function json(value: unknown): string {
  const sortKeys = (v: unknown): unknown => {
    if (Array.isArray(v)) return v.map(sortKeys);
    if (isRecord(v)) {
      const out: Record<string, unknown> = {};
      for (const k of Object.keys(v).sort()) out[k] = sortKeys(v[k]);
      return out;
    }
    return v;
  };
  return JSON.stringify(sortKeys(value)) ?? "null";
}

function set(span: unknown, key: string, value: unknown): void {
  if (!span || value === undefined || value === null) return;
  const setter = (span as { setAttribute?: unknown }).setAttribute;
  if (typeof setter !== "function") return;
  try {
    setter.call(span, key, value as AttributeValue);
  } catch {
    // A span implementation that rejects a value must not break the request.
  }
}

function addEvent(span: unknown, name: string, attributes: Attributes): void {
  if (!span) return;
  const adder = (span as { addEvent?: unknown }).addEvent;
  if (typeof adder !== "function") return;
  try {
    adder.call(span, name, attributes);
  } catch {
    // ignore span implementation errors
  }
}

/** Mark the span as failed with error.type and an error status. */
export function setSpanError(span: unknown, errorType: string, description?: string): void {
  if (!span) return;
  set(span, ATTR_ERROR_TYPE, errorType);
  const setter = (span as { setStatus?: unknown }).setStatus;
  if (typeof setter === "function") {
    try {
      setter.call(span, { code: SpanStatusCode.ERROR, ...(description !== undefined ? { message: description } : {}) });
    } catch {
      // ignore span implementation errors
    }
  }
}

/** True when the span carries an error status (duck-typed, real OpenTelemetry, or fallback). */
export function isErrorStatus(span: unknown): boolean {
  const status = (span as { status?: { code?: unknown; status_code?: unknown } } | null)?.status;
  if (!status) return false;
  if (status.code === SpanStatusCode.ERROR) return true;
  const sc = status.status_code as { name?: string; value?: number } | number | undefined;
  if (typeof sc === "number") return sc === SpanStatusCode.ERROR;
  return sc?.name === "ERROR" || sc?.value === SpanStatusCode.ERROR;
}

function asCount(value: unknown): number | null {
  if (typeof value === "boolean" || value === null || value === undefined) return null;
  const n = typeof value === "number" ? value : Number(value);
  return Number.isFinite(n) ? Math.trunc(n) : null;
}

function contentText(content: unknown): string {
  if (content === null || content === undefined) return "";
  if (typeof content === "string") return content;
  if (Array.isArray(content)) {
    return content
      .map((item) =>
        typeof item === "string"
          ? item
          : isRecord(item) && (item.type ?? "text") === "text"
            ? String(item.text ?? "")
            : "",
      )
      .join("");
  }
  return String(content);
}

export interface RequestAttributeOptions {
  /** Record input messages as input.value and llm.input_messages.* (default true). */
  recordContent?: boolean;
  /** Model name when the request has none. */
  model?: string | null;
}

/** Record OpenInference LLM request attributes on the span. */
export function setRequestAttributes(
  span: SpanLike | null | undefined,
  request: unknown,
  options: RequestAttributeOptions = {},
): void {
  if (!span) return;
  const req = isRecord(request) ? request : {};
  const recordContent = options.recordContent ?? true;
  set(span, ATTR_OPENINFERENCE_SPAN_KIND, SPAN_KIND_LLM);
  set(span, ATTR_LLM_PROVIDER, LLM_PROVIDER);
  set(span, ATTR_LLM_SYSTEM, LLM_PROVIDER);
  const name = options.model ?? req.model;
  if (name !== undefined && name !== null) set(span, ATTR_LLM_MODEL_NAME, String(name));
  const params: Record<string, unknown> = { temperature: DETERMINISTIC_TEMPERATURE };
  for (const key of ["max_tokens", "stop"]) {
    if (req[key] !== undefined && req[key] !== null) {
      params[key] = sanitizeValue(req[key], { dropSignature: false });
    }
  }
  set(span, ATTR_LLM_INVOCATION_PARAMETERS, json(params));
  const messages = req.messages;
  if (recordContent && Array.isArray(messages)) {
    const clean: Array<{ role: string; content: string }> = [];
    for (const m of messages) {
      if (typeof m === "string") clean.push({ role: "user", content: sanitizeString(m, []) });
      else if (isRecord(m)) {
        clean.push({
          role: String(m.role || "user"),
          content: sanitizeString(contentText(m.content), []),
        });
      }
    }
    set(span, ATTR_INPUT_VALUE, json(clean));
    set(span, ATTR_INPUT_MIME_TYPE, "application/json");
    clean.forEach((m, index) => {
      set(span, ATTR_LLM_INPUT_MESSAGES + "." + index + "." + MESSAGE_ROLE, m.role);
      set(span, ATTR_LLM_INPUT_MESSAGES + "." + index + "." + MESSAGE_CONTENT, m.content);
    });
  }
}

export interface ResponseAttributeOptions {
  /** Record output text as output.value and llm.output_messages.* (default true). */
  recordContent?: boolean;
}

/** Record OpenInference LLM response attributes (model, output, token counts). */
export function setResponseAttributes(
  span: SpanLike | null | undefined,
  response: unknown,
  options: ResponseAttributeOptions = {},
): void {
  if (!span || !isRecord(response)) return;
  const recordContent = options.recordContent ?? true;
  if (response.model !== undefined && response.model !== null) {
    set(span, ATTR_LLM_MODEL_NAME, String(response.model));
  }
  const choices = response.choices;
  if (recordContent && Array.isArray(choices)) {
    choices.forEach((choice, index) => {
      if (!isRecord(choice)) return;
      const message = isRecord(choice.message) ? choice.message : undefined;
      const text = sanitizeString(message ? contentText(message.content) : "", []);
      const role = message ? String(message.role || "assistant") : "assistant";
      if (index === 0) {
        set(span, ATTR_OUTPUT_VALUE, text);
        set(span, ATTR_OUTPUT_MIME_TYPE, "text/plain");
      }
      set(span, ATTR_LLM_OUTPUT_MESSAGES + "." + index + "." + MESSAGE_ROLE, role || "assistant");
      set(span, ATTR_LLM_OUTPUT_MESSAGES + "." + index + "." + MESSAGE_CONTENT, text);
    });
  }
  const usage = response.usage;
  if (isRecord(usage)) {
    const prompt = asCount(usage.prompt_tokens);
    const completion = asCount(usage.completion_tokens);
    let total = asCount(usage.total_tokens);
    if (total === null && prompt !== null && completion !== null) total = prompt + completion;
    set(span, ATTR_LLM_TOKEN_COUNT_PROMPT, prompt);
    set(span, ATTR_LLM_TOKEN_COUNT_COMPLETION, completion);
    set(span, ATTR_LLM_TOKEN_COUNT_TOTAL, total);
  }
}

/** Return 1.0 when the receipt verified, else 0.0. */
export function receiptScore(verification: ReceiptVerificationResult | null | undefined, verify = true): number {
  return verify && verification && verification.valid ? 1.0 : 0.0;
}

/** A receipt evaluation / annotation record. */
export type AnnotationRecord = Record<string, unknown>;

/** Annotation sink: a store, a list, a callback, or an object with a recording method. */
export type AnnotationSink =
  | InMemoryAnnotationStore
  | AnnotationRecord[]
  | ((annotation: AnnotationRecord) => unknown)
  | object;

/** In-memory store of receipt evaluation / annotation records. */
export class InMemoryAnnotationStore {
  readonly records: AnnotationRecord[] = [];

  /** Store a copy of the annotation. */
  recordAnnotation(annotation: AnnotationRecord): void {
    this.records.push(clone(annotation));
  }

  /** Alias of {@link recordAnnotation}. */
  logAnnotation(annotation: AnnotationRecord): void {
    this.recordAnnotation(annotation);
  }

  /** Alias of {@link recordAnnotation}. */
  append(annotation: AnnotationRecord): void {
    this.recordAnnotation(annotation);
  }

  get length(): number {
    return this.records.length;
  }

  /** Remove all stored annotation records. */
  clear(): void {
    this.records.length = 0;
  }
}

const SINK_METHODS = [
  "recordAnnotation",
  "record_annotation",
  "logAnnotation",
  "log_annotation",
  "logEvaluation",
  "log_evaluation",
  "append",
  "push",
  "add",
];

function deliverAnnotation(sink: unknown, annotation: AnnotationRecord): boolean {
  if (sink === null || sink === undefined) return false;
  try {
    if (Array.isArray(sink)) {
      sink.push(clone(annotation));
      return true;
    }
    if (typeof sink === "function") {
      (sink as (a: AnnotationRecord) => unknown)(clone(annotation));
      return true;
    }
    for (const method of SINK_METHODS) {
      const fn = (sink as Record<string, unknown>)[method];
      if (typeof fn === "function") {
        (fn as (a: AnnotationRecord) => unknown).call(sink, clone(annotation));
        return true;
      }
    }
  } catch {
    return false;
  }
  return false;
}

function spanIdOf(span: unknown): string | null {
  if (!span) return null;
  const getter = (span as { spanContext?: unknown }).spanContext;
  if (typeof getter !== "function") return null;
  try {
    const ctx = (getter as () => unknown).call(span) as { spanId?: unknown } | null;
    const id = ctx?.spanId;
    if (typeof id === "string" && id && !/^0+$/.test(id)) return id;
  } catch {
    return null;
  }
  return null;
}

/** Outcome of recording an Idemcore receipt on a Phoenix / OpenInference span. */
export interface PhoenixRecordResult {
  verification: ReceiptVerificationResult;
  present: boolean;
  score: number;
  attributes: Record<string, unknown>;
  annotation: AnnotationRecord;
  annotationDelivered: boolean;
  receiptEventEmitted: boolean;
  failureEventEmitted: boolean;
  receiptPayloadPath: string | null;
  span: SpanLike | null;
  valid: boolean;
  reason: string;
  receiptSha256: string | null;
  keyId: string | null;
}

export interface RecordReceiptOnPhoenixSpanOptions {
  /** Expected canonical SHA-256 digest of the receipt. */
  receiptSha256?: string | null;
  /** Ed25519 public key to verify against; defaults to the bundled Idemcore production keys. */
  publicKey?: string | Uint8Array | KeyObject;
  /** Verify the receipt offline (default true). */
  verify?: boolean;
  /** Precomputed verification result. */
  verification?: ReceiptVerificationResult;
  /** Request body; when given, OpenInference request attributes are recorded. */
  request?: unknown;
  /** Response body; when given, OpenInference response attributes are recorded. */
  response?: unknown;
  model?: string | null;
  /** Record input/output content attributes (default true). */
  recordContent?: boolean;
  /** Record the idemcore_receipt_verified score and annotation (default true). */
  recordScore?: boolean;
  /** Emit the redacted canonical receipt as an idemcore.receipt.payload event (default false). */
  emitReceiptPayload?: boolean;
  /** Sink that receives the annotation record. */
  annotationSink?: AnnotationSink | null;
  responseId?: string | null;
  /** Fail closed: record the failure, mark the span as error, and throw IdemcoreReceiptError. */
  strict?: boolean;
}

/** Raised with strict mode when a receipt is missing, malformed, or fails verification. */
export class IdemcoreReceiptError extends Error {
  readonly verification: ReceiptVerificationResult;
  /** Recorded result at the time of the failure. */
  readonly record: PhoenixRecordResult | null;
  /** Result of the call whose receipt failed verification, when available. */
  result: unknown = null;
  constructor(message: string, verification: ReceiptVerificationResult, record: PhoenixRecordResult | null = null) {
    super(message);
    this.name = "IdemcoreReceiptError";
    this.verification = verification;
    this.record = record;
  }
}

/**
 * Record OpenInference and Idemcore receipt data on a Phoenix span.
 *
 * Sets the OpenInference LLM attributes when request / response are given,
 * then idemcore.receipt.present, idemcore.receipt.sha256,
 * idemcore.receipt.verified, idemcore.receipt.key_id and, on failure,
 * idemcore.receipt.reason. The evaluation score idemcore_receipt_verified is
 * 1.0 when the receipt verified and 0.0 when it is missing, malformed, or
 * tampered; it is written as a span attribute and as an annotation record sent
 * to annotationSink.
 *
 * With emitReceiptPayload true, an idemcore.receipt.payload span event carries
 * the redacted canonical receipt JSON (named receipts/<sha256>.json). A missing,
 * malformed, or tampered receipt adds an idemcore.receipt.verification_failed
 * event. With strict true, the failed attributes, event, and 0.0 score are still
 * recorded, the span is marked as an error, and IdemcoreReceiptError is raised.
 *
 * Signatures, public keys, API keys, and authorization headers are never
 * written to the span.
 */
export function recordReceiptOnPhoenixSpan(
  span: SpanLike | null | undefined,
  receipt: IdemcoreReceipt | null | undefined,
  options: RecordReceiptOnPhoenixSpanOptions = {},
): PhoenixRecordResult {
  const verify = options.verify ?? true;
  const target = span ?? null;

  if (options.request !== undefined) {
    setRequestAttributes(target, options.request, {
      model: options.model ?? null,
      recordContent: options.recordContent ?? true,
    });
  }
  if (options.response !== undefined) {
    setResponseAttributes(target, options.response, { recordContent: options.recordContent ?? true });
  }

  const present = presentReceipt(receipt);
  let verification = options.verification;
  if (!verification) {
    if (verify) {
      verification = verifyReceipt(present ? receipt : null, {
        ...(options.publicKey !== undefined ? { publicKey: options.publicKey } : {}),
        ...(options.receiptSha256 ? { expectedSha256: options.receiptSha256 } : {}),
      });
    } else {
      let digest: string | null = null;
      if (present) {
        try {
          digest = computeReceiptSha256(receipt);
        } catch {
          digest = null;
        }
      }
      const r = receipt as Record<string, unknown> | null | undefined;
      const kid = present ? (r?.key_id ?? r?.kid) : undefined;
      verification = {
        valid: false,
        reason: "not_verified",
        receiptSha256: digest,
        keyId: kid !== undefined && kid !== null ? String(kid) : null,
        signatureVerified: false,
        hashVerified: false,
      };
    }
  }

  const secrets = receiptSecrets(receipt);
  const clean = (v: string): string => sanitizeString(v, secretSet(secrets));
  let digest: string | null = options.receiptSha256 || verification.receiptSha256;
  if (!digest && present) {
    try {
      digest = computeReceiptSha256(receipt);
    } catch {
      digest = null;
    }
  }
  const score = receiptScore(verification, verify);
  const failed = verify && !verification.valid;

  const attrs: Record<string, unknown> = { [ATTR_RECEIPT_PRESENT]: present };
  if (present && digest) attrs[ATTR_RECEIPT_SHA256] = clean(String(digest));
  attrs[ATTR_RECEIPT_VERIFIED] = verify ? Boolean(verification.valid) : false;
  if (present && verification.keyId) attrs[ATTR_RECEIPT_KEY_ID] = clean(String(verification.keyId));
  if (failed) attrs[ATTR_RECEIPT_REASON] = clean(String(verification.reason));
  if (options.recordScore ?? true) attrs[ATTR_RECEIPT_SCORE] = score;

  for (const [k, v] of Object.entries(attrs)) set(target, k, v);

  const annotation: AnnotationRecord = {
    "annotation.name": SCORE_RECEIPT_VERIFIED,
    "annotation.kind": ANNOTATION_KIND,
    "annotation.score": score,
    "annotation.label": score === 1.0 ? "verified" : "not_verified",
    [ATTR_RECEIPT_PRESENT]: present,
  };
  if (present && digest) annotation[ATTR_RECEIPT_SHA256] = attrs[ATTR_RECEIPT_SHA256];
  if (failed) annotation["annotation.reason"] = attrs[ATTR_RECEIPT_REASON];
  if (options.responseId !== undefined && options.responseId !== null) {
    annotation.response_id = sanitizeString(String(options.responseId), secretSet(secrets));
  }
  const spanId = spanIdOf(target);
  if (spanId) annotation["context.span_id"] = spanId;

  const result: PhoenixRecordResult = {
    verification,
    present,
    score,
    attributes: { ...attrs },
    annotation,
    annotationDelivered: false,
    receiptEventEmitted: false,
    failureEventEmitted: false,
    receiptPayloadPath: null,
    span: target,
    valid: Boolean(verification.valid),
    reason: verification.reason,
    receiptSha256: typeof attrs[ATTR_RECEIPT_SHA256] === "string" ? (attrs[ATTR_RECEIPT_SHA256] as string) : null,
    keyId: verification.keyId,
  };

  if ((options.recordScore ?? true) && options.annotationSink !== undefined && options.annotationSink !== null) {
    result.annotationDelivered = deliverAnnotation(options.annotationSink, annotation);
  }

  if (options.emitReceiptPayload && present) {
    const payload = redactedReceipt(receipt);
    const path = canonicalArtifactPath(digest ? String(digest) : null);
    const eventAttrs: Attributes = {
      "idemcore.receipt.payload": json(payload),
      [ATTR_RECEIPT_PRESENT]: true,
    };
    if (path !== null) {
      eventAttrs["idemcore.receipt.payload.name"] = path;
      result.receiptPayloadPath = path;
    }
    if (digest) eventAttrs[ATTR_RECEIPT_SHA256] = String(digest);
    if (target) {
      addEvent(target, EVENT_RECEIPT_PAYLOAD, eventAttrs);
      result.receiptEventEmitted = true;
    }
  }

  if (failed) {
    const failAttrs: Attributes = {
      [ATTR_RECEIPT_PRESENT]: present,
      [ATTR_RECEIPT_REASON]: String(attrs[ATTR_RECEIPT_REASON] ?? verification.reason),
      [ATTR_RECEIPT_SCORE]: score,
    };
    if (typeof attrs[ATTR_RECEIPT_SHA256] === "string") failAttrs[ATTR_RECEIPT_SHA256] = attrs[ATTR_RECEIPT_SHA256] as string;
    if (typeof attrs[ATTR_RECEIPT_KEY_ID] === "string") failAttrs[ATTR_RECEIPT_KEY_ID] = attrs[ATTR_RECEIPT_KEY_ID] as string;
    if (target) {
      addEvent(target, EVENT_RECEIPT_VERIFICATION_FAILED, failAttrs);
      result.failureEventEmitted = true;
    }
    if (options.strict) {
      setSpanError(target, "receipt_verification_failed", verification.reason);
      throw new IdemcoreReceiptError(
        "Idemcore receipt verification failed: " + verification.reason,
        verification,
        result,
      );
    }
  }

  return result;
}
