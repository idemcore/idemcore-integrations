/**
 * Span helpers that record OpenTelemetry GenAI semantic conventions and
 * Idemcore signed-receipt attributes. Attribute names match the Python
 * counterpart idemcore-opentelemetry.
 */
import type { KeyObject } from "node:crypto";
import {
  SpanStatusCode,
  type AttributeValue,
  type Attributes,
  type SpanLike,
} from "./otel.js";
import {
  computeReceiptSha256,
  verifyReceipt,
  type IdemcoreReceipt,
  type ReceiptVerificationResult,
} from "./receipts.js";

export const GEN_AI_SYSTEM = "idemcore";

export const ATTR_GEN_AI_SYSTEM = "gen_ai.system";
export const ATTR_GEN_AI_OPERATION_NAME = "gen_ai.operation.name";
export const ATTR_GEN_AI_REQUEST_MODEL = "gen_ai.request.model";
export const ATTR_GEN_AI_REQUEST_TEMPERATURE = "gen_ai.request.temperature";
export const ATTR_GEN_AI_REQUEST_MAX_TOKENS = "gen_ai.request.max_tokens";
export const ATTR_GEN_AI_RESPONSE_ID = "gen_ai.response.id";
export const ATTR_GEN_AI_RESPONSE_MODEL = "gen_ai.response.model";
export const ATTR_GEN_AI_RESPONSE_FINISH_REASONS = "gen_ai.response.finish_reasons";
export const ATTR_GEN_AI_USAGE_INPUT_TOKENS = "gen_ai.usage.input_tokens";
export const ATTR_GEN_AI_USAGE_OUTPUT_TOKENS = "gen_ai.usage.output_tokens";
export const ATTR_SERVER_ADDRESS = "server.address";
export const ATTR_ERROR_TYPE = "error.type";

export const ATTR_RECEIPT_PRESENT = "idemcore.receipt.present";
export const ATTR_RECEIPT_SHA256 = "idemcore.receipt.sha256";
export const ATTR_RECEIPT_VERIFIED = "idemcore.receipt.verified";
export const ATTR_RECEIPT_KEY_ID = "idemcore.receipt.key_id";
export const ATTR_RECEIPT_REASON = "idemcore.receipt.reason";

export const EVENT_RECEIPT_VERIFICATION_FAILED = "idemcore.receipt.verification_failed";

export const GEN_AI_ATTRIBUTES: readonly string[] = [
  ATTR_GEN_AI_SYSTEM,
  ATTR_GEN_AI_OPERATION_NAME,
  ATTR_GEN_AI_REQUEST_MODEL,
  ATTR_GEN_AI_REQUEST_TEMPERATURE,
  ATTR_GEN_AI_REQUEST_MAX_TOKENS,
  ATTR_GEN_AI_RESPONSE_ID,
  ATTR_GEN_AI_RESPONSE_MODEL,
  ATTR_GEN_AI_RESPONSE_FINISH_REASONS,
  ATTR_GEN_AI_USAGE_INPUT_TOKENS,
  ATTR_GEN_AI_USAGE_OUTPUT_TOKENS,
];

export const RECEIPT_ATTRIBUTES: readonly string[] = [
  ATTR_RECEIPT_PRESENT,
  ATTR_RECEIPT_SHA256,
  ATTR_RECEIPT_VERIFIED,
  ATTR_RECEIPT_KEY_ID,
];

function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

function set(span: SpanLike | null | undefined, key: string, value: unknown): void {
  if (!span || value === undefined || value === null) return;
  const setter = (span as { setAttribute?: unknown }).setAttribute;
  if (typeof setter !== "function") return;
  try {
    setter.call(span, key, value as AttributeValue);
  } catch {
    // A span implementation that rejects a value must not break the request.
  }
}

export interface RequestAttributeOptions {
  model: string;
  temperature?: number;
  operation?: string;
  maxTokens?: number | null;
  serverAddress?: string | null;
}

/** Record GenAI request attributes on `span`. */
export function setRequestAttributes(span: SpanLike | null | undefined, opts: RequestAttributeOptions): void {
  if (!span) return;
  set(span, ATTR_GEN_AI_SYSTEM, GEN_AI_SYSTEM);
  set(span, ATTR_GEN_AI_OPERATION_NAME, opts.operation ?? "chat");
  set(span, ATTR_GEN_AI_REQUEST_MODEL, opts.model);
  set(span, ATTR_GEN_AI_REQUEST_TEMPERATURE, opts.temperature ?? 0);
  if (opts.maxTokens !== undefined && opts.maxTokens !== null) {
    set(span, ATTR_GEN_AI_REQUEST_MAX_TOKENS, opts.maxTokens);
  }
  set(span, ATTR_SERVER_ADDRESS, opts.serverAddress ?? undefined);
}

function asInt(value: unknown): number | null {
  if (typeof value === "boolean" || value === null || value === undefined) return null;
  const n = typeof value === "number" ? value : Number(value);
  return Number.isFinite(n) ? Math.trunc(n) : null;
}

/** Record GenAI response attributes (id, model, finish reasons, token usage). */
export function setResponseAttributes(span: SpanLike | null | undefined, response: unknown): void {
  if (!span || !isRecord(response)) return;
  if (response.id !== undefined && response.id !== null) {
    set(span, ATTR_GEN_AI_RESPONSE_ID, String(response.id));
  }
  if (response.model !== undefined && response.model !== null) {
    set(span, ATTR_GEN_AI_RESPONSE_MODEL, String(response.model));
  }
  const choices = response.choices;
  if (Array.isArray(choices)) {
    const reasons = choices
      .filter((c) => isRecord(c) && c.finish_reason !== undefined && c.finish_reason !== null)
      .map((c) => String((c as Record<string, unknown>).finish_reason));
    if (reasons.length) set(span, ATTR_GEN_AI_RESPONSE_FINISH_REASONS, reasons);
  }
  const usage = response.usage;
  if (isRecord(usage)) {
    set(span, ATTR_GEN_AI_USAGE_INPUT_TOKENS, asInt(usage.prompt_tokens ?? usage.input_tokens));
    set(span, ATTR_GEN_AI_USAGE_OUTPUT_TOKENS, asInt(usage.completion_tokens ?? usage.output_tokens));
  }
}

/** Mark `span` as failed with `error.type` and an error status. */
export function setSpanError(span: SpanLike | null | undefined, errorType: string, description?: string): void {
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

/** True when `span` carries an error status (duck-typed or fallback). */
export function isErrorStatus(span: unknown): boolean {
  const status = (span as { status?: { code?: unknown; status_code?: unknown } } | null)?.status;
  if (!status) return false;
  if (status.code === SpanStatusCode.ERROR) return true;
  const sc = status.status_code as { name?: string; value?: number } | number | undefined;
  if (typeof sc === "number") return sc === SpanStatusCode.ERROR;
  return sc?.name === "ERROR" || sc?.value === SpanStatusCode.ERROR;
}

export interface RecordReceiptOptions {
  /** Expected canonical SHA-256 digest of the receipt. */
  receiptSha256?: string | null;
  /** Ed25519 public key to verify against; defaults to the bundled Idemcore production keys. */
  publicKey?: string | Uint8Array | KeyObject;
  /** Verify the receipt (default true). When false, `idemcore.receipt.verified` is not set. */
  verify?: boolean;
  /** Fail-closed: set the span status to error when verification fails. */
  strict?: boolean;
  /** Precomputed verification result. */
  verification?: ReceiptVerificationResult;
}

/**
 * Record Idemcore receipt attributes on `span` and emit a failure event.
 *
 * Sets `idemcore.receipt.present`, `idemcore.receipt.sha256`,
 * `idemcore.receipt.verified` and `idemcore.receipt.key_id`. When verification
 * is enabled and the receipt is missing, malformed, or tampered, the span gets an
 * `idemcore.receipt.verification_failed` event; with `strict: true` the span
 * status is also set to error.
 *
 * The receipt signature, public key, API keys and other secret values are never
 * written to the span.
 */
export function recordReceiptOnSpan(
  span: SpanLike | null | undefined,
  receipt: IdemcoreReceipt | null | undefined,
  options: RecordReceiptOptions = {},
): ReceiptVerificationResult {
  const verify = options.verify ?? true;
  const present = isRecord(receipt) && Object.keys(receipt).length > 0;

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
          digest = computeReceiptSha256(receipt as IdemcoreReceipt);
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

  if (span) {
    set(span, ATTR_RECEIPT_PRESENT, present);
    let digest = verification.receiptSha256;
    if (digest === null && present) {
      try {
        digest = computeReceiptSha256(receipt as IdemcoreReceipt);
      } catch {
        digest = null;
      }
    }
    set(span, ATTR_RECEIPT_SHA256, digest);
    if (verify) set(span, ATTR_RECEIPT_VERIFIED, Boolean(verification.valid));
    set(span, ATTR_RECEIPT_KEY_ID, verification.keyId);

    if (verify && !verification.valid) {
      const eventAttrs: Attributes = {
        [ATTR_RECEIPT_PRESENT]: present,
        [ATTR_RECEIPT_REASON]: verification.reason,
      };
      if (digest !== null) eventAttrs[ATTR_RECEIPT_SHA256] = digest;
      if (verification.keyId !== null) eventAttrs[ATTR_RECEIPT_KEY_ID] = verification.keyId;
      const addEvent = (span as { addEvent?: unknown }).addEvent;
      if (typeof addEvent === "function") {
        try {
          addEvent.call(span, EVENT_RECEIPT_VERIFICATION_FAILED, eventAttrs);
        } catch {
          // ignore span implementation errors
        }
      }
      if (options.strict) setSpanError(span, "receipt_verification_failed", verification.reason);
    }
  }
  return verification;
}
