/**
 * Record Idemcore signed-receipt metadata, feedback scores, and redacted attachments in LangSmith.
 */
import type { KeyObject } from "node:crypto";
import { FallbackLangsmithClient, FallbackRunTree, isCallable, safeCall } from "./langsmith.js";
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
export const DEFAULT_RUN_NAME = "idemcore.chat";
export const DEFAULT_RUN_TYPE = "llm";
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
 * Return the redacted canonical receipt content for the optional LangSmith attachment.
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

/** Build the Idemcore receipt metadata written to LangSmith run `extra.metadata`. */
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

/** Outcome of recording an Idemcore receipt in LangSmith. */
export interface LangsmithRecordResult {
  verification: ReceiptVerificationResult;
  metadata: Record<string, unknown>;
  scoreValue: number | null;
  feedbackComment: string | null;
  runId: string | null;
  /** The run tree when the target is a run tree, otherwise null. */
  run: unknown;
  inputs: Record<string, unknown>;
  outputs: Record<string, unknown>;
  attachmentPath: string | null;
  /** Redacted canonical receipt JSON text written as the attachment, when any. */
  attachmentText: string | null;
  runRecorded: boolean;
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
  /** Existing run to update on a client target (default: create a new run). */
  runId?: string | null;
  /** Name of a new run (default "idemcore.chat"). */
  runName?: string;
  /** Run type of a new run (default "llm"). */
  runType?: string;
  projectName?: string | null;
  /** Record the `idemcore_receipt_verified` feedback score (default true). */
  recordFeedback?: boolean;
  /** Attach the redacted canonical receipt as `receipts/<sha256>.json` (default false). */
  attachReceipt?: boolean;
  /** End a run tree target after recording (default true). */
  endRun?: boolean;
  /** Patch a run tree target after recording, when it supports `patchRun` (default false). */
  patchRun?: boolean;
  extraMetadata?: Record<string, unknown>;
  /** Fail closed: record the failed metadata and 0.0 feedback score, then throw {@link IdemcoreReceiptRecordError}. */
  strictReceipts?: boolean;
}

/** Raised by {@link recordReceiptInLangsmith} with `strictReceipts: true` when verification fails. */
export class IdemcoreReceiptRecordError extends Error {
  readonly verification: ReceiptVerificationResult;
  readonly record: LangsmithRecordResult | null;
  constructor(message: string, verification: ReceiptVerificationResult, record: LangsmithRecordResult | null = null) {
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

function isRunTree(target: unknown): boolean {
  if (target === null || target === undefined || typeof target !== "object") return false;
  if (target instanceof FallbackRunTree) return true;
  if (isCallable(target, "createRun") || isCallable(target, "create_run")) return false;
  if (isCallable(target, "addMetadata") || isCallable(target, "add_metadata")) return true;
  const t = target as Record<string, unknown>;
  return isRecord(t.extra) && (isCallable(target, "end") || isCallable(target, "postRun") || isCallable(target, "patchRun"));
}

function isClient(target: unknown): boolean {
  return isCallable(target, "createRun") || isCallable(target, "create_run");
}

function clientMethod(target: unknown, camel: string, snake: string): string {
  return isCallable(target, camel) ? camel : snake;
}

function attachmentValue(text: string): [string, Uint8Array] {
  return [ATTACHMENT_CONTENT_TYPE, new TextEncoder().encode(text)];
}

function recordOnRunTree(
  run: Record<string, unknown>,
  args: {
    inputs: Record<string, unknown>;
    outputs: Record<string, unknown>;
    metadata: Record<string, unknown>;
    attachmentPath: string | null;
    attachmentText: string | null;
    endRun: boolean;
    patchRun: boolean;
  },
): { ok: boolean; attached: boolean } {
  let ok = true;
  if (Object.keys(args.inputs).length && isRecord(run.inputs) && Object.keys(run.inputs).length === 0) {
    try {
      Object.assign(run.inputs, args.inputs);
    } catch {
      // ignore read-only inputs
    }
  }
  let [called] = safeCall(run, "addMetadata", { ...args.metadata });
  if (!called) [called] = safeCall(run, "add_metadata", { ...args.metadata });
  if (!called) {
    try {
      if (isRecord(run.extra)) {
        const meta = isRecord(run.extra.metadata) ? run.extra.metadata : {};
        Object.assign(meta, args.metadata);
        run.extra.metadata = meta;
      } else if ("metadata" in run) {
        const current = run.metadata;
        run.metadata = { ...(isRecord(current) ? current : {}), ...args.metadata };
      } else {
        run.extra = { metadata: { ...args.metadata } };
      }
    } catch {
      ok = false;
    }
  }
  if (Object.keys(args.outputs).length) {
    try {
      if (isRecord(run.outputs)) Object.assign(run.outputs, args.outputs);
      else run.outputs = { ...args.outputs };
    } catch {
      ok = false;
    }
  }
  let attached = false;
  if (args.attachmentPath !== null && args.attachmentText !== null) {
    try {
      if (!isRecord(run.attachments)) run.attachments = {};
      (run.attachments as Record<string, unknown>)[args.attachmentPath] = attachmentValue(args.attachmentText);
      attached = true;
    } catch {
      attached = false;
    }
  }
  if (args.endRun) {
    let [ended] = safeCall(run, "end", Object.keys(args.outputs).length ? { ...args.outputs } : undefined);
    if (!ended) [ended] = safeCall(run, "end");
  }
  if (args.patchRun) safeCall(run, "patchRun");
  return { ok, attached };
}

function recordOnClient(
  client: unknown,
  args: {
    runId: string | null;
    runName: string;
    runType: string;
    projectName: string | null;
    inputs: Record<string, unknown>;
    outputs: Record<string, unknown>;
    metadata: Record<string, unknown>;
    attachmentPath: string | null;
    attachmentText: string | null;
  },
): { runId: string | null; ok: boolean; attached: boolean } {
  const extra = { metadata: { ...args.metadata } };
  const attachments =
    args.attachmentPath !== null && args.attachmentText !== null
      ? { [args.attachmentPath]: attachmentValue(args.attachmentText) }
      : null;
  const create = clientMethod(client, "createRun", "create_run");
  const update = clientMethod(client, "updateRun", "update_run");

  if (args.runId === null) {
    const newId =
      (globalThis as { crypto?: { randomUUID?: () => string } }).crypto?.randomUUID?.() ??
      "idemcore-" + Date.now().toString(16) + "-" + Math.random().toString(16).slice(2);
    const base: Record<string, unknown> = {
      name: args.runName,
      inputs: { ...args.inputs },
      run_type: args.runType,
      id: newId,
      extra,
      start_time: new Date().toISOString(),
      end_time: new Date().toISOString(),
    };
    if (args.projectName !== null) base.project_name = args.projectName;
    if (Object.keys(args.outputs).length) base.outputs = { ...args.outputs };
    if (attachments) base.attachments = attachments;

    const { name: _n, inputs: _i, run_type: _r, ...options } = base;
    void _n;
    void _i;
    void _r;
    // LangSmith JS SDK style passes a single run object; the snake_case style is positional.
    const attempts: unknown[][] =
      create === "create_run"
        ? [[args.runName, { ...args.inputs }, args.runType, options], [base]]
        : [[base], [args.runName, { ...args.inputs }, args.runType, options]];
    let called = false;
    let result: unknown;
    for (const attempt of attempts) {
      [called, result] = safeCall(client, create, ...attempt);
      if (called) break;
    }
    if (called) {
      const rid = typeof result === "string" && result ? result : newId;
      return { runId: rid, ok: true, attached: attachments !== null };
    }
    // Minimal fallbacks for duck-typed clients.
    const minimal: Record<string, unknown> = { extra };
    if (args.projectName !== null) minimal.project_name = args.projectName;
    [called, result] = safeCall(client, create, args.runName, { ...args.inputs }, args.runType, minimal);
    if (!called) [called, result] = safeCall(client, create, { name: args.runName, inputs: { ...args.inputs }, run_type: args.runType });
    if (!called) [called, result] = safeCall(client, create, args.runName, { ...args.inputs }, args.runType);
    if (!called) return { runId: null, ok: false, attached: false };
    const rid = typeof result === "string" && result ? result : newId;
    const upd: Record<string, unknown> = { extra };
    if (Object.keys(args.outputs).length) upd.outputs = { ...args.outputs };
    if (attachments) upd.attachments = attachments;
    safeCall(client, update, rid, upd);
    return { runId: rid, ok: true, attached: attachments !== null };
  }

  const upd: Record<string, unknown> = { extra };
  if (Object.keys(args.outputs).length) upd.outputs = { ...args.outputs };
  if (attachments) upd.attachments = attachments;
  let [called] = safeCall(client, update, args.runId, upd);
  if (!called && attachments) {
    const { attachments: _a, ...rest } = upd;
    void _a;
    [called] = safeCall(client, update, args.runId, rest);
    return { runId: args.runId, ok: called, attached: false };
  }
  return { runId: args.runId, ok: called, attached: attachments !== null && called };
}

function recordFeedback(target: unknown, runId: string | null, score: number, comment: string | null): boolean {
  if (target === null || target === undefined) return false;
  const opts: Record<string, unknown> = { score };
  if (comment !== null) opts.comment = comment;
  if (isRunTree(target)) {
    const [called] = safeCall(target, "createFeedback", SCORE_RECEIPT_VERIFIED, { ...opts });
    if (called) return true;
    const t = target as Record<string, unknown>;
    const client = t.client ?? t.ls_client;
    const rid = runId ?? (t.id !== undefined && t.id !== null ? String(t.id) : null);
    if (client !== null && client !== undefined && rid !== null) return recordFeedback(client, rid, score, comment);
    return false;
  }
  if (runId === null) return false;
  const method = clientMethod(target, "createFeedback", "create_feedback");
  if (!isCallable(target, method)) return false;
  // LangSmith JS SDK style: a single params object. The legacy positional overload is tried next.
  const params: Record<string, unknown> = { runId, key: SCORE_RECEIPT_VERIFIED, ...opts };
  const projectId = (target as Record<string, unknown>).projectId;
  if (typeof projectId === "string" && projectId) params.sessionId = projectId;
  const positional: unknown[] = [runId, SCORE_RECEIPT_VERIFIED, { ...opts }];
  const objectStyle: unknown[] = [params];
  const order = method === "create_feedback" ? [positional, objectStyle] : [objectStyle, positional];
  let called = false;
  for (const attempt of order) {
    [called] = safeCall(target, method, ...attempt);
    if (called) return true;
  }
  [called] = safeCall(target, method, { key: SCORE_RECEIPT_VERIFIED, run_id: runId, ...opts });
  return called;
}

/**
 * Record Idemcore receipt metadata and the verification feedback score in LangSmith.
 *
 * `target` may be a LangSmith JS `Client` (or any duck-typed object with `createRun` /
 * `updateRun` / `createFeedback`), a LangSmith JS `RunTree` (or any object with
 * `extra.metadata`), a `FallbackLangsmithClient`, a `FallbackRunTree`, a plain object
 * with `runs` / `feedback` arrays, or null.
 *
 * With a client, a new run is created (or `runId` is updated) with the receipt fields in
 * `extra.metadata`. With a run tree, the fields are added to the run metadata and the run
 * is ended when `endRun` is true.
 *
 * Records `extra.metadata` fields `idemcore.receipt.present`, `idemcore.receipt.sha256`,
 * `idemcore.receipt.verified`, `idemcore.receipt.key_id` (and `idemcore.receipt.reason`
 * on failure), and feedback `idemcore_receipt_verified` (1.0 when verified, 0.0 when
 * missing, malformed, or tampered). When `attachReceipt` is true, the redacted canonical
 * receipt is attached as `receipts/<sha256>.json`.
 *
 * API keys, authorization headers, raw signatures, embedded public keys, and internal
 * compute fields are never written.
 */
export function recordReceiptInLangsmith(
  target: unknown,
  receipt: unknown,
  options: RecordReceiptOptions = {},
): LangsmithRecordResult {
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
    (options.recordFeedback ?? true) && verify ? (verification.valid ? 1.0 : 0.0) : null;
  const comment: string | null =
    scoreValue === 0.0 ? clean("Idemcore receipt not verified: " + verification.reason) : null;

  const sopts: SanitizeOptions = { dropSignature: true, secrets };
  const cleanInputs = asMappingInputs(
    options.inputs !== undefined ? sanitizeMetadata(options.inputs, sopts) : undefined,
  );
  const cleanOutputs = asMappingOutputs(
    options.outputs !== undefined ? sanitizeMetadata(options.outputs, sopts) : undefined,
  );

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

  const result: LangsmithRecordResult = {
    verification,
    metadata: meta,
    scoreValue,
    feedbackComment: comment,
    runId: null,
    run: null,
    inputs: cleanInputs,
    outputs: cleanOutputs,
    attachmentPath,
    attachmentText,
    runRecorded: false,
    feedbackRecorded: false,
    attachmentWritten: false,
    valid: Boolean(verification.valid),
    reason: verification.reason,
    receiptSha256: verification.receiptSha256,
    keyId: verification.keyId,
  };

  if (isRunTree(target)) {
    const run = target as Record<string, unknown>;
    const { ok, attached } = recordOnRunTree(run, {
      inputs: cleanInputs,
      outputs: cleanOutputs,
      metadata: meta,
      attachmentPath,
      attachmentText,
      endRun: options.endRun ?? true,
      patchRun: options.patchRun ?? false,
    });
    result.run = target;
    result.runId = run.id !== undefined && run.id !== null ? String(run.id) : null;
    result.runRecorded = ok;
    result.attachmentWritten = attached;
  } else if (isClient(target)) {
    const { runId, ok, attached } = recordOnClient(target, {
      runId: options.runId !== undefined && options.runId !== null ? String(options.runId) : null,
      runName: options.runName ?? DEFAULT_RUN_NAME,
      runType: options.runType ?? DEFAULT_RUN_TYPE,
      projectName: options.projectName ?? null,
      inputs: cleanInputs,
      outputs: cleanOutputs,
      metadata: meta,
      attachmentPath,
      attachmentText,
    });
    result.runId = runId;
    result.runRecorded = ok;
    result.attachmentWritten = attached;
  } else if (isRecord(target)) {
    const runs = Array.isArray(target.runs) ? (target.runs as unknown[]) : [];
    const row: Record<string, unknown> = {
      inputs: cleanInputs,
      outputs: cleanOutputs,
      extra: { metadata: { ...meta } },
    };
    if (attachmentPath !== null && attachmentText !== null) {
      row.attachments = { [attachmentPath]: attachmentText };
      result.attachmentWritten = true;
    }
    runs.push(row);
    target.runs = runs;
    result.runRecorded = true;
    if (scoreValue !== null) {
      const fb = Array.isArray(target.feedback) ? (target.feedback as unknown[]) : [];
      fb.push({ key: SCORE_RECEIPT_VERIFIED, score: scoreValue, comment });
      target.feedback = fb;
      result.feedbackRecorded = true;
    }
    return finishStrict(result, options, verify);
  }

  if (scoreValue !== null && result.runRecorded) {
    result.feedbackRecorded = recordFeedback(target, result.runId, scoreValue, comment);
  }
  return finishStrict(result, options, verify);
}

function finishStrict(result: LangsmithRecordResult, options: RecordReceiptOptions, verify: boolean): LangsmithRecordResult {
  if (options.strictReceipts && verify && !result.verification.valid) {
    throw new IdemcoreReceiptRecordError(
      "Idemcore receipt verification failed: " + result.verification.reason,
      result.verification,
      result,
    );
  }
  return result;
}

export { FallbackLangsmithClient, FallbackRunTree };
