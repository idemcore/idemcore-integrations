/**
 * Receipt ledger and offline Ed25519 + canonical SHA-256 verification for Idemcore receipts.
 * Uses Node's built-in `node:crypto` with zero native dependencies.
 */
import {
  createHash,
  createPublicKey,
  timingSafeEqual,
  type KeyObject,
} from "node:crypto";
import { isSignature, trustedKeys, verifyL1 } from "./receipt-l1.js";
import { appendFileSync, mkdirSync, readFileSync } from "node:fs";
import { dirname } from "node:path";

export type IdemcoreReceipt = Record<string, unknown>;

/** Receipt metadata wrapper `{ receipt, receiptSha256 }` accepted by {@link verifyReceipt}. */
export interface IdemcoreReceiptMetadata {
  receipt: IdemcoreReceipt;
  receiptSha256: string | null;
}

/** A single signed receipt recorded by {@link ReceiptLedger}. */
export interface ReceiptEntry {
  receipt: IdemcoreReceipt;
  receiptSha256: string | null;
  responseId: string | null;
  model: string | null;
  recordedAt: string;
}

/** Outcome of offline Ed25519 and SHA-256 receipt verification. */
export interface ReceiptVerificationResult {
  valid: boolean;
  reason: string;
  receiptSha256: string | null;
  keyId: string | null;
  signatureVerified: boolean;
  hashVerified: boolean;
}

export interface VerifyReceiptOptions {
  /**
   * Ed25519 public key (raw 32 bytes, hex, base64/base64url, or PEM). When set it replaces the
   * bundled Idemcore production keys, which apply by default.
   */
  publicKey?: string | Uint8Array | KeyObject;
  /** Expected lowercase hex SHA-256 digest of the canonical receipt payload. */
  expectedSha256?: string;
  /** Detached signature (64 raw bytes or base64url); defaults to `receipt.signature`. */
  signature?: string | Uint8Array;
}

const SIGNATURE_FIELDS = new Set(["signature", "sig"]);

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function clone<T>(value: T): T {
  return value === undefined ? value : (JSON.parse(JSON.stringify(value)) as T);
}


/** Options for {@link ReceiptLedger}. */
export interface ReceiptLedgerOptions {
  /** Optional JSONL file that receives one line per recorded receipt. */
  receiptLogPath?: string;
}

/** One line written to the JSONL receipt log. */
export interface ReceiptLogLine extends ReceiptEntry {
  attempt?: number;
}

/**
 * In-memory ledger of Idemcore receipts collected across structured-output calls.
 * Safe to share across concurrent async calls on a single Node.js process.
 * When `receiptLogPath` is set, each recorded entry is appended as one JSON line.
 */
export class ReceiptLedger {
  private readonly entries: ReceiptEntry[] = [];
  readonly receiptLogPath: string | undefined;

  constructor(options: ReceiptLedgerOptions | string = {}) {
    this.receiptLogPath =
      typeof options === "string" ? options : options.receiptLogPath;
  }

  /** Append a receipt snapshot to the ledger (and to the JSONL log) and return the stored entry. */
  record(
    receipt: IdemcoreReceipt,
    meta: {
      receiptSha256?: string | null;
      responseId?: string | null;
      model?: string | null;
      attempt?: number;
    } = {},
  ): ReceiptEntry {
    const snapshot = clone(receipt);
    const entry: ReceiptEntry = {
      receipt: snapshot,
      receiptSha256: meta.receiptSha256 ?? computeReceiptSha256(snapshot),
      responseId: meta.responseId ?? null,
      model: meta.model ?? null,
      recordedAt: new Date().toISOString(),
    };
    this.entries.push(entry);
    if (this.receiptLogPath) {
      const line: ReceiptLogLine = { ...entry };
      if (meta.attempt !== undefined) line.attempt = meta.attempt;
      const dir = dirname(this.receiptLogPath);
      if (dir && dir !== ".") mkdirSync(dir, { recursive: true });
      appendFileSync(this.receiptLogPath, JSON.stringify(line) + "\n", "utf8");
    }
    return clone(entry);
  }

  /** Copy of the most recently recorded receipt, if any. */
  get lastReceipt(): IdemcoreReceipt | null {
    const last = this.entries[this.entries.length - 1];
    return last ? clone(last.receipt) : null;
  }

  /** Copy of the most recently recorded entry, if any. */
  get lastReceiptEntry(): ReceiptEntry | null {
    const last = this.entries[this.entries.length - 1];
    return last ? clone(last) : null;
  }

  /** Copies of all recorded receipts in chronological order. */
  get receipts(): IdemcoreReceipt[] {
    return this.entries.map((e) => clone(e.receipt));
  }

  /** Copies of all recorded entries in chronological order. */
  get receiptEntries(): ReceiptEntry[] {
    return this.entries.map((e) => clone(e));
  }

  /** Number of recorded receipts. */
  get size(): number {
    return this.entries.length;
  }

  /** Remove all recorded receipts from memory (the JSONL log file is left untouched). */
  clearReceipts(): void {
    this.entries.length = 0;
  }
}

/**
 * Read a JSONL receipt log written by {@link ReceiptLedger}. Blank lines are skipped.
 * Returns an empty array when the file does not exist.
 */
export function readReceiptLog(path: string): ReceiptLogLine[] {
  let text: string;
  try {
    text = readFileSync(path, "utf8");
  } catch (err) {
    if ((err as NodeJS.ErrnoException).code === "ENOENT") return [];
    throw err;
  }
  const out: ReceiptLogLine[] = [];
  for (const raw of text.split(/\r?\n/)) {
    const line = raw.trim();
    if (!line) continue;
    const obj = JSON.parse(line) as unknown;
    if (isRecord(obj)) out.push(obj as unknown as ReceiptLogLine);
  }
  return out;
}

function canonicalStringify(value: unknown): string {
  if (value === null || typeof value !== "object") {
    if (typeof value === "number" && !Number.isFinite(value)) {
      throw new TypeError("Non-finite numbers cannot be canonicalized.");
    }
    const out = JSON.stringify(value);
    return out === undefined ? "null" : out;
  }
  if (Array.isArray(value)) {
    return "[" + value.map((v) => canonicalStringify(v)).join(",") + "]";
  }
  const obj = value as Record<string, unknown>;
  const keys = Object.keys(obj)
    .filter((k) => obj[k] !== undefined)
    .sort();
  return (
    "{" +
    keys
      .map((k) => JSON.stringify(k) + ":" + canonicalStringify(obj[k]))
      .join(",") +
    "}"
  );
}

/** Serialize receipt payload fields (excluding the signature) to canonical JSON bytes. */
export function canonicalReceiptBytes(receipt: IdemcoreReceipt): Uint8Array {
  const payload: Record<string, unknown> = {};
  for (const [k, v] of Object.entries(receipt)) {
    if (!SIGNATURE_FIELDS.has(k)) payload[k] = v;
  }
  return new TextEncoder().encode(canonicalStringify(payload));
}

/** Lowercase hex SHA-256 digest of the canonical receipt payload. */
export function computeReceiptSha256(receipt: IdemcoreReceipt): string {
  return createHash("sha256")
    .update(canonicalReceiptBytes(receipt))
    .digest("hex");
}

function decodeHeaderReceipt(raw: string): IdemcoreReceipt | null {
  const text = raw.trim();
  if (!text) return null;
  if (text.startsWith("{")) {
    try {
      const obj = JSON.parse(text) as unknown;
      return isRecord(obj) ? obj : null;
    } catch {
      return null;
    }
  }
  try {
    const obj = JSON.parse(
      Buffer.from(text, "base64url").toString("utf8"),
    ) as unknown;
    return isRecord(obj) ? obj : null;
  } catch {
    return null;
  }
}

function lowerHeaders(
  headers?: Headers | Record<string, string> | null,
): Record<string, string> {
  const out: Record<string, string> = {};
  if (!headers) return out;
  if (typeof (headers as Headers).forEach === "function") {
    (headers as Headers).forEach((v, k) => {
      out[k.toLowerCase()] = v;
    });
  } else {
    for (const [k, v] of Object.entries(headers as Record<string, string>)) {
      out[k.toLowerCase()] = String(v);
    }
  }
  return out;
}

/** Extract an Idemcore receipt and its SHA-256 digest from a response body and/or headers. */
export function extractReceipt(
  payload: unknown,
  headers?: Headers | Record<string, string> | null,
): { receipt: IdemcoreReceipt | null; receiptSha256: string | null } {
  let receipt: IdemcoreReceipt | null = null;
  let digest: string | null = null;

  if (isRecord(payload)) {
    for (const key of ["idemcore_receipt", "receipt"]) {
      if (isRecord(payload[key])) {
        receipt = { ...(payload[key] as IdemcoreReceipt) };
        break;
      }
    }
    if (
      receipt === null &&
      isRecord(payload.idemcore) &&
      isRecord(payload.idemcore.receipt)
    ) {
      receipt = { ...(payload.idemcore.receipt as IdemcoreReceipt) };
    }
    for (const key of ["receipt_sha256", "idemcore_receipt_sha256"]) {
      const v = payload[key];
      if (typeof v === "string" && v.trim()) {
        digest = v.trim().toLowerCase();
        break;
      }
    }
    if (digest === null && isRecord(payload.idemcore)) {
      const v = payload.idemcore.receipt_sha256;
      if (typeof v === "string" && v.trim()) digest = v.trim().toLowerCase();
    }
  }

  const h = lowerHeaders(headers);
  if (receipt === null && h["x-idemcore-receipt"]) {
    receipt = decodeHeaderReceipt(h["x-idemcore-receipt"]);
  }
  if (digest === null && h["x-idemcore-receipt-sha256"]?.trim()) {
    digest = h["x-idemcore-receipt-sha256"].trim().toLowerCase();
  }

  if (receipt !== null && digest === null) {
    for (const key of ["receipt_sha256", "sha256"]) {
      const v = receipt[key];
      if (typeof v === "string" && v.trim()) {
        digest = v.trim().toLowerCase();
        break;
      }
    }
    if (digest === null) digest = computeReceiptSha256(receipt);
  }

  return { receipt, receiptSha256: receipt !== null ? digest : null };
}

function decodeBytes(value: string | Uint8Array, expectedLen: number): Buffer {
  if (value instanceof Uint8Array) {
    if (value.length === expectedLen) return Buffer.from(value);
    throw new Error("bad length");
  }
  const text = value.trim();
  if (!text) throw new Error("empty");
  if (text.length === expectedLen * 2 && /^[0-9a-fA-F]+$/.test(text)) {
    return Buffer.from(text, "hex");
  }
  for (const enc of ["base64url", "base64"] as const) {
    const raw = Buffer.from(text, enc);
    if (raw.length === expectedLen) return raw;
  }
  throw new Error("undecodable");
}

const ED25519_SPKI_PREFIX = Buffer.from("302a300506032b6570032100", "hex");

function loadPublicKey(key: string | Uint8Array | KeyObject): KeyObject {
  if (
    typeof key === "object" &&
    key !== null &&
    !ArrayBuffer.isView(key) &&
    (key as KeyObject).type === "public"
  ) {
    const k = key as KeyObject;
    if (k.asymmetricKeyType !== "ed25519") throw new Error("not ed25519");
    return k;
  }
  const text =
    typeof key === "string"
      ? key
      : Buffer.from(key as Uint8Array).toString("utf8");
  if (text.includes("BEGIN PUBLIC KEY")) {
    const k = createPublicKey(text);
    if (k.asymmetricKeyType !== "ed25519") throw new Error("not ed25519");
    return k;
  }
  const raw =
    typeof key === "string"
      ? decodeBytes(key, 32)
      : (key as Uint8Array).length === 32
        ? Buffer.from(key as Uint8Array)
        : null;
  if (!raw) throw new Error("bad key");
  return createPublicKey({
    key: Buffer.concat([ED25519_SPKI_PREFIX, raw]),
    format: "der",
    type: "spki",
  });
}

function metaOf(value: unknown): Record<string, unknown> | null {
  if (!isRecord(value)) return null;
  const m = value.idemcore_receipt;
  return isRecord(m) && isRecord(m.receipt) ? m : null;
}

function providerDataMeta(value: unknown): Record<string, unknown> | null {
  if (!isRecord(value) || !isRecord(value.providerData)) return null;
  return metaOf(value.providerData);
}

/** Locate an `idemcore_receipt` metadata object on a receipt wrapper, model response, stream event or output item. */
function findMetadata(input: unknown): Record<string, unknown> | null {
  if (!isRecord(input)) return null;
  const direct = metaOf(input);
  if (direct) return direct;
  // Promptfoo provider responses carry the metadata under metadata.idemcore_receipt.
  const nested = metaOf(input.metadata);
  if (nested) return nested;
  if (
    isRecord(input.receipt) &&
    "receiptSha256" in input &&
    !("receipt_id" in input) &&
    !("signature" in input) &&
    !("sig" in input)
  ) {
    return input;
  }
  // LanguageModelV1 results and stream finish parts carry providerMetadata.idemcore.idemcore_receipt.
  if (isRecord(input.providerMetadata) && isRecord(input.providerMetadata.idemcore)) {
    const m = metaOf(input.providerMetadata.idemcore);
    if (m) return m;
  }
  const pd = providerDataMeta(input);
  if (pd) return pd;
  if (isRecord(input.response)) {
    const m = metaOf(input.response) ?? providerDataMeta(input.response);
    if (m) return m;
  }
  if (Array.isArray(input.output)) {
    for (const item of input.output) {
      const m = providerDataMeta(item);
      if (m) return m;
    }
  }
  if (isRecord(input.response) && Array.isArray(input.response.output)) {
    for (const item of input.response.output) {
      const m = providerDataMeta(item);
      if (m) return m;
    }
  }
  return null;
}

function unwrapReceipt(input: unknown): IdemcoreReceipt | null {
  if (!isRecord(input)) return null;
  const meta = findMetadata(input);
  if (meta) return meta.receipt as IdemcoreReceipt;
  if (isRecord(input.idemcore_receipt)) {
    // A raw API payload whose idemcore_receipt field is the receipt itself.
    return input.idemcore_receipt;
  }
  if (
    "receipt" in input &&
    !("receipt_id" in input) &&
    !("signature" in input) &&
    !("sig" in input)
  ) {
    return isRecord(input.receipt) ? input.receipt : null;
  }
  return input;
}

function fail(
  reason: string,
  receiptSha256: string | null,
  keyId: string | null,
  hashVerified = false,
): ReceiptVerificationResult {
  return {
    valid: false,
    reason,
    receiptSha256,
    keyId,
    signatureVerified: false,
    hashVerified,
  };
}

/**
 * Verify an Idemcore receipt offline: canonical SHA-256 (optionally compared with an expected
 * digest) and the Ed25519 signature, following the Idemcore SDK (formats r1, r2 and r6-draft,
 * signed with the `idemcore-receipt/r1` domain). A key carried inside the receipt is not trusted.
 * `missing_public_key` means no trusted key matches the receipt's `key_id`.
 *
 * Accepts a raw receipt, an {@link IdemcoreReceiptMetadata} object, an API response body
 * carrying a receipt, a result returned by the structured-output client, or a
 * {@link ReceiptEntry}. Missing, malformed or tampered receipts return `valid: false`.
 */
export function verifyReceipt(
  input: unknown,
  options: VerifyReceiptOptions = {},
): ReceiptVerificationResult {
  const receipt = unwrapReceipt(input);
  if (!receipt || Object.keys(receipt).length === 0) {
    return fail("missing_receipt", null, null);
  }

  let expected = options.expectedSha256;
  if (expected === undefined) {
    const meta = findMetadata(input);
    if (meta && typeof meta.receiptSha256 === "string")
      expected = meta.receiptSha256;
  }

  const keyIdVal = receipt.key_id ?? receipt.kid;
  const keyId =
    keyIdVal !== undefined && keyIdVal !== null ? String(keyIdVal) : null;

  let canonical: Uint8Array;
  try {
    canonical = canonicalReceiptBytes(receipt);
  } catch {
    return fail("invalid_receipt", null, keyId);
  }
  const computed = createHash("sha256").update(canonical).digest("hex");

  if (expected !== undefined) {
    const a = Buffer.from(computed, "utf8");
    const b = Buffer.from(expected.trim().toLowerCase(), "utf8");
    if (a.length !== b.length || !timingSafeEqual(a, b)) {
      return fail("sha256_mismatch", computed, keyId);
    }
  }

  const rawSig = options.signature ?? receipt.signature;
  if (rawSig === undefined || rawSig === null || (typeof rawSig === "string" && !rawSig.trim())) {
    return fail("missing_signature", computed, keyId, true);
  }
  const signature =
    options.signature instanceof Uint8Array && options.signature.length === 64
      ? Buffer.from(options.signature).toString("base64url")
      : rawSig;
  if (!isSignature(signature)) {
    return fail("invalid_signature_encoding", computed, keyId, true);
  }

  let trusted: Map<string, Uint8Array> | undefined;
  if (options.publicKey !== undefined && options.publicKey !== null) {
    try {
      const der = loadPublicKey(options.publicKey).export({ format: "der", type: "spki" });
      trusted = trustedKeys([der.subarray(-32)]);
    } catch {
      return fail("invalid_public_key", computed, keyId, true);
    }
  }

  const status = verifyL1({ ...receipt, signature }, trusted);
  if (status === "invalid_format") return fail("invalid_receipt", computed, keyId, true);
  if (status === "unknown_key") return fail("missing_public_key", computed, keyId, true);
  if (status !== "ok") return fail("invalid_signature", computed, keyId, true);

  return {
    valid: true,
    reason: "ok",
    receiptSha256: computed,
    keyId,
    signatureVerified: true,
    hashVerified: true,
  };
}
