// SPDX-License-Identifier: Apache-2.0
// GENERATED FILE. Do not edit. Source: shared/receipt-verifier/receipt-l1.ts
// Regenerate with: python3 scripts/sync-receipt-verifier.py
/**
 * Offline L1 verification of Idemcore receipts (formats r1, r2 and r6-draft).
 * Follows the L1 rules of @idemcore/sdk 0.5.2, synchronously on node:crypto.
 */
import { createHash, createPublicKey, verify as cryptoVerify } from "node:crypto";

type Obj = Record<string, unknown>;
type Kind = "str" | "int";

export interface TrustedJwk {
  kty: string;
  crv: string;
  x: string;
  kid?: string;
}

/** Idemcore production receipt-signing public keys (public halves). */
export const DEFAULT_TRUSTED_KEYS: TrustedJwk[] = [
  { kty: "OKP", crv: "Ed25519", x: "AdQX-eipjpmqi4GDvqYHIep2Vb7l5Vas4xncNN453OY", kid: "ed25519:2fab59995ac55e4f" },
];

export const RECEIPT_VERSIONS: readonly string[] = Object.freeze(["r1", "r2", "r6-draft"]);
const R6_DRAFT = "r6-draft";
const LOG_V2 = "idemcore-log/v2";
const SIG_DOMAIN = "idemcore-receipt/r1\n";
const SPKI_PREFIX = "302a300506032b6570032100";

const HEX64 = /^[0-9a-f]{64}$/;
const HEX16 = /^[0-9a-f]{16}$/;
const KEY_ID = /^ed25519:[0-9a-f]{16}$/;
const SIGNATURE = /^[A-Za-z0-9_-]{86}$/;
const ISSUED = /^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(\.\d{1,6})?Z$/;
const ISSUED_PARTS = /^(\d{4})-(\d\d)-(\d\d)T(\d\d):(\d\d):(\d\d)/;
const LONE_SURROGATE = /[\ud800-\udbff](?![\udc00-\udfff])|(?<![\ud800-\udbff])[\udc00-\udfff]/;

const own = (o: object, k: string): boolean => Object.prototype.hasOwnProperty.call(o, k);
const isObj = (v: unknown): v is Obj => typeof v === "object" && v !== null && !Array.isArray(v);
const isSafeWhole = (v: unknown): v is number =>
  typeof v === "number" && Number.isFinite(v) && Math.floor(v) === v && Math.abs(v) <= 9007199254740991;
const matches = (re: RegExp, v: unknown): boolean => typeof v === "string" && re.test(v);

const COMMON: Record<string, Kind> = {
  receipt_version: "str", receipt_id: "str", issued_at: "str", tenant_id: "str", model_id: "str",
  weights_hash: "str", engine_build: "str", privacy: "str", prompt_hash: "str",
  params_hash: "str", decoding: "str", prompt_tokens: "int", output_tokens: "int",
  output_token_hash: "str", chain_digest: "str", log_ref: "str", key_id: "str", signature: "str",
};
const REQUIRED_R2: Record<string, Kind> = { ...COMMON, variant: "int", chain_check: "str", engine_version: "str" };
const REQUIRED_R1: Record<string, Kind> = { ...COMMON, seed: "int" };
const R1_LEGACY_COUNT = 2;
const REQUIRED_R6: Record<string, Kind> = {
  ...Object.fromEntries(Object.entries(COMMON).filter(([k]) => k !== "chain_digest")),
  variant: "int", engine_version: "str", log_format: "str", log_chain: "str",
};
const COMMITMENTS = ["input_commitment_sha256", "output_commitment_sha256", "output_tokens_sha256"];
const OPTIONAL = ["finish_reason", "request_id", "output_text_hash", ...COMMITMENTS];
const HASH_FIELDS = ["weights_hash", "prompt_hash", "params_hash", "output_token_hash"];
const ATTACHMENT_FIELDS = ["name", "sha256", "id", "bytes", "mime", "width", "height", "uploaded_at", "exif"];
const ATT_MIMES = ["image/jpeg", "image/png", "image/webp", "image/heic", "image/heif"];
const PRIVATE_MEMBERS = ["d", "p", "q", "dp", "dq", "qi", "oth", "k"];

function cmp(a: string, b: string): number {
  const A = Array.from(a);
  const B = Array.from(b);
  for (let i = 0; i < Math.min(A.length, B.length); i++) {
    const d = (A[i] as string).codePointAt(0)! - (B[i] as string).codePointAt(0)!;
    if (d) return d;
  }
  return A.length - B.length;
}

function str(s: string, path: string): string {
  if (LONE_SURROGATE.test(s)) throw new Error(path + ": string is not valid Unicode (lone surrogate)");
  return JSON.stringify(s);
}

function enc(v: unknown, path: string): string {
  if (v === null) return "null";
  if (typeof v === "boolean") return v ? "true" : "false";
  if (typeof v === "string") return str(v, path);
  if (typeof v === "number") {
    if (!isSafeWhole(v)) throw new Error(path + ": numbers must be whole and in the safe range");
    return String(v);
  }
  if (Array.isArray(v)) return "[" + v.map((x, i) => enc(x, path + "[" + i + "]")).join(",") + "]";
  if (typeof v === "object") {
    const o = v as Obj;
    const keys = Object.keys(o).filter((k) => o[k] !== undefined).sort(cmp);
    return "{" + keys.map((k) => str(k, path) + ":" + enc(o[k], path + "." + k)).join(",") + "}";
  }
  throw new Error(path + ": unsupported type");
}

function calendarOk(ts: string): boolean {
  const m = ISSUED_PARTS.exec(ts);
  if (!m) return false;
  const [y, mo, d, h, mi, s] = m.slice(1, 7).map(Number) as [number, number, number, number, number, number];
  if (y < 1 || mo < 1 || mo > 12 || d < 1) return false;
  const leap = y % 4 === 0 && (y % 100 !== 0 || y % 400 === 0);
  const days = [31, leap ? 29 : 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31][mo - 1] as number;
  return d <= days && h <= 23 && mi <= 59 && s <= 60;
}

function checkAttachment(it: unknown, at: string, errs: string[]): void {
  if (!isObj(it)) {
    errs.push(at + " must be an object");
    return;
  }
  if (!own(it, "name") || !own(it, "sha256") || Object.keys(it).some((k) => !ATTACHMENT_FIELDS.includes(k))) {
    errs.push(at + " must hold name and sha256, plus optional image fields");
    return;
  }
  if (typeof it.name !== "string") errs.push(at + ".name must be a string");
  if (!matches(HEX64, it.sha256)) errs.push(at + ".sha256 must be 64 lowercase hex");
  if (own(it, "id") && !matches(/^att_[0-9a-f]{24}$/, it.id)) errs.push(at + ".id must be att_ followed by 24 lowercase hex");
  for (const k of ["bytes", "width", "height"]) {
    const v = it[k];
    if (own(it, k) && (!isSafeWhole(v) || v < 1)) errs.push(at + "." + k + " must be a whole number of at least 1");
  }
  if (own(it, "mime") && (typeof it.mime !== "string" || !ATT_MIMES.includes(it.mime)))
    errs.push(at + ".mime is not a supported image format");
  if (own(it, "uploaded_at") && (typeof it.uploaded_at !== "string" || !ISSUED.test(it.uploaded_at) || !calendarOk(it.uploaded_at)))
    errs.push(at + ".uploaded_at must be RFC 3339 UTC (Z)");
  if (own(it, "exif")) {
    const e = it.exif;
    if (!isObj(e) || !Object.keys(e).length) {
      errs.push(at + ".exif must be a non-empty object");
      return;
    }
    for (const [k, x] of Object.entries(e)) {
      if (!["datetime_original", "make", "model"].includes(k)) errs.push(at + ".exif: unknown field " + k);
      else if (typeof x !== "string" || !x || x.length > 64) errs.push(at + ".exif." + k + " must be a string (max 64)");
    }
  }
}

export function checkFormat(r: unknown): string[] {
  if (!isObj(r)) return ["receipt is not an object"];
  const version = r.receipt_version;
  if (typeof version !== "string" || !RECEIPT_VERSIONS.includes(version))
    return ["unsupported receipt_version " + String(version)];
  const errs: string[] = [];
  const r6 = version === R6_DRAFT;
  const required = r6 ? REQUIRED_R6 : version === "r2" ? REQUIRED_R2 : REQUIRED_R1;
  for (const [k, t] of Object.entries(required)) {
    if (!own(r, k)) errs.push("missing field " + k);
    else if (t === "int" ? !isSafeWhole(r[k]) : typeof r[k] !== "string") errs.push("field " + k + " must be " + t);
  }
  const extra = Object.keys(r).filter((k) => !own(required, k) && !OPTIONAL.includes(k) && !(r6 && k === "attachments"));
  let chk = "chain_check";
  if (version === "r1") {
    const strs = extra.filter((k) => typeof r[k] === "string");
    for (const k of extra) if (!strs.includes(k)) errs.push("unknown field " + k);
    if (strs.length !== R1_LEGACY_COUNT)
      errs.push("r1 receipt must have " + R1_LEGACY_COUNT + " more string fields, found " + strs.length);
    chk = [...extra].sort().find((k) => matches(HEX16, r[k])) ?? "chain_check";
  } else {
    for (const k of extra) errs.push("unknown field " + k);
  }
  for (const k of OPTIONAL) if (own(r, k) && typeof r[k] !== "string") errs.push("field " + k + " must be str");
  if (errs.length) return errs;
  if (r6 && own(r, "attachments")) {
    const list = r.attachments;
    if (!Array.isArray(list) || list.length === 0) errs.push("field attachments must be a non-empty list");
    else list.forEach((it, i) => checkAttachment(it, "attachments[" + i + "]", errs));
    if (errs.length) return errs;
  }
  for (const k of [...HASH_FIELDS, r6 ? "log_chain" : "chain_digest"])
    if (!matches(HEX64, r[k])) errs.push(k + " must be 64 lowercase hex");
  if (r6 && r.log_format !== LOG_V2) errs.push("log_format must be " + LOG_V2);
  for (const k of ["output_text_hash", ...COMMITMENTS])
    if (own(r, k) && !matches(HEX64, r[k])) errs.push(k + " must be 64 lowercase hex");
  if (!r6 && !matches(HEX16, r[chk])) errs.push(chk + " must be 16 lowercase hex");
  if (!matches(KEY_ID, r.key_id)) errs.push("key_id must be ed25519: followed by 16 lowercase hex digits");
  if (!matches(SIGNATURE, r.signature)) errs.push("signature must be 86 base64url characters (64 bytes, no padding)");
  if (r.privacy !== "hash_only" && r.privacy !== "full") errs.push("privacy must be hash_only or full");
  if ((r.prompt_tokens as number) < 1 || (r.output_tokens as number) < 0) errs.push("token counts out of range");
  if (!matches(ISSUED, r.issued_at)) errs.push("issued_at must be RFC 3339 UTC (Z)");
  else if (!calendarOk(r.issued_at as string)) errs.push("issued_at is not a date and time that exist on the calendar");
  try {
    enc(r, "$");
  } catch (e) {
    errs.push((e as Error).message);
  }
  return errs;
}

export function signingPayload(r: Obj): Buffer {
  const { signature: _s, ...body } = r;
  return Buffer.from(SIG_DOMAIN + enc(body, "$"), "utf8");
}

export function isSignature(v: unknown): v is string {
  return matches(SIGNATURE, v);
}

export function keyIdFor(raw: Uint8Array): string {
  return "ed25519:" + createHash("sha256").update(raw).digest("hex").slice(0, 16);
}

function rawFromJwk(jwk: TrustedJwk): Buffer {
  if (!isObj(jwk)) throw new Error("not an Ed25519 public JWK");
  if (PRIVATE_MEMBERS.some((m) => own(jwk, m))) throw new Error("key object carries a private component");
  if (jwk.kty !== "OKP" || jwk.crv !== "Ed25519" || !matches(/^[A-Za-z0-9_-]*$/, jwk.x))
    throw new Error("not an Ed25519 public JWK");
  const raw = Buffer.from(jwk.x, "base64url");
  if (raw.length !== 32) throw new Error("Ed25519 public key must be 32 bytes");
  if (own(jwk, "kid") && jwk.kid !== keyIdFor(raw)) throw new Error("kid does not match the key bytes");
  return raw;
}

/** Trusted key set by key_id. Without an argument the bundled production keys apply; configured keys replace them. */
export function trustedKeys(rawKeys?: readonly Uint8Array[]): Map<string, Uint8Array> {
  const out = new Map<string, Uint8Array>();
  for (const raw of rawKeys ?? DEFAULT_TRUSTED_KEYS.map(rawFromJwk)) {
    if (raw.length !== 32) throw new Error("Ed25519 public key must be 32 bytes");
    out.set(keyIdFor(raw), raw);
  }
  return out;
}

export type L1Status = "ok" | "invalid_format" | "unknown_key" | "bad_signature";

export function verifyL1(r: unknown, keys?: ReadonlyMap<string, Uint8Array>): L1Status {
  try {
    if (checkFormat(r).length) return "invalid_format";
    const rc = r as Obj;
    const kid = rc.key_id as string;
    const raw = (keys ?? trustedKeys()).get(kid);
    if (!raw || keyIdFor(raw) !== kid) return "unknown_key";
    const sig = Buffer.from(rc.signature as string, "base64url");
    const pub = createPublicKey({
      key: Buffer.concat([Buffer.from(SPKI_PREFIX, "hex"), raw]),
      format: "der",
      type: "spki",
    });
    return sig.length === 64 && cryptoVerify(null, signingPayload(rc), pub, sig) ? "ok" : "bad_signature";
  } catch {
    return "invalid_format";
  }
}
