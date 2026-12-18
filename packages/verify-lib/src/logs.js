/** Offline check of a public token log via the JS SDK. */
import { logDigests, parseLog } from "@idemcore/sdk";

const V2 = /^\s*FORMAT\s+idemcore-log\/v2\s*$/m;

/**
 * Checks a public token log.
 *
 * Format v1 logs: the log must parse, have positions and an ALL line, and when
 * `opts.chainDigest` (the receipt's `chain_digest`) is given, the SHA-256 chain
 * recomputed from the log must match it. Without a receipt digest only the
 * structure is checked; pair the log with its receipt (checkReceipt with
 * `logText`) for the full check.
 *
 * Format v2 logs (`FORMAT idemcore-log/v2`) are not checked here; they fail with
 * a note to use the open verifier `idemcore-verify` 0.4.0 or later.
 */
export async function checkTokenLog(text, opts = {}) {
  if (typeof text === "string" && V2.test(text)) {
    return {
      ok: false,
      format: "v2",
      positions: 0,
      errors: ["format v2 log: check it with the open verifier idemcore-verify 0.4.0 or later"],
    };
  }
  const errors = [];
  let parsed;
  try {
    parsed = parseLog(text);
  } catch (e) {
    return { ok: false, positions: 0, errors: [String(e?.message || e)] };
  }
  if (!parsed.lines.length) errors.push("log has no token positions");
  if (!parsed.all) errors.push("log has no ALL line");
  const digests = await logDigests(text);
  const expected = typeof opts.chainDigest === "string" ? opts.chainDigest.toLowerCase() : undefined;
  if (expected && digests.chain_digest !== expected) {
    errors.push("chain_digest does not match the log");
  }
  return {
    ok: errors.length === 0,
    format: "v1",
    checked: expected ? "chain_digest" : "structure",
    positions: digests.positions ?? parsed.lines.length,
    claimed: parsed.all,
    chain_digest: digests.chain_digest,
    errors,
  };
}

export function looksLikeTokenLog(text) {
  if (typeof text !== "string") return false;
  if (V2.test(text)) return true;
  const lines = text.split("\n").map((l) => l.trim()).filter((l) => l && !l.startsWith("#"));
  if (!lines.length) return false;
  const pos = /^\d+\s+\d+\s+[0-9a-fA-F]{16}\s+[0-9a-fA-F]{16}(\s+\S+)*$/;
  const all = /^ALL\s+[0-9a-fA-F]{16}$/;
  return lines.some((l) => pos.test(l) || all.test(l));
}
