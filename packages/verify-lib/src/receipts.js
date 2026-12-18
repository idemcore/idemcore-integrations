/** Offline receipt checks using the public SDK's verifyReceipt. */
import { importKeySet, verifyReceipt, DEFAULT_TRUSTED_KEYS } from "@idemcore/sdk";

export async function loadTrustedKeys(spec, { source = "provided" } = {}) {
  if (spec == null) return importKeySet(DEFAULT_TRUSTED_KEYS, "bundled");
  return importKeySet(spec, source);
}

function levelSummary(result) {
  const levels = {};
  for (const [name, lvl] of Object.entries(result.levels || {})) {
    levels[name] = { ok: Boolean(lvl.ok), errors: lvl.errors || [] };
  }
  return levels;
}

export async function checkReceipt(receipt, opts = {}) {
  const keys = opts.keys;
  const result = await verifyReceipt(receipt, {
    keys,
    logText: opts.logText,
    messages: opts.messages,
    salt: opts.salt,
    outputText: opts.outputText,
    outputTokenIds: opts.outputTokenIds,
    checkSignature: opts.checkSignature,
  });
  return {
    ok: Boolean(result.ok),
    receipt_id: receipt.receipt_id,
    receipt_version: receipt.receipt_version,
    model: receipt.model_id,
    key_id: receipt.key_id,
    issued_at: receipt.issued_at,
    levels: levelSummary(result),
    errors: Object.values(result.levels || {}).flatMap((lvl) => lvl.errors || []),
  };
}

export function receiptHeadline(receipt, verification) {
  return {
    valid: Boolean(verification?.ok),
    model: receipt?.model_id ?? null,
    key_id: receipt?.key_id ?? null,
    issued_at: receipt?.issued_at ?? null,
    receipt_id: receipt?.receipt_id ?? null,
    receipt_version: receipt?.receipt_version ?? null,
    errors: verification?.errors ?? [],
    levels: verification?.levels ?? {},
  };
}
