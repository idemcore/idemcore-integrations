/** Turn a file's text into a list of offline checks. */
import { auditFrom, isAuditBundle, parseMaybeJson, receiptsFrom } from "./parse.js";
import { checkReceipt } from "./receipts.js";
import { checkAuditBundle } from "./audit.js";
import { checkTokenLog, looksLikeTokenLog } from "./logs.js";

export async function inspectDocument(data, opts = {}) {
  const items = [];
  const keys = opts.keys;

  const receipts = receiptsFrom(data);
  const seen = new Set();
  for (const wrap of receipts) {
    const id = wrap.receipt.receipt_id;
    const sig = wrap.receipt.signature;
    const dedupe = `${id}:${sig}`;
    if (seen.has(dedupe)) continue;
    seen.add(dedupe);
    const verification = await checkReceipt(wrap.receipt, {
      keys,
      logText: wrap.logText || opts.logText,
      messages: wrap.messages || opts.messages,
      salt: wrap.salt || opts.salt,
      outputText: wrap.outputText,
    });
    items.push({ kind: "receipt", id, ok: verification.ok, details: verification });
  }

  const audit = auditFrom(data);
  if (audit) {
    const result = await checkAuditBundle(audit, keys);
    items.push({
      kind: "audit",
      id: "audit-bundle",
      ok: result.ok,
      details: result,
    });
  }

  return items;
}

export async function inspectText(text, opts = {}) {
  const json = parseMaybeJson(text);
  if (json.ok) {
    if (Array.isArray(json.value)) {
      const items = [];
      for (const el of json.value) {
        items.push(...(await inspectDocument(el, opts)));
      }
      return items;
    }
    return inspectDocument(json.value, opts);
  }

  // JSONL / NDJSON: one JSON object per non-empty line.
  const lines = String(text).split("\n");
  const objects = [];
  let jsonl = true;
  for (const line of lines) {
    const s = line.trim();
    if (!s) continue;
    if (!s.startsWith("{") && !s.startsWith("[")) {
      jsonl = false;
      break;
    }
    try {
      objects.push(JSON.parse(s));
    } catch {
      jsonl = false;
      break;
    }
  }
  if (jsonl && objects.length) {
    const items = [];
    for (const el of objects) items.push(...(await inspectDocument(el, opts)));
    return items;
  }

  if (looksLikeTokenLog(text)) {
    const result = await checkTokenLog(text);
    return [{ kind: "log", id: "token-log", ok: result.ok, details: result }];
  }

  return [{ kind: "unknown", id: "input", ok: false, details: { errors: [json.error || "unrecognised input"] } }];
}
