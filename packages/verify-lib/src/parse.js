/** Classify files and parse receipt links documented by the public SDK. */

const RECEIPT_ID = /rcpt_[0-9a-f]{24}/i;
const SHARE_ID = /rshare_[0-9a-f]{32}/i;

export const PUBLIC_SHARE_BASE = "https://api.idemcore.net/v1/public/receipts";

export function isReceipt(obj) {
  return Boolean(
    obj &&
      typeof obj === "object" &&
      typeof obj.receipt_version === "string" &&
      typeof obj.receipt_id === "string" &&
      typeof obj.signature === "string" &&
      typeof obj.model_id === "string",
  );
}

export function unwrapReceipt(obj) {
  if (!obj || typeof obj !== "object") return null;
  if (isReceipt(obj)) return { receipt: obj, logText: obj.log_text || obj.logText || undefined };
  if (isReceipt(obj.receipt)) {
    return {
      receipt: obj.receipt,
      logText: obj.log_text || obj.logText || obj.log || undefined,
      salt: obj.salt ?? obj.idemcore_salt,
      messages: obj.messages,
      outputText: obj.output_text || obj.outputText || obj.text,
      publicJwk: obj.public_jwk || obj.publicJwk,
    };
  }
  if (obj.idemcore_receipt && isReceipt(obj.idemcore_receipt)) {
    return {
      receipt: obj.idemcore_receipt,
      logText: obj.log_text || obj.logText,
      salt: obj.idemcore_salt || obj.salt,
    };
  }
  return null;
}

export function isAuditBundle(obj) {
  if (!obj || typeof obj !== "object") return false;
  const ev = obj.events ?? obj.audit?.events;
  const roots = obj.roots ?? obj.audit?.roots;
  return (Array.isArray(ev) && ev.length > 0) || (Array.isArray(roots) && roots.length > 0);
}

export function auditFrom(obj) {
  if (obj?.audit && isAuditBundle(obj.audit)) return obj.audit;
  if (isAuditBundle(obj)) {
    return {
      events: obj.events || [],
      roots: obj.roots || [],
      receipts: obj.receipts || [],
    };
  }
  return null;
}

export function receiptsFrom(obj) {
  const out = [];
  const one = unwrapReceipt(obj);
  if (one) out.push(one);
  if (obj && typeof obj === "object" && obj.receipts) {
    const list = Array.isArray(obj.receipts) ? obj.receipts : Object.values(obj.receipts);
    for (const item of list) {
      const u = unwrapReceipt(item) || (isReceipt(item) ? { receipt: item } : null);
      if (u) out.push(u);
    }
  }
  // Audit bundles also carry receipts
  const audit = auditFrom(obj);
  if (audit?.receipts) {
    for (const item of audit.receipts) {
      const u = unwrapReceipt(item) || (isReceipt(item) ? { receipt: item } : null);
      if (u) out.push(u);
    }
  }
  return out;
}

export function parseReceiptLink(input) {
  const raw = String(input || "").trim();
  if (!raw) return { ok: false, error: "empty input" };

  // A bare public share id (rshare_ + 32 hex digits). This is not the receipt id.
  if (/^rshare_[0-9a-f]{32}$/i.test(raw)) {
    const shareId = raw.toLowerCase();
    return {
      ok: true,
      kind: "public-share",
      shareId,
      url: `https://api.idemcore.net/v1/public/receipts/${shareId}`,
      includeLog: true,
      needsKey: false,
    };
  }

  // A bare receipt id, as returned by the SDK (rcpt_ + 24 hex digits).
  // The documented GET requires receipts:read; callers should fall back to pasted JSON.
  if (/^rcpt_[0-9a-f]{24}$/i.test(raw)) {
    return {
      ok: true,
      kind: "receipt-id",
      receiptId: raw.toLowerCase(),
      url: `https://api.idemcore.net/v1/receipts/${raw.toLowerCase()}`,
      includeLog: false,
      needsKey: true,
    };
  }

  let url;
  try {
    url = new URL(raw);
  } catch {
    return { ok: false, error: "not a URL or receipt id" };
  }

  const path = url.pathname.replace(/\/+$/, "") + (url.search || "");
  const host = url.hostname.toLowerCase();
  const allowedHost =
    host === "api.idemcore.net" ||
    host === "idemcore.net" ||
    host === "www.idemcore.net";
  if (!allowedHost) {
    return { ok: false, error: "link host is not api.idemcore.net or idemcore.net" };
  }

  const pub = url.pathname.match(/\/v1\/public\/receipts\/(rshare_[0-9a-f]{32})(\/log)?\/?$/i);
  if (pub) {
    const shareId = pub[1].toLowerCase();
    const includeLog = Boolean(pub[2]);
    return {
      ok: true,
      kind: includeLog ? "public-share-log" : "public-share",
      shareId,
      includeLog: includeLog || true,
      needsKey: false,
      url: `https://api.idemcore.net/v1/public/receipts/${shareId}`,
    };
  }

  const pretty = url.pathname.match(/\/r\/(rshare_[0-9a-f]{32})\/?$/i);
  if (pretty) {
    const shareId = pretty[1].toLowerCase();
    return {
      ok: true,
      kind: "public-share",
      shareId,
      includeLog: true,
      needsKey: false,
      url: `https://api.idemcore.net/v1/public/receipts/${shareId}`,
    };
  }

  const shareParam = (url.searchParams.get("share") || url.searchParams.get("share_id") || "").toLowerCase();
  if (/^rshare_[0-9a-f]{32}$/.test(shareParam)) {
    return {
      ok: true,
      kind: "public-share",
      shareId: shareParam,
      includeLog: true,
      needsKey: false,
      url: `https://api.idemcore.net/v1/public/receipts/${shareParam}`,
    };
  }

  const m = url.pathname.match(/\/v1\/receipts\/(rcpt_[0-9a-f]{24})(\/log)?\/?$/i);
  if (m) {
    const receiptId = m[1].toLowerCase();
    const includeLog = Boolean(m[2]);
    return {
      ok: true,
      kind: includeLog ? "api-log" : "api-receipt",
      receiptId,
      includeLog,
      needsKey: true,
      url: `https://api.idemcore.net/v1/receipts/${receiptId}${includeLog ? "/log" : ""}`,
    };
  }

  const idInQuery = url.searchParams.get("receipt_id") || url.searchParams.get("receipt") || "";
  const idMatch = (idInQuery.match(RECEIPT_ID) || url.pathname.match(RECEIPT_ID) || url.hash.match(RECEIPT_ID));
  if (idMatch) {
    const receiptId = idMatch[0].toLowerCase();
    return {
      ok: true,
      kind: "receipt-id",
      receiptId,
      includeLog: false,
      needsKey: true,
      url: `https://api.idemcore.net/v1/receipts/${receiptId}`,
    };
  }

  // Generic JSON URL on an allowed host (for example a raw receipt file).
  if (url.protocol === "https:" || url.protocol === "http:") {
    return { ok: true, kind: "json-url", url: url.toString(), includeLog: false };
  }
  return { ok: false, error: "unrecognised receipt link" };
}

export function parseMaybeJson(text) {
  const s = String(text || "").trim();
  if (!s) return { ok: false, error: "empty" };
  if (s.startsWith("{") || s.startsWith("[")) {
    try {
      return { ok: true, value: JSON.parse(s) };
    } catch (e) {
      return { ok: false, error: `invalid JSON: ${e.message}` };
    }
  }
  return { ok: false, error: "not JSON" };
}

/** Collect public share links (and only those) from free text or a small JSON wrapper. */
export function extractPublicShareLinks(text) {
  const found = [];
  const seen = new Set();
  const consider = (value) => {
    const parsed = parseReceiptLink(String(value || "").trim());
    if (!parsed.ok) return;
    if (!String(parsed.kind || "").startsWith("public-share")) return;
    if (seen.has(parsed.url)) return;
    seen.add(parsed.url);
    found.push(parsed);
  };

  const json = parseMaybeJson(text);
  if (json.ok && json.value && typeof json.value === "object") {
    const v = json.value;
    if (Array.isArray(v)) {
      for (const el of v) {
        if (typeof el === "string") consider(el);
        else if (el && typeof el === "object") {
          for (const k of ["url", "share_url", "share", "href", "share_id"]) consider(el[k]);
        }
      }
    } else {
      for (const k of ["url", "share_url", "share", "href", "share_id"]) consider(v[k]);
    }
  }

  for (const line of String(text || "").split("\n")) {
    const s = line.trim();
    if (!s || s.startsWith("#")) continue;
    consider(s);
  }
  return found;
}
