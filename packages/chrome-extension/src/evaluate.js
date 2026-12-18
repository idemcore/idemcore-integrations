import {
  checkReceipt,
  inspectText,
  loadTrustedKeys,
  parseMaybeJson,
  parseReceiptLink,
  receiptHeadline,
  receiptsFrom,
  unwrapReceipt,
} from "@idemcore/verify-lib";

function parseKeys(text) {
  const s = String(text || "").trim();
  if (!s) return null;
  return JSON.parse(s);
}

export async function fetchLinkedReceipt(parsed, fetchImpl) {
  const fetchFn = fetchImpl || globalThis.fetch;
  const res = await fetchFn(parsed.url, { headers: { Accept: "application/json" } });
  if (!res.ok) {
    const publicShare = String(parsed.kind || "").startsWith("public-share") || parsed.needsKey === false;
    if (publicShare && (res.status === 404 || res.status === 401 || res.status === 403)) {
      throw new Error(
        "This public share was not found, has expired, or was revoked. Paste the receipt JSON instead. This extension does not send a key.",
      );
    }
    if (res.status === 401 || res.status === 403) {
      throw new Error(
        "This receipt URL requires an API key (GET /v1/receipts/{id} is documented as receipts:read). Paste the receipt JSON instead. This extension does not send a key.",
      );
    }
    throw new Error(`Could not fetch ${parsed.url} (HTTP ${res.status}). Paste the receipt JSON instead.`);
  }
  const data = await res.json();
  return data;
}

export async function evaluateInput(raw, opts = {}) {
  const text = String(raw || "").trim();
  if (!text) return { ok: false, error: "Paste a receipt JSON or a receipt link first." };

  let keys;
  try {
    keys = await loadTrustedKeys(parseKeys(opts.keysText), { source: opts.keysText ? "user" : "bundled" });
  } catch (e) {
    return { ok: false, error: `Could not read trusted keys: ${e.message}` };
  }

  const asJson = parseMaybeJson(text);
  if (asJson.ok) {
    const wraps = receiptsFrom(asJson.value);
    if (!wraps.length) {
      // Maybe the user pasted inspectable JSON that is an audit bundle only.
      const items = await inspectText(text, { keys });
      const useful = items.filter((i) => i.kind !== "unknown");
      if (!useful.length) return { ok: false, error: "No signed receipt was found in the pasted JSON." };
      const first = useful[0];
      return {
        ok: useful.every((i) => i.ok),
        items: useful,
        headline: first.kind === "receipt"
          ? first.details
          : { valid: first.ok, model: null, key_id: null, issued_at: null, receipt_id: first.id, errors: first.details?.errors || [] },
      };
    }
    const results = [];
    for (const wrap of wraps) {
      const verification = await checkReceipt(wrap.receipt, {
        keys,
        logText: wrap.logText,
        salt: wrap.salt,
        messages: wrap.messages,
        outputText: wrap.outputText,
      });
      results.push({ wrap, verification, headline: receiptHeadline(wrap.receipt, verification) });
    }
    return { ok: results.every((r) => r.verification.ok), results, headline: results[0].headline };
  }

  const link = parseReceiptLink(text);
  if (!link.ok) {
    return { ok: false, error: link.error || "Not valid JSON and not a recognised receipt link." };
  }
  let data;
  try {
    data = await fetchLinkedReceipt(link, opts.fetchImpl);
  } catch (e) {
    return { ok: false, error: e.message };
  }
  const wrap = unwrapReceipt(data) || (receiptsFrom(data)[0] ?? null);
  if (!wrap) return { ok: false, error: "The fetched document did not contain a signed receipt." };
  const verification = await checkReceipt(wrap.receipt, { keys, logText: wrap.logText });
  return { ok: verification.ok, headline: receiptHeadline(wrap.receipt, verification), verification };
}
