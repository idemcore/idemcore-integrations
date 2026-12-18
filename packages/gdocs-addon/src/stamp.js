/** Shared badge/stamp copy for Docs, Notion, and WordPress. */
function publicShareUrl(shareId) {
  if (!shareId) return null;
  const id = String(shareId).trim();
  const extracted = (id.match(/rshare_[0-9a-f]{32}/i) || [])[0];
  if (/^rshare_[0-9a-f]{32}$/i.test(id)) {
    return `https://idemcore.net/r/${id.toLowerCase()}`;
  }
  if (!extracted) return null;
  if (/^https:\/\/(api\.)?idemcore\.net\//i.test(id) || /^https:\/\/idemcore\.net\//i.test(id)) {
    return `https://idemcore.net/r/${extracted.toLowerCase()}`;
  }
  return null;
}

function stamp(opts = {}) {
  const receiptId = opts.receiptId || opts.receipt_id || "";
  const shareId = opts.shareId || opts.share_id || "";
  const model = opts.model || opts.model_id || "";
  const issuedAt = opts.issuedAt || opts.issued_at || "";
  const link = opts.verifyUrl || publicShareUrl(shareId) || (opts.link || "");
  const lines = ["AI content with verifiable receipt"];
  if (receiptId) lines.push(`Receipt: ${receiptId}`);
  if (model) lines.push(`Model: ${model}`);
  if (issuedAt) lines.push(`Issued: ${issuedAt}`);
  if (link) lines.push(`Verify: ${link}`);
  else lines.push("Verify: paste this receipt into the Idemcore browser extension or run the open verifier.");
  return {
    title: "AI content with verifiable receipt",
    receiptId,
    shareId,
    model,
    issuedAt,
    verifyUrl: link || null,
    text: lines.join(" · "),
    lines,
  };
}

module.exports = { stamp, publicShareUrl };
