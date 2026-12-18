export function publicShareUrl(shareId) {
  if (!shareId) return null;
  const id = String(shareId).trim();
  if (/^rshare_[0-9a-f]{32}$/i.test(id)) {
    return `https://api.idemcore.net/v1/public/receipts/${id.toLowerCase()}`;
  }
  if (/^https:\/\/(api\.)?idemcore\.net\//i.test(id) && /rshare_[0-9a-f]{32}/i.test(id)) return id;
  return null;
}

export function formatStamp(opts = {}) {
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
  return { title: "AI content with verifiable receipt", receiptId, shareId, model, issuedAt, verifyUrl: link || null, lines };
}

export function receiptBlocks(info) {
  const s = formatStamp(info);
  const children = [
    {
      object: "block",
      type: "callout",
      callout: {
        icon: { type: "emoji", emoji: "🧾" },
        rich_text: [{ type: "text", text: { content: s.title } }],
        color: "gray_background",
      },
    },
    {
      object: "block",
      type: "paragraph",
      paragraph: {
        rich_text: s.lines.slice(1).map((line, i) => {
          const isLink = line.startsWith("Verify: http");
          const url = isLink ? line.slice("Verify: ".length) : null;
          return {
            type: "text",
            text: { content: (i ? " · " : "") + line, ...(url ? { link: { url } } : {}) },
          };
        }),
      },
    },
  ];
  return { stamp: s, children };
}

export function normalizePageId(raw) {
  if (!raw) return "";
  const s = String(raw).trim();
  const fromUrl = s.match(/([0-9a-f]{32})/i);
  const hex = (fromUrl ? fromUrl[1] : s.replace(/-/g, "")).toLowerCase();
  if (!/^[0-9a-f]{32}$/.test(hex)) return "";
  return `${hex.slice(0, 8)}-${hex.slice(8, 12)}-${hex.slice(12, 16)}-${hex.slice(16, 20)}-${hex.slice(20)}`;
}
