import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";
const require = createRequire(import.meta.url);
const { stamp: formatStamp, publicShareUrl } = require("../../gdocs-addon/src/stamp.js");

const NOTION_API = "https://api.notion.com/v1";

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

export async function stampNotionPage(opts, deps = {}) {
  const token = opts.token || process.env.NOTION_TOKEN;
  const pageId = opts.pageId || process.env.NOTION_PAGE_ID;
  if (!token) throw new Error("NOTION_TOKEN is not set (this tool will not invent one).");
  if (!pageId) throw new Error("NOTION_PAGE_ID is not set.");
  const { children, stamp } = receiptBlocks(opts);
  const fetchFn = deps.fetch || globalThis.fetch;
  const res = await fetchFn(`${NOTION_API}/blocks/${pageId}/children`, {
    method: "PATCH",
    headers: {
      Authorization: `Bearer ${token}`,
      "Content-Type": "application/json",
      "Notion-Version": opts.notionVersion || process.env.NOTION_VERSION || "2022-06-28",
    },
    body: JSON.stringify({ children }),
  });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`Notion API ${res.status}: ${text.slice(0, 200)}`);
  }
  return { ok: true, stamp, pageId };
}

export { formatStamp, publicShareUrl };

async function main() {
  const result = await stampNotionPage({
    receiptId: process.env.RECEIPT_ID,
    shareId: process.env.SHARE_ID,
    model: process.env.MODEL,
    issuedAt: process.env.ISSUED_AT,
  });
  // Do not print tokens. Report only identifiers and stamp text.
  console.log(JSON.stringify({
    ok: result.ok,
    pageId: result.pageId,
    receiptId: result.stamp.receiptId,
    shareId: result.stamp.shareId,
    verifyUrl: result.stamp.verifyUrl,
    title: result.stamp.title,
  }));
}

const invoked = process.argv[1] && pathToFileURL(process.argv[1]).href === import.meta.url;
if (invoked) {
  main().catch((err) => {
    console.error(err.message || String(err));
    process.exit(1);
  });
}
