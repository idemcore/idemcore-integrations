import assert from "node:assert/strict";
import { test } from "node:test";
import { receiptBlocks, stampNotionPage } from "../src/stamp.mjs";

test("receiptBlocks include the badge title and a public share link", () => {
  const shareId = "rshare_" + "ab".repeat(16);
  const { stamp, children } = receiptBlocks({
    receiptId: "rcpt_0123456789abcdef01234567",
    shareId,
    model: "demo",
  });
  assert.equal(children[0].type, "callout");
  assert.match(children[0].callout.rich_text[0].text.content, /verifiable receipt/);
  assert.equal(stamp.verifyUrl, `https://api.idemcore.net/v1/public/receipts/${shareId}`);
});

test("stampNotionPage PATCHes the page with a mocked fetch and a fake token", async () => {
  let seen;
  const result = await stampNotionPage({
    token: "secret_test_token_not_real",
    pageId: "11111111-2222-3333-4444-555555555555",
    receiptId: "rcpt_0123456789abcdef01234567",
  }, {
    fetch: async (url, init) => {
      seen = { url, init };
      return { ok: true, status: 200, text: async () => "{}", json: async () => ({}) };
    },
  });
  assert.equal(result.ok, true);
  assert.match(seen.url, /\/v1\/blocks\/11111111-2222-3333-4444-555555555555\/children$/);
  assert.equal(seen.init.method, "PATCH");
  assert.match(seen.init.headers.Authorization, /^Bearer secret_test_token_not_real$/);
  const body = JSON.parse(seen.init.body);
  assert.equal(body.children[0].type, "callout");
});

test("refuses to run without a token (does not invent one)", async () => {
  const prev = process.env.NOTION_TOKEN;
  delete process.env.NOTION_TOKEN;
  await assert.rejects(
    () => stampNotionPage({ pageId: "abc" }, { fetch: async () => ({ ok: true }) }),
    /NOTION_TOKEN is not set/,
  );
  if (prev !== undefined) process.env.NOTION_TOKEN = prev;
});
