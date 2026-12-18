import assert from "node:assert/strict";
import { test } from "node:test";
import { makeState, checkState, encryptToken, decryptToken } from "../src/crypto.js";
import { normalizePageId, receiptBlocks } from "../src/stamp.js";
import worker, { stampPageHtml } from "../src/index.js";

const SECRET = "test-oauth-cookie-secret-not-real";
const env = {
  NOTION_CLIENT_ID: "client_test",
  NOTION_CLIENT_SECRET: "secret_test_not_real",
  NOTION_REDIRECT_URI: "https://notion-oauth-staging.example/integrations/notion/callback",
  OAUTH_COOKIE_SECRET: SECRET,
};

test("state is accepted only with a matching signature and a fresh timestamp", async () => {
  const state = await makeState(SECRET, 1_000_000);
  assert.equal(await checkState(SECRET, state, 1_000_000 + 1000), true);
  assert.equal(await checkState(SECRET, state, 1_000_000 + 11 * 60 * 1000), false);
  assert.equal(await checkState("other", state, 1_000_000 + 1000), false);
  assert.equal(await checkState(SECRET, state.slice(0, -1) + "x", 1_000_000 + 1000), false);
});

test("token cookie encrypts and expires", async () => {
  const blob = await encryptToken(SECRET, "ntn_fake_access_token", 5_000);
  assert.ok(!blob.includes("ntn_fake_access_token"));
  assert.equal(await decryptToken(SECRET, blob, 5_000 + 1000), "ntn_fake_access_token");
  assert.equal(await decryptToken(SECRET, blob, 5_000 + 16 * 60 * 1000), null);
  assert.equal(await decryptToken("wrong", blob, 5_000 + 1000), null);
});

test("normalizePageId accepts a bare id or a Notion URL", () => {
  assert.equal(normalizePageId("4185ae8419f380fa85ecc83481101102"), "4185ae84-19f3-80fa-85ec-c83481101102");
  assert.equal(
    normalizePageId("https://www.notion.so/Idemcore-stamp-test-4185ae8419f380fa85ecc83481101102"),
    "4185ae84-19f3-80fa-85ec-c83481101102",
  );
  assert.equal(normalizePageId("not-a-page"), "");
});

test("GET /integrations/notion/start redirects to Notion with a signed state", async () => {
  const res = await worker.fetch(new Request("https://example/integrations/notion/start"), env);
  assert.equal(res.status, 302);
  const loc = new URL(res.headers.get("location"));
  assert.equal(loc.origin + loc.pathname, "https://api.notion.com/v1/oauth/authorize");
  assert.equal(loc.searchParams.get("client_id"), "client_test");
  assert.equal(loc.searchParams.get("response_type"), "code");
  assert.equal(loc.searchParams.get("owner"), "user");
  assert.equal(loc.searchParams.get("redirect_uri"), env.NOTION_REDIRECT_URI);
  const state = loc.searchParams.get("state");
  assert.equal(await checkState(SECRET, state), true);
  const setCookie = res.headers.get("set-cookie");
  assert.match(setCookie, /idemcore_notion_state=/);
  assert.match(setCookie, /HttpOnly/i);
  assert.ok(!setCookie.includes(env.NOTION_CLIENT_SECRET));
});

test("callback rejects a mismatched state and does not call Notion", async () => {
  let called = 0;
  const state = await makeState(SECRET);
  const req = new Request(`https://example/integrations/notion/callback?code=abc&state=${state}`, {
    headers: { Cookie: `idemcore_notion_state=different` },
  });
  const res = await worker.fetch(req, env, undefined, { fetch: async () => { called++; return new Response("{}"); } });
  assert.equal(res.status, 302);
  assert.match(res.headers.get("location"), /error=1/);
  assert.equal(called, 0);
});

test("callback exchanges the code and sets an encrypted cookie, never echoing the token", async () => {
  const state = await makeState(SECRET);
  let seenAuth = "";
  const req = new Request(`https://example/integrations/notion/callback?code=abc&state=${encodeURIComponent(state)}`, {
    headers: { Cookie: `idemcore_notion_state=${state}` },
  });
  const res = await worker.fetch(req, env, undefined, {
    fetch: async (url, init) => {
      seenAuth = init.headers.Authorization;
      assert.match(url, /oauth\/token$/);
      const body = JSON.parse(init.body);
      assert.equal(body.grant_type, "authorization_code");
      assert.equal(body.code, "abc");
      assert.equal(body.redirect_uri, env.NOTION_REDIRECT_URI);
      return new Response(JSON.stringify({ access_token: "ntn_live_should_not_leak", token_type: "bearer" }), { status: 200 });
    },
  });
  assert.equal(res.status, 302);
  assert.equal(new URL(res.headers.get("location"), "https://example").pathname, "/integrations/notion");
  const cookies = [...res.headers.getSetCookie()];
  const tok = cookies.find((c) => c.startsWith("idemcore_notion_tok="));
  assert.ok(tok);
  assert.ok(!tok.includes("ntn_live_should_not_leak"));
  assert.match(tok, /HttpOnly/i);
  assert.ok(seenAuth.startsWith("Basic "));
  const body = await res.text();
  assert.ok(!body.includes("ntn_live_should_not_leak"));
});

test("stamp uses the cookie token and does not put it in the response", async () => {
  const { encryptToken } = await import("../src/crypto.js");
  const sealed = await encryptToken(SECRET, "ntn_stamp_token");
  const form = new FormData();
  form.set("pageId", "4185ae8419f380fa85ecc83481101102");
  form.set("receiptId", "rcpt_0123456789abcdef01234567");
  form.set("shareId", "rshare_0123456789abcdef0123456789abcdef");
  let patched;
  const req = new Request("https://example/integrations/notion/stamp", {
    method: "POST",
    headers: { Cookie: `idemcore_notion_tok=${sealed}` },
    body: form,
  });
  const res = await worker.fetch(req, env, undefined, {
    fetch: async (url, init) => {
      patched = { url, method: init.method, auth: init.headers.Authorization, body: JSON.parse(init.body) };
      return new Response("{}", { status: 200 });
    },
  });
  assert.equal(res.status, 302);
  assert.match(res.headers.get("location"), /ok=1/);
  assert.match(patched.url, /\/v1\/blocks\/4185ae84-19f3-80fa-85ec-c83481101102\/children$/);
  assert.equal(patched.method, "PATCH");
  assert.equal(patched.auth, "Bearer ntn_stamp_token");
  assert.equal(patched.body.children[0].type, "callout");
  const text = await res.text();
  assert.ok(!text.includes("ntn_stamp_token"));
});

test("stamp page copy uses outcome language and has no token placeholders leaked in the form", () => {
  const page = stampPageHtml({ signedIn: true });
  assert.match(page, /verifiable receipt/);
  assert.doesNotMatch(page, /ntn_|client_secret|OAUTH_COOKIE/);
});

test("receiptBlocks include a public share verify link", () => {
  const shareId = "rshare_" + "ab".repeat(16);
  const { stamp } = receiptBlocks({ receiptId: "rcpt_0123456789abcdef01234567", shareId, model: "demo" });
  assert.equal(stamp.verifyUrl, `https://api.idemcore.net/v1/public/receipts/${shareId}`);
});
