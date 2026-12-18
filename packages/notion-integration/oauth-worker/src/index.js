/**
 * Notion OAuth + stamp worker.
 * Tokens are held only in a short-lived encrypted HttpOnly cookie. Nothing is stored in a database
 * or written to logs.
 */
import {
  makeState, checkState, encryptToken, decryptToken,
  cookie, clearCookie, readCookie,
  COOKIE_STATE, COOKIE_TOKEN, STATE_TTL_MS, TOKEN_TTL_MS,
} from "./crypto.js";
import { receiptBlocks, normalizePageId } from "./stamp.js";

const NOTION_AUTHORIZE = "https://api.notion.com/v1/oauth/authorize";
const NOTION_TOKEN = "https://api.notion.com/v1/oauth/token";
const NOTION_API = "https://api.notion.com/v1";
const NOTION_VERSION = "2022-06-28";

function json(status, body, headers = {}) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "content-type": "application/json; charset=utf-8", "cache-control": "no-store", ...headers },
  });
}

function html(status, body, headers = {}) {
  return new Response(body, {
    status,
    headers: { "content-type": "text/html; charset=utf-8", "cache-control": "no-store", ...headers },
  });
}

function redirect(location, headers = {}) {
  return new Response(null, { status: 302, headers: { location, "cache-control": "no-store", ...headers } });
}

function safeRedirectUri(env) {
  return env.NOTION_REDIRECT_URI || "";
}

function isConfigured(env) {
  return Boolean(env.NOTION_CLIENT_ID && env.NOTION_CLIENT_SECRET && env.OAUTH_COOKIE_SECRET && safeRedirectUri(env));
}

export function stampPageHtml({ signedIn, message, error } = {}) {
  const note = error
    ? `<p class="err">${escapeHtml(error)}</p>`
    : message
      ? `<p class="ok">${escapeHtml(message)}</p>`
      : "";
  const auth = signedIn
    ? `<p>Connected to Notion for a short time. Choose a page, then stamp it. Access expires in a few minutes and is not stored on the server.</p>`
    : `<p><a href="/integrations/notion/start">Connect Notion</a> to stamp a page with a verifiable receipt.</p>`;
  const form = signedIn
    ? `<form method="post" action="/integrations/notion/stamp">
        <label>Notion page URL or id <input name="pageId" required autocomplete="off"></label>
        <label>Receipt id <input name="receiptId" autocomplete="off"></label>
        <label>Public share id <input name="shareId" autocomplete="off" placeholder="rshare_…"></label>
        <label>Model <input name="model" autocomplete="off"></label>
        <label>Issued <input name="issuedAt" autocomplete="off"></label>
        <button type="submit">Stamp page</button>
      </form>`
    : "";
  return `<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex">
<title>Idemcore · Stamp a Notion page</title>
<style>
  body { font: 16px/1.45 system-ui, sans-serif; max-width: 36rem; margin: 2rem auto; padding: 0 1rem; color: #111; }
  label { display: block; margin: 0.75rem 0; }
  input { width: 100%; box-sizing: border-box; padding: 0.4rem; }
  .ok { color: #0a5; }
  .err { color: #a20; }
  a { color: #111; }
</style>
<h1>Stamp a Notion page</h1>
<p>Adds an “AI content with verifiable receipt” badge to a page you choose.</p>
${note}${auth}${form}
<p><a href="https://idemcore.net/docs">Docs</a> · <a href="https://idemcore.net/privacy">Privacy</a> · <a href="https://idemcore.net/terms">Terms</a></p>
</html>`;
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
}

async function exchangeCode(env, code, fetchFn = fetch) {
  const creds = btoa(`${env.NOTION_CLIENT_ID}:${env.NOTION_CLIENT_SECRET}`);
  const res = await fetchFn(NOTION_TOKEN, {
    method: "POST",
    headers: {
      Authorization: `Basic ${creds}`,
      "Content-Type": "application/json",
      "Notion-Version": NOTION_VERSION,
    },
    body: JSON.stringify({
      grant_type: "authorization_code",
      code,
      redirect_uri: safeRedirectUri(env),
    }),
  });
  const text = await res.text();
  if (!res.ok) {
    // Never include the body in logs; it can contain tokens in other error shapes.
    throw new Error(`Notion token exchange failed (${res.status})`);
  }
  let data;
  try { data = JSON.parse(text); } catch { throw new Error("Notion token exchange failed"); }
  if (!data.access_token) throw new Error("Notion token exchange failed");
  return data.access_token;
}

async function stampPage(token, fields, fetchFn = fetch) {
  const pageId = normalizePageId(fields.pageId);
  if (!pageId) throw new Error("Provide a valid Notion page URL or id.");
  const { children, stamp } = receiptBlocks(fields);
  const res = await fetchFn(`${NOTION_API}/blocks/${pageId}/children`, {
    method: "PATCH",
    headers: {
      Authorization: `Bearer ${token}`,
      "Content-Type": "application/json",
      "Notion-Version": NOTION_VERSION,
    },
    body: JSON.stringify({ children }),
  });
  if (!res.ok) {
    throw new Error(`Notion could not update the page (${res.status}).`);
  }
  return { ok: true, pageId, stamp };
}

export default {
  async fetch(request, env, ctx, deps = {}) {
    const fetchFn = deps.fetch || fetch;
    const url = new URL(request.url);
    const path = url.pathname.replace(/\/$/, "") || "/";

    if (path === "/health" || path === "/integrations/notion/health") {
      return json(200, { ok: true, service: "idemcore-notion-oauth", staging: env.ENVIRONMENT === "staging", configured: isConfigured(env) });
    }

    if (path === "/integrations/notion" && request.method === "GET") {
      const signedIn = Boolean(await decryptToken(env.OAUTH_COOKIE_SECRET || "", readCookie(request, COOKIE_TOKEN)));
      const message = url.searchParams.get("ok") ? "The receipt badge was added to the page." : "";
      const error = url.searchParams.get("error") ? "The stamp could not be completed. Connect Notion again and retry." : "";
      return html(200, stampPageHtml({ signedIn, message, error }));
    }

    if (path === "/integrations/notion/start" && request.method === "GET") {
      if (!isConfigured(env)) return json(503, { error: "Notion OAuth is not configured on this worker." });
      const state = await makeState(env.OAUTH_COOKIE_SECRET);
      const dest = new URL(NOTION_AUTHORIZE);
      dest.searchParams.set("client_id", env.NOTION_CLIENT_ID);
      dest.searchParams.set("response_type", "code");
      dest.searchParams.set("owner", "user");
      dest.searchParams.set("redirect_uri", safeRedirectUri(env));
      dest.searchParams.set("state", state);
      return redirect(dest.toString(), {
        "set-cookie": cookie(COOKIE_STATE, state, { maxAge: Math.floor(STATE_TTL_MS / 1000) }),
      });
    }

    if (path === "/integrations/notion/callback" && request.method === "GET") {
      if (!isConfigured(env)) return json(503, { error: "Notion OAuth is not configured on this worker." });
      const state = url.searchParams.get("state") || "";
      const code = url.searchParams.get("code") || "";
      const cookieState = readCookie(request, COOKIE_STATE);
      const stateOk = state && cookieState && state === cookieState && await checkState(env.OAUTH_COOKIE_SECRET, state);
      const headers = { "set-cookie": clearCookie(COOKIE_STATE) };
      if (!stateOk || !code) {
        return redirect("/integrations/notion?error=1", headers);
      }
      try {
        const access = await exchangeCode(env, code, fetchFn);
        const sealed = await encryptToken(env.OAUTH_COOKIE_SECRET, access);
        // Multiple Set-Cookie: append as headers API allows array via Headers
        const h = new Headers({ location: "/integrations/notion", "cache-control": "no-store" });
        h.append("set-cookie", clearCookie(COOKIE_STATE));
        h.append("set-cookie", cookie(COOKIE_TOKEN, sealed, { maxAge: Math.floor(TOKEN_TTL_MS / 1000) }));
        return new Response(null, { status: 302, headers: h });
      } catch {
        return redirect("/integrations/notion?error=1", headers);
      }
    }

    if (path === "/integrations/notion/stamp" && request.method === "POST") {
      const token = await decryptToken(env.OAUTH_COOKIE_SECRET || "", readCookie(request, COOKIE_TOKEN));
      if (!token) return redirect("/integrations/notion?error=1");
      const form = await request.formData();
      try {
        await stampPage(token, {
          pageId: form.get("pageId"),
          receiptId: form.get("receiptId"),
          shareId: form.get("shareId"),
          model: form.get("model"),
          issuedAt: form.get("issuedAt"),
        }, fetchFn);
        return redirect("/integrations/notion?ok=1");
      } catch {
        return redirect("/integrations/notion?error=1");
      }
    }

    return json(404, { error: "not found" });
  },
};

export { exchangeCode, stampPage, isConfigured };
