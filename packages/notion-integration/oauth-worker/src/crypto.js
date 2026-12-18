const STATE_TTL_MS = 10 * 60 * 1000;
const TOKEN_TTL_MS = 15 * 60 * 1000;
const COOKIE_STATE = "idemcore_notion_state";
const COOKIE_TOKEN = "idemcore_notion_tok";

function b64u(bytes) {
  let bin = "";
  const arr = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  for (const b of arr) bin += String.fromCharCode(b);
  return btoa(bin).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/g, "");
}

function b64uDecode(str) {
  const pad = str.length % 4 === 0 ? "" : "=".repeat(4 - (str.length % 4));
  const bin = atob(str.replace(/-/g, "+").replace(/_/g, "/") + pad);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

async function importHmacKey(secret) {
  return crypto.subtle.importKey(
    "raw",
    new TextEncoder().encode(secret),
    { name: "HMAC", hash: "SHA-256" },
    false,
    ["sign", "verify"],
  );
}

async function importAesKey(secret) {
  const hash = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(`idemcore-notion-cookie:${secret}`));
  return crypto.subtle.importKey("raw", hash, { name: "AES-GCM" }, false, ["encrypt", "decrypt"]);
}

export async function makeState(secret, now = Date.now()) {
  const nonce = b64u(crypto.getRandomValues(new Uint8Array(16)));
  const payload = `${now}.${nonce}`;
  const key = await importHmacKey(secret);
  const sig = b64u(await crypto.subtle.sign("HMAC", key, new TextEncoder().encode(payload)));
  return `${payload}.${sig}`;
}

export async function checkState(secret, state, now = Date.now()) {
  if (!state || typeof state !== "string") return false;
  const parts = state.split(".");
  if (parts.length !== 3) return false;
  const [ts, nonce, sig] = parts;
  if (!ts || !nonce || !sig) return false;
  const issued = Number(ts);
  if (!Number.isFinite(issued) || now - issued > STATE_TTL_MS || issued > now + 60_000) return false;
  const key = await importHmacKey(secret);
  const expected = b64u(await crypto.subtle.sign("HMAC", key, new TextEncoder().encode(`${ts}.${nonce}`)));
  if (expected.length !== sig.length) return false;
  let ok = 0;
  for (let i = 0; i < expected.length; i++) ok |= expected.charCodeAt(i) ^ sig.charCodeAt(i);
  return ok === 0;
}

export async function encryptToken(secret, token, now = Date.now()) {
  const key = await importAesKey(secret);
  const iv = crypto.getRandomValues(new Uint8Array(12));
  const payload = new TextEncoder().encode(JSON.stringify({ token, exp: now + TOKEN_TTL_MS }));
  const ct = new Uint8Array(await crypto.subtle.encrypt({ name: "AES-GCM", iv }, key, payload));
  return `${b64u(iv)}.${b64u(ct)}`;
}

export async function decryptToken(secret, blob, now = Date.now()) {
  if (!blob || typeof blob !== "string" || !blob.includes(".")) return null;
  const [ivs, cts] = blob.split(".");
  try {
    const key = await importAesKey(secret);
    const pt = await crypto.subtle.decrypt({ name: "AES-GCM", iv: b64uDecode(ivs) }, key, b64uDecode(cts));
    const data = JSON.parse(new TextDecoder().decode(pt));
    if (!data || typeof data.token !== "string" || data.exp < now) return null;
    return data.token;
  } catch {
    return null;
  }
}

export function cookie(name, value, { maxAge, httpOnly = true, secure = true, path = "/integrations/notion" } = {}) {
  const parts = [`${name}=${value}`, `Path=${path}`, "SameSite=Lax"];
  if (httpOnly) parts.push("HttpOnly");
  if (secure) parts.push("Secure");
  if (maxAge != null) parts.push(`Max-Age=${maxAge}`);
  return parts.join("; ");
}

export function clearCookie(name) {
  return cookie(name, "", { maxAge: 0 });
}

export function readCookie(request, name) {
  const header = request.headers.get("Cookie") || "";
  for (const part of header.split(";")) {
    const [k, ...rest] = part.trim().split("=");
    if (k === name) return rest.join("=");
  }
  return null;
}

export { STATE_TTL_MS, TOKEN_TTL_MS, COOKIE_STATE, COOKIE_TOKEN };
