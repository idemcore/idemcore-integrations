#!/usr/bin/env node
/**
 * Generate a fresh non-production Ed25519 JWK for the sandbox Worker.
 * Prints the private JWK to stdout so it can be piped into `wrangler secret put`.
 * Do not commit the output.
 */
const pair = await crypto.subtle.generateKey({ name: "Ed25519" }, true, ["sign", "verify"]);
const privateJwk = await crypto.subtle.exportKey("jwk", pair.privateKey);
const publicJwk = await crypto.subtle.exportKey("jwk", pair.publicKey);
const b64 = publicJwk.x.replace(/-/g, "+").replace(/_/g, "/");
const padded = b64 + "===".slice((b64.length + 3) % 4);
const raw = Uint8Array.from(atob(padded), (c) => c.charCodeAt(0));
const digest = await crypto.subtle.digest("SHA-256", raw);
const hex = [...new Uint8Array(digest)].map((b) => b.toString(16).padStart(2, "0")).join("");
const kid = `ed25519:${hex.slice(0, 16)}`;
const out = {
  kty: "OKP",
  crv: "Ed25519",
  x: privateJwk.x,
  d: privateJwk.d,
  kid,
};
process.stdout.write(`${JSON.stringify(out)}\n`);
