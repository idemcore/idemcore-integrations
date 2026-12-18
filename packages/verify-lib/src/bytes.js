/** Small byte helpers. The public SDK does not re-export all of these. */
const cryptoObj = globalThis.crypto;

export const utf8 = (s) => new TextEncoder().encode(s);

export function concat(...parts) {
  const n = parts.reduce((a, p) => a + p.length, 0);
  const out = new Uint8Array(n);
  let o = 0;
  for (const p of parts) {
    out.set(p, o);
    o += p.length;
  }
  return out;
}

export function hex(u) {
  return [...new Uint8Array(u)].map((b) => b.toString(16).padStart(2, "0")).join("");
}

export function unhex(s) {
  if (typeof s !== "string" || s.length % 2 !== 0 || !/^[0-9a-fA-F]*$/.test(s)) {
    throw new Error("not hex");
  }
  const out = new Uint8Array(s.length / 2);
  for (let i = 0; i < out.length; i++) out[i] = parseInt(s.slice(i * 2, i * 2 + 2), 16);
  return out;
}

export async function sha256(data) {
  const subtle = cryptoObj?.subtle;
  if (!subtle) throw new Error("WebCrypto is not available");
  return new Uint8Array(await subtle.digest("SHA-256", data));
}
