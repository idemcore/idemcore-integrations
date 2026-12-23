import { base64UrlDecode, bytesToHex, sha256Hex } from "./canonical";

export const SIGNING_SECRET_NAME = "SANDBOX_SIGNING_KEY_JWK";

export type PublicOkpJwk = {
  kty: "OKP";
  crv: "Ed25519";
  x: string;
  kid: string;
};

type PrivateOkpJwk = PublicOkpJwk & { d: string };

const PRIVATE_JWK_MEMBERS = ["d", "p", "q", "dp", "dq", "qi", "oth", "k"] as const;

export function keyIdFromRawPublic(rawPublic: Uint8Array): Promise<string> {
  return sha256Hex(rawPublic).then((hex) => `ed25519:${hex.slice(0, 16)}`);
}

export function parseSigningJwk(raw: string): PrivateOkpJwk {
  let parsed: unknown;
  try {
    parsed = JSON.parse(raw);
  } catch {
    throw new Error("signing key secret is not valid JSON");
  }
  if (!parsed || typeof parsed !== "object") {
    throw new Error("signing key secret must be a JWK object");
  }
  const jwk = parsed as Record<string, unknown>;
  if (jwk.kty !== "OKP" || jwk.crv !== "Ed25519") {
    throw new Error("signing key secret must be an Ed25519 OKP JWK");
  }
  if (typeof jwk.d !== "string" || typeof jwk.x !== "string") {
    throw new Error("signing key secret must include public and private JWK parameters");
  }
  const publicBytes = base64UrlDecode(jwk.x);
  if (publicBytes.length !== 32) {
    throw new Error("signing key public parameter must decode to 32 bytes");
  }
  return {
    kty: "OKP",
    crv: "Ed25519",
    x: jwk.x,
    d: jwk.d,
    kid: typeof jwk.kid === "string" ? jwk.kid : "",
  };
}

export async function importSigningKey(jwk: PrivateOkpJwk): Promise<CryptoKey> {
  return crypto.subtle.importKey(
    "jwk",
    { kty: "OKP", crv: "Ed25519", x: jwk.x, d: jwk.d, ext: true },
    { name: "Ed25519" },
    false,
    ["sign"],
  );
}

export async function publicJwkFromSecret(rawSecret: string): Promise<PublicOkpJwk> {
  const parsed = parseSigningJwk(rawSecret);
  const rawPublic = base64UrlDecode(parsed.x);
  const kid = await keyIdFromRawPublic(rawPublic);
  if (parsed.kid && parsed.kid !== kid) {
    throw new Error("signing key kid does not match the public key bytes");
  }
  return { kty: "OKP", crv: "Ed25519", x: parsed.x, kid };
}

export function publicKeyDocument(jwk: PublicOkpJwk): Record<string, unknown> {
  return {
    sandbox: true,
    production: false,
    description: "idemcore-sandbox-test-v1",
    notice: "Non-production test signing public key. Not a live Idemcore production key.",
    keys: [
      {
        kty: jwk.kty,
        crv: jwk.crv,
        x: jwk.x,
        kid: jwk.kid,
        use: "sig",
        alg: "EdDSA",
      },
    ],
  };
}

export function assertNoPrivateMaterial(value: unknown): void {
  const text = JSON.stringify(value);
  for (const member of PRIVATE_JWK_MEMBERS) {
    if (new RegExp(`"${member}"\\s*:`).test(text)) {
      throw new Error("public key document must not include private JWK parameters");
    }
  }
}

export function rawPublicFromX(x: string): Uint8Array {
  return base64UrlDecode(x);
}

export { bytesToHex };
