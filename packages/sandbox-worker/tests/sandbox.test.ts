import { describe, expect, it } from "vitest";
import { handleRequest } from "../src/index";
import { canonicalJson, base64UrlDecode, utf8Bytes } from "../src/canonical";
import { SIGNING_DOMAIN, signingPayloadBytes } from "../src/receipt";
import { MAX_BODY_BYTES } from "../src/http";

type PrivateJwk = JsonWebKey & { d: string; x: string; kid: string };
type PublicJwk = JsonWebKey & { x: string; kid: string };

function asJwk(value: ArrayBuffer | JsonWebKey): JsonWebKey {
  if (value instanceof ArrayBuffer) {
    throw new Error("expected a JWK object");
  }
  return value;
}

async function ephemeralSigningSecret(): Promise<{ secret: string; publicJwk: PublicJwk; privateJwk: PrivateJwk }> {
  const pair = (await crypto.subtle.generateKey({ name: "Ed25519" }, true, [
    "sign",
    "verify",
  ])) as CryptoKeyPair;
  const privateJwk = asJwk(await crypto.subtle.exportKey("jwk", pair.privateKey)) as PrivateJwk;
  const publicJwk = asJwk(await crypto.subtle.exportKey("jwk", pair.publicKey)) as PublicJwk;
  const raw = base64UrlDecode(publicJwk.x ?? "");
  const digest = await crypto.subtle.digest("SHA-256", raw);
  const hex = [...new Uint8Array(digest)].map((b) => b.toString(16).padStart(2, "0")).join("");
  const kid = `ed25519:${hex.slice(0, 16)}`;
  privateJwk.kid = kid;
  publicJwk.kid = kid;
  return {
    secret: JSON.stringify({
      kty: "OKP",
      crv: "Ed25519",
      x: privateJwk.x,
      d: privateJwk.d,
      kid,
    }),
    publicJwk,
    privateJwk,
  };
}

function envWith(secret: string): Env {
  return { SANDBOX_SIGNING_KEY_JWK: secret };
}

async function call(
  path: string,
  init: RequestInit & { env: Env },
): Promise<Response> {
  const { env, ...rest } = init;
  return handleRequest(new Request(`https://sandbox.idemcore.net${path}`, rest), env);
}

function expectSandboxHeaders(response: Response): void {
  expect(response.headers.get("X-Idemcore-Sandbox")).toBe("true");
  expect(response.headers.get("X-Idemcore-Notice")).toBe("mock-response-not-live-inference");
  expect(response.headers.get("Cache-Control")).toBe("no-store");
  expect(response.headers.get("Access-Control-Allow-Origin")).toBe("*");
  expect(response.headers.get("Access-Control-Expose-Headers") ?? "").toContain("Idemcore-Receipt-Id");
}

describe("sandbox worker", () => {
  it("GET /v1/models returns the current sandbox model ids", async () => {
    const { secret } = await ephemeralSigningSecret();
    const response = await call("/v1/models", { method: "GET", env: envWith(secret) });
    expect(response.status).toBe(200);
    expectSandboxHeaders(response);
    const body = (await response.json()) as { object: string; data: Array<{ id: string; object: string }> };
    expect(body.object).toBe("list");
    expect(body.data.map((item) => item.id)).toEqual(["qwen3-30b-a3b-fp8", "qwen3-coder-30b-a3b-fp8", "qwen3-vl-30b-a3b-fp8", "gpt-oss-120b"]);
    expect(body.data.every((item) => item.object === "model")).toBe(true);
  });

  it("publishes the non-production public key without private parameter d", async () => {
    const { secret, publicJwk, privateJwk } = await ephemeralSigningSecret();
    for (const path of ["/v1/sandbox/public-key", "/.well-known/sandbox-jwks.json"]) {
      const response = await call(path, { method: "GET", env: envWith(secret) });
      expect(response.status).toBe(200);
      expectSandboxHeaders(response);
      const text = await response.text();
      expect(text).not.toContain(`"d"`);
      expect(text).not.toContain(privateJwk.d);
      const body = JSON.parse(text) as {
        sandbox: boolean;
        production: boolean;
        description: string;
        keys: Array<{ x: string; kid: string; d?: string }>;
      };
      expect(body.sandbox).toBe(true);
      expect(body.production).toBe(false);
      expect(body.description).toBe("idemcore-sandbox-test-v1");
      expect(body.keys).toHaveLength(1);
      expect(body.keys[0]?.d).toBeUndefined();
      expect(body.keys[0]?.x).toBe(publicJwk.x);
      expect(body.keys[0]?.kid).toMatch(/^ed25519:[0-9a-f]{16}$/);
    }
  });

  it("POST /v1/chat/completions default ok returns a signed r2 receipt", async () => {
    const { secret, publicJwk } = await ephemeralSigningSecret();
    const response = await call("/v1/chat/completions", {
      method: "POST",
      env: envWith(secret),
      headers: {
        "Content-Type": "application/json",
        Authorization: "Bearer idemcore_sandbox_demo",
      },
      body: JSON.stringify({
        model: "qwen3-30b-a3b-fp8",
        messages: [{ role: "user", content: "Name the three primary colours." }],
      }),
    });
    expect(response.status).toBe(200);
    expectSandboxHeaders(response);
    expect(response.headers.get("Idemcore-Receipt-Id")).toBe("rcpt_000000000000000000000000");
    const body = (await response.json()) as {
      id: string;
      object: string;
      model: string;
      choices: Array<{ message: { content: string } }>;
      idemcore: { receipt: Record<string, unknown> };
    };
    expect(body.id).toBe("chatcmpl-mock-0001");
    expect(body.object).toBe("chat.completion");
    expect(body.model).toBe("qwen3-30b-a3b-fp8");
    expect(body.choices[0]?.message.content).toBe("Red, green and blue.");
    const receipt = body.idemcore.receipt;
    expect(receipt.receipt_version).toBe("r2");
    expect(receipt.key_id).toBe(publicJwk.kid);
    expect(typeof receipt.signature).toBe("string");

    const pub = await crypto.subtle.importKey(
      "jwk",
      { kty: "OKP", crv: "Ed25519", x: publicJwk.x },
      { name: "Ed25519" },
      false,
      ["verify"],
    );
    const ok = await crypto.subtle.verify(
      { name: "Ed25519" },
      pub,
      base64UrlDecode(String(receipt.signature)),
      signingPayloadBytes(receipt),
    );
    expect(ok).toBe(true);

    const unsigned = { ...receipt };
    delete unsigned.signature;
    const payload = utf8Bytes(SIGNING_DOMAIN + canonicalJson(unsigned));
    const okAgain = await crypto.subtle.verify(
      { name: "Ed25519" },
      pub,
      base64UrlDecode(String(receipt.signature)),
      payload,
    );
    expect(okAgain).toBe(true);
  });

  it("covers the remaining X-Sandbox-Scenario cases and rejects unknown values", async () => {
    const { secret } = await ephemeralSigningSecret();
    const env = envWith(secret);
    const payload = JSON.stringify({
      model: "qwen3-coder-30b-a3b-fp8",
      messages: [{ role: "user", content: "ping" }],
    });

    const noReceipt = await call("/v1/chat/completions", {
      method: "POST",
      env,
      headers: { "Content-Type": "application/json", "X-Sandbox-Scenario": "no_receipt" },
      body: payload,
    });
    expect(noReceipt.status).toBe(200);
    expectSandboxHeaders(noReceipt);
    expect(noReceipt.headers.get("Idemcore-Receipt-Id")).toBeNull();
    const noReceiptBody = (await noReceipt.json()) as { idemcore?: unknown };
    expect(noReceiptBody.idemcore).toBeUndefined();

    const unauthorized = await call("/v1/chat/completions", {
      method: "POST",
      env,
      headers: { "Content-Type": "application/json", "X-Sandbox-Scenario": "unauthorized" },
      body: payload,
    });
    expect(unauthorized.status).toBe(401);
    expectSandboxHeaders(unauthorized);
    const unauthorizedBody = (await unauthorized.json()) as { error: { type: string } };
    expect(unauthorizedBody.error.type).toBe("authentication_error");

    const rateLimit = await call("/v1/chat/completions", {
      method: "POST",
      env,
      headers: { "Content-Type": "application/json", "X-Sandbox-Scenario": "rate_limit" },
      body: payload,
    });
    expect(rateLimit.status).toBe(429);
    expect(rateLimit.headers.get("Retry-After")).toBe("2");
    expectSandboxHeaders(rateLimit);

    const warming = await call("/v1/chat/completions", {
      method: "POST",
      env,
      headers: { "Content-Type": "application/json", "X-Sandbox-Scenario": "warming_up" },
      body: payload,
    });
    expect(warming.status).toBe(503);
    expect(warming.headers.get("Retry-After")).toBe("2");
    const warmingBody = (await warming.json()) as { error: { code?: string } };
    expect(warmingBody.error.code).toBe("warming_up");
    expectSandboxHeaders(warming);

    const invalid = await call("/v1/chat/completions", {
      method: "POST",
      env,
      headers: { "Content-Type": "application/json", "X-Sandbox-Scenario": "explode" },
      body: payload,
    });
    expect(invalid.status).toBe(400);
    expectSandboxHeaders(invalid);
  });

  it("rejects live ictk_ tokens with 400", async () => {
    const { secret } = await ephemeralSigningSecret();
    const env = envWith(secret);
    for (const authorization of ["Bearer ictk_live_example", "ictk_live_example", "Bearer ICTK_ABC"]) {
      const response = await call("/v1/chat/completions", {
        method: "POST",
        env,
        headers: { "Content-Type": "application/json", Authorization: authorization },
        body: JSON.stringify({ messages: [{ role: "user", content: "x" }] }),
      });
      expect(response.status).toBe(400);
      expectSandboxHeaders(response);
    }
  });

  it("enforces the 16 KB body limit from Content-Length and from actual bytes", async () => {
    const { secret } = await ephemeralSigningSecret();
    const env = envWith(secret);
    const tooBig = "x".repeat(MAX_BODY_BYTES + 1);

    const declared = await call("/v1/chat/completions", {
      method: "POST",
      env,
      headers: {
        "Content-Type": "application/json",
        "Content-Length": String(MAX_BODY_BYTES + 50),
      },
      body: "{}",
    });
    expect(declared.status).toBe(413);
    expectSandboxHeaders(declared);

    const actual = await call("/v1/chat/completions", {
      method: "POST",
      env,
      headers: { "Content-Type": "application/json" },
      body: tooBig,
    });
    expect(actual.status).toBe(413);
    expectSandboxHeaders(actual);
  });

  it("answers CORS preflight with sandbox headers", async () => {
    const { secret } = await ephemeralSigningSecret();
    const response = await call("/v1/chat/completions", {
      method: "OPTIONS",
      env: envWith(secret),
      headers: {
        Origin: "https://example.test",
        "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "authorization,content-type,x-sandbox-scenario",
      },
    });
    expect(response.status).toBe(204);
    expectSandboxHeaders(response);
    expect(response.headers.get("Access-Control-Allow-Headers") ?? "").toContain("Authorization");
    expect(response.headers.get("Access-Control-Allow-Headers") ?? "").toContain("X-Sandbox-Scenario");
  });

  it("GET /health describes the non-production mock", async () => {
    const { secret } = await ephemeralSigningSecret();
    const response = await call("/health", { method: "GET", env: envWith(secret) });
    expect(response.status).toBe(200);
    expectSandboxHeaders(response);
    const body = (await response.json()) as { sandbox: boolean; production: boolean };
    expect(body.sandbox).toBe(true);
    expect(body.production).toBe(false);
  });
});
