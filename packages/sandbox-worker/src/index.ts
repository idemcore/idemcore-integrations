/**
 * Non-production Idemcore API sandbox.
 * Returns deterministic mock OpenAI-compatible responses. Does not run a model,
 * does not keep a database, and does not log request bodies or auth headers.
 */
import { publicJwkFromSecret, publicKeyDocument } from "./keys";
import {
  MOCK_RECEIPT_ID,
  buildUnsignedReceipt,
  signReceipt,
} from "./receipt";
import {
  MAX_BODY_BYTES,
  errorBody,
  jsonResponse,
  looksLikeProdToken,
  readBodyWithLimit,
  sandboxHeaders,
} from "./http";

export const MODEL_IDS = ["qwen3-30b-a3b-fp8", "qwen3-coder-30b-a3b-fp8", "qwen3-vl-30b-a3b-fp8", "gpt-oss-120b"] as const;
export const DEFAULT_MODEL = MODEL_IDS[0];
export const MOCK_CONTENT = "Red, green and blue.";
export const SCENARIOS = ["ok", "no_receipt", "unauthorized", "rate_limit", "warming_up"] as const;

type Scenario = (typeof SCENARIOS)[number];

function modelsPayload() {
  return {
    object: "list",
    data: MODEL_IDS.map((id) => ({
      id,
      object: "model",
      created: 0,
      owned_by: "idemcore-sandbox",
    })),
  };
}

function healthPayload() {
  return {
    ok: true,
    sandbox: true,
    production: false,
    service: "idemcore-sandbox",
    notice: "Non-production mock sandbox. Responses are not live inference.",
    base_url: "https://sandbox.idemcore.net/v1",
  };
}

function parseScenario(header: string | null): { ok: true; scenario: Scenario } | { ok: false } {
  if (header === null || header.trim() === "") return { ok: true, scenario: "ok" };
  const value = header.trim();
  if ((SCENARIOS as readonly string[]).includes(value)) {
    return { ok: true, scenario: value as Scenario };
  }
  return { ok: false };
}

async function signingPublic(env: Env) {
  if (!env.SANDBOX_SIGNING_KEY_JWK) {
    throw new Error("signing key secret is not configured");
  }
  return publicJwkFromSecret(env.SANDBOX_SIGNING_KEY_JWK);
}

async function handleChat(request: Request, env: Env): Promise<Response> {
  const bodyRead = await readBodyWithLimit(request, MAX_BODY_BYTES);
  if (!bodyRead.ok) return bodyRead.response;

  const scenarioResult = parseScenario(request.headers.get("X-Sandbox-Scenario"));
  if (!scenarioResult.ok) {
    return jsonResponse(
      400,
      errorBody(
        "invalid_request_error",
        "Unknown X-Sandbox-Scenario. Use ok, no_receipt, unauthorized, rate_limit, or warming_up.",
      ),
    );
  }
  const scenario = scenarioResult.scenario;
  if (scenario === "unauthorized") {
    return jsonResponse(
      401,
      errorBody("authentication_error", "Sandbox scenario unauthorized: mock authentication failure."),
    );
  }
  if (scenario === "rate_limit") {
    return jsonResponse(
      429,
      errorBody("rate_limit_error", "Sandbox scenario rate_limit: mock rate limit."),
      { "Retry-After": "2" },
    );
  }
  if (scenario === "warming_up") {
    return jsonResponse(
      503,
      errorBody("service_unavailable", "Sandbox scenario warming_up: mock warm-up.", {
        code: "warming_up",
      }),
      { "Retry-After": "2" },
    );
  }

  let parsed: Record<string, unknown> = {};
  if (bodyRead.bytes.byteLength > 0) {
    try {
      const text = new TextDecoder().decode(bodyRead.bytes);
      const value = JSON.parse(text) as unknown;
      if (!value || typeof value !== "object" || Array.isArray(value)) {
        return jsonResponse(400, errorBody("invalid_request_error", "Request body must be a JSON object."));
      }
      parsed = value as Record<string, unknown>;
    } catch {
      return jsonResponse(400, errorBody("invalid_request_error", "Request body must be valid JSON."));
    }
  }

  if (parsed.stream === true) {
    return jsonResponse(
      400,
      errorBody("invalid_request_error", "The sandbox mock does not support stream=true."),
    );
  }

  let model: string = DEFAULT_MODEL;
  if (typeof parsed.model === "string" && parsed.model.length > 0) {
    if (!(MODEL_IDS as readonly string[]).includes(parsed.model)) {
      return jsonResponse(
        400,
        errorBody("invalid_request_error", "Unknown model. Use an id from GET /v1/models."),
      );
    }
    model = parsed.model;
  }

  const completion: Record<string, unknown> = {
    id: "chatcmpl-mock-0001",
    object: "chat.completion",
    created: 0,
    model,
    choices: [
      {
        index: 0,
        message: { role: "assistant", content: MOCK_CONTENT },
        finish_reason: "stop",
      },
    ],
    usage: {
      prompt_tokens: 8,
      completion_tokens: 5,
      total_tokens: 13,
    },
  };

  if (scenario === "no_receipt") {
    return jsonResponse(200, completion);
  }

  try {
    const publicJwk = await signingPublic(env);
    const unsigned = await buildUnsignedReceipt(model, publicJwk.x);
    const receipt = await signReceipt(unsigned, env.SANDBOX_SIGNING_KEY_JWK);
    completion.idemcore = { receipt };
    return jsonResponse(200, completion, { "Idemcore-Receipt-Id": MOCK_RECEIPT_ID });
  } catch {
    return jsonResponse(
      503,
      errorBody("service_unavailable", "Sandbox signing key is not configured."),
    );
  }
}

async function handlePublicKey(env: Env): Promise<Response> {
  try {
    const jwk = await signingPublic(env);
    const document = publicKeyDocument(jwk);
    return jsonResponse(200, document);
  } catch {
    return jsonResponse(
      503,
      errorBody("service_unavailable", "Sandbox signing key is not configured."),
    );
  }
}

export async function handleRequest(request: Request, env: Env): Promise<Response> {
  const url = new URL(request.url);
  const path = url.pathname.replace(/\/+$/, "") || "/";

  if (request.method === "OPTIONS") {
    return new Response(null, { status: 204, headers: sandboxHeaders() });
  }

  if (looksLikeProdToken(request.headers.get("Authorization"))) {
    return jsonResponse(
      400,
      errorBody(
        "invalid_request_error",
        "This sandbox rejects live Idemcore tokens. Use a placeholder such as Bearer idemcore_sandbox_demo, or omit Authorization.",
      ),
    );
  }

  if (request.method === "GET" && (path === "/" || path === "/health")) {
    return jsonResponse(200, healthPayload());
  }
  if (request.method === "GET" && path === "/v1/models") {
    return jsonResponse(200, modelsPayload());
  }
  if (
    request.method === "GET" &&
    (path === "/v1/sandbox/public-key" || path === "/.well-known/sandbox-jwks.json")
  ) {
    return handlePublicKey(env);
  }
  if (request.method === "POST" && path === "/v1/chat/completions") {
    return handleChat(request, env);
  }
  if (path === "/v1/chat/completions" && request.method !== "POST") {
    return jsonResponse(405, errorBody("invalid_request_error", "Use POST /v1/chat/completions."));
  }
  return jsonResponse(404, errorBody("not_found_error", "Unknown sandbox endpoint."));
}

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    try {
      const response = await handleRequest(request, env);
      console.log(
        JSON.stringify({
          message: "sandbox request",
          method: request.method,
          path: new URL(request.url).pathname,
          status: response.status,
        }),
      );
      return response;
    } catch {
      console.error(JSON.stringify({ message: "sandbox handler error" }));
      return jsonResponse(500, errorBody("server_error", "Sandbox handler error."));
    }
  },
} satisfies ExportedHandler<Env>;
