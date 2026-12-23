export const MAX_BODY_BYTES = 16 * 1024;
export const SANDBOX_HEADER = "X-Idemcore-Sandbox";
export const NOTICE_HEADER = "X-Idemcore-Notice";
export const NOTICE_VALUE = "mock-response-not-live-inference";

export const CORS_ALLOW_HEADERS = "Authorization, Content-Type, X-Sandbox-Scenario";
export const CORS_EXPOSE_HEADERS =
  "Idemcore-Receipt-Id, X-Idemcore-Sandbox, X-Idemcore-Notice, Retry-After";

export function sandboxHeaders(extra: Record<string, string> = {}): Headers {
  const headers = new Headers({
    "Cache-Control": "no-store",
    [SANDBOX_HEADER]: "true",
    [NOTICE_HEADER]: NOTICE_VALUE,
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
    "Access-Control-Allow-Headers": CORS_ALLOW_HEADERS,
    "Access-Control-Expose-Headers": CORS_EXPOSE_HEADERS,
    "Access-Control-Max-Age": "86400",
    ...extra,
  });
  return headers;
}

export function jsonResponse(
  status: number,
  body: unknown,
  extra: Record<string, string> = {},
): Response {
  const headers = sandboxHeaders({
    "Content-Type": "application/json; charset=utf-8",
    ...extra,
  });
  return new Response(JSON.stringify(body), { status, headers });
}

export function errorBody(
  type: string,
  message: string,
  extra: Record<string, unknown> = {},
): Record<string, unknown> {
  return { error: { type, message, ...extra } };
}

export function looksLikeProdToken(authorization: string | null): boolean {
  if (!authorization) return false;
  const trimmed = authorization.trim();
  const withoutBearer = trimmed.replace(/^bearer\s+/i, "").trim();
  return withoutBearer.toLowerCase().startsWith("ictk_") || trimmed.toLowerCase().startsWith("ictk_");
}

export async function readBodyWithLimit(
  request: Request,
  limit: number,
): Promise<{ ok: true; bytes: Uint8Array } | { ok: false; response: Response }> {
  const declared = request.headers.get("Content-Length");
  if (declared !== null && declared !== "") {
    const length = Number(declared);
    if (Number.isFinite(length) && length > limit) {
      return {
        ok: false,
        response: jsonResponse(
          413,
          errorBody("invalid_request_error", "Request body exceeds the 16 KB sandbox limit."),
        ),
      };
    }
  }
  if (!request.body) {
    return { ok: true, bytes: new Uint8Array() };
  }
  const reader = request.body.getReader();
  const chunks: Uint8Array[] = [];
  let total = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    if (!value) continue;
    total += value.byteLength;
    if (total > limit) {
      try {
        await reader.cancel();
      } catch {
        // Ignore cancel failures; the 413 response is enough.
      }
      return {
        ok: false,
        response: jsonResponse(
          413,
          errorBody("invalid_request_error", "Request body exceeds the 16 KB sandbox limit."),
        ),
      };
    }
    chunks.push(value);
  }
  const bytes = new Uint8Array(total);
  let offset = 0;
  for (const chunk of chunks) {
    bytes.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return { ok: true, bytes };
}
