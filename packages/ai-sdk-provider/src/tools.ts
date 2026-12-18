// Tool-calling transport for the Idemcore chat API.
//
// The public @idemcore/sdk 0.3.x sends text-only {role, content} messages, so
// requests that carry tools, assistant tool calls or tool results are sent here
// with fetch, using the same base URL, key, headers and error types as the SDK.
// Requests without tools still go through the SDK client.
import { APIConnectionError, AuthenticationError, IdemcoreError, errorFrom } from "@idemcore/sdk";

export type WireToolCall = {
  id: string;
  type: "function";
  function: { name: string; arguments: string };
};

export type WireMessage =
  | { role: "system" | "user"; content: string }
  | { role: "assistant"; content: string | null; tool_calls?: WireToolCall[] }
  | { role: "tool"; tool_call_id: string; content: string };

export type WireTool = {
  type: "function";
  function: { name: string; description?: string; parameters: unknown; strict?: boolean };
};

export type WireToolChoice =
  | "auto"
  | "none"
  | "required"
  | { type: "function"; function: { name: string } };

export type TransportConfig = {
  apiKey?: string;
  baseURL?: string;
  timeout?: number;
  headers?: Record<string, string>;
  fetch?: typeof fetch;
};

const env = (k: string): string | undefined =>
  (globalThis as { process?: { env?: Record<string, string | undefined> } }).process?.env?.[k];

function headerObj(h: Headers): Record<string, string> {
  const o: Record<string, string> = {};
  h.forEach((v, k) => {
    o[k.toLowerCase()] = v;
  });
  return o;
}

export async function postChat(
  cfg: TransportConfig,
  body: Record<string, unknown>,
  signal?: AbortSignal,
): Promise<Response> {
  const apiKey = cfg.apiKey ?? env("IDEMCORE_API_KEY") ?? "";
  if (!apiKey) {
    throw new AuthenticationError("no API key: pass apiKey or set IDEMCORE_API_KEY", {
      type: "authentication_error",
    });
  }
  const base = (cfg.baseURL ?? env("IDEMCORE_BASE_URL") ?? "https://api.idemcore.net")
    .replace(/\/+$/, "")
    .replace(/\/v1$/, "");
  const f = cfg.fetch ?? globalThis.fetch;
  if (typeof f !== "function") {
    throw new IdemcoreError("no fetch implementation available (Node 18+ required)");
  }
  const headers: Record<string, string> = {
    Accept: body.stream ? "text/event-stream" : "application/json",
    ...(cfg.headers ?? {}),
    "X-Idemcore-Client": "idemcore-ai-sdk-provider",
    Authorization: `Bearer ${apiKey}`,
    "Content-Type": "application/json",
  };
  const ctl = new AbortController();
  const timer = setTimeout(() => ctl.abort(), cfg.timeout ?? 120_000);
  const onAbort = () => ctl.abort();
  signal?.addEventListener("abort", onAbort, { once: true });
  let res: Response;
  try {
    res = await f.call(globalThis, `${base}/v1/chat/completions`, {
      method: "POST",
      headers,
      body: JSON.stringify(body),
      signal: ctl.signal,
    });
  } catch (e) {
    if (signal?.aborted) throw e;
    throw new APIConnectionError(`connection failed: ${(e as Error)?.message ?? e}`, {
      type: "connection_error",
    });
  } finally {
    clearTimeout(timer);
    signal?.removeEventListener("abort", onAbort);
  }
  if (res.ok) return res;
  let payload: unknown = null;
  try {
    payload = await res.json();
  } catch {
    /* not JSON */
  }
  throw errorFrom(res.status, payload, headerObj(res.headers));
}

/** Parse an SSE body into JSON events (stops at `[DONE]`). */
export async function* sseEvents(res: Response): AsyncGenerator<Record<string, unknown>> {
  if (!res.body) throw new IdemcoreError("stream response has no body", { type: "server_error" });
  const reader = res.body.getReader();
  const dec = new TextDecoder();
  let buf = "";
  try {
    for (;;) {
      const { value, done } = await reader.read();
      if (value) buf += dec.decode(value, { stream: !done });
      let i: number;
      while ((i = buf.search(/\r?\n\r?\n/)) >= 0) {
        const block = buf.slice(0, i);
        buf = buf.slice(i).replace(/^\r?\n\r?\n/, "");
        const data = block
          .split(/\r?\n/)
          .filter((l) => l.startsWith("data:"))
          .map((l) => l.slice(5).replace(/^ /, ""))
          .join("\n");
        if (!data) continue; // comments such as ": keep-alive"
        if (data === "[DONE]") return;
        const ev = JSON.parse(data) as Record<string, unknown>;
        if (ev.error) throw errorFrom(null, ev, headerObj(res.headers));
        yield ev;
      }
      if (done) break;
    }
  } finally {
    reader.releaseLock?.();
  }
}
