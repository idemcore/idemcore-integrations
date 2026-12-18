/**
 * Portkey helpers: HTTP feedback client (POST /v1/feedback), in-memory fallback logger, trace ids.
 * Uses the built-in global fetch (Node >= 18); zero runtime dependencies.
 */
import { randomUUID } from "node:crypto";

export const DEFAULT_PORTKEY_GATEWAY_URL = "https://api.portkey.ai/v1";

export type FetchLike = (url: string, init?: RequestInit) => Promise<Response>;

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/** Deep-copy a recorded value into plain JSON-compatible data. */
export function plain(value: unknown): unknown {
  if (value instanceof Uint8Array) return new TextDecoder().decode(value);
  if (Array.isArray(value)) return value.map((v) => plain(v));
  if (value instanceof Date) return value.toISOString();
  if (isRecord(value)) {
    const out: Record<string, unknown> = {};
    for (const [k, v] of Object.entries(value)) out[k] = plain(v);
    return out;
  }
  if (typeof value === "bigint") return value.toString();
  if (typeof value === "function" || typeof value === "symbol") return String(value);
  return value;
}

export function isCallable(obj: unknown, method: string): boolean {
  return isRecord(obj) || typeof obj === "object"
    ? typeof (obj as Record<string, unknown> | null)?.[method] === "function"
    : false;
}

/** Call obj.method when it exists; return [calledOk, result] (result may be a promise). */
export function safeCall(obj: unknown, method: string, ...args: unknown[]): [boolean, unknown] {
  if (!isCallable(obj, method)) return [false, null];
  try {
    const fn = (obj as Record<string, (...a: unknown[]) => unknown>)[method]!;
    return [true, fn.apply(obj, args)];
  } catch {
    return [false, null];
  }
}

let counter = 0;
function nextId(prefix: string): string {
  counter += 1;
  return prefix + "-" + counter;
}

/** Return a new random Portkey trace id. */
export function newTraceId(): string {
  return randomUUID();
}

export type PortkeyLogEntry = Record<string, unknown>;

/**
 * In-memory replacement for a Portkey logger or feedback sink.
 *
 * Keeps log entries in memory so offline and unit tests run without network access.
 * Each entry holds the Portkey metadata, the feedback record with the
 * `idemcore_receipt_verified` value (1 or 0), the optional redacted
 * `receipts/<sha256>.json` payload, and the trace id when known.
 */
export class FallbackPortkeyLogger {
  private readonly stored: PortkeyLogEntry[] = [];

  /** Store a log entry and return its id. */
  log(entry: PortkeyLogEntry = {}): string {
    const body = (plain(isRecord(entry) ? entry : { value: entry }) ?? {}) as PortkeyLogEntry;
    if (typeof body.id !== "string") body.id = nextId("portkey-log");
    if (typeof body.logged_at !== "string") body.logged_at = new Date().toISOString();
    this.stored.push(body);
    return String(body.id);
  }

  record(entry: PortkeyLogEntry = {}): string {
    return this.log(entry);
  }

  addFeedback(entry: PortkeyLogEntry = {}): string {
    return this.log(entry);
  }

  feedback(entry: PortkeyLogEntry = {}): string {
    return this.log(entry);
  }

  /** Copies of every stored entry. */
  get entries(): PortkeyLogEntry[] {
    return plain(this.stored) as PortkeyLogEntry[];
  }

  get logs(): PortkeyLogEntry[] {
    return this.entries;
  }

  /** Metadata of every stored entry. */
  get metadata(): Array<Record<string, unknown>> {
    return this.entries.map((e) => (isRecord(e.metadata) ? { ...e.metadata } : {}));
  }

  /** Feedback record of every stored entry. */
  get feedbacks(): Array<Record<string, unknown>> {
    return this.entries.map((e) => (isRecord(e.feedback) ? { ...e.feedback } : {}));
  }

  /** Stored payloads keyed by `<entry id>/<path>`. */
  payloads(): Record<string, unknown> {
    const out: Record<string, unknown> = {};
    for (const e of this.entries) {
      if (isRecord(e.payloads)) {
        for (const [name, value] of Object.entries(e.payloads)) out[String(e.id) + "/" + name] = plain(value);
      }
    }
    return out;
  }

  get length(): number {
    return this.stored.length;
  }

  clear(): void {
    this.stored.length = 0;
  }

  toJSON(): { entries: PortkeyLogEntry[] } {
    return { entries: this.entries };
  }
}

export interface PortkeyFeedbackClientOptions {
  /** Portkey gateway base URL (default https://api.portkey.ai/v1). */
  gatewayUrl?: string;
  /** Full feedback endpoint URL (default `<gatewayUrl>/feedback`). */
  feedbackUrl?: string;
  /** Custom fetch implementation. Defaults to globalThis.fetch. */
  fetch?: FetchLike;
}

/**
 * HTTP client for the Portkey feedback endpoint (POST /v1/feedback).
 *
 * The Portkey API key is sent in the `x-portkey-api-key` request header and is
 * never placed in the feedback payload or metadata.
 */
export class PortkeyFeedbackClient {
  readonly gatewayUrl: string;
  readonly feedbackUrl: string;
  private readonly apiKey: string;
  private readonly fetchImpl: FetchLike | undefined;
  lastStatus: number | null = null;
  failures = 0;
  /** Posted feedback bodies (copies, without headers), useful for tests. */
  readonly posted: PortkeyLogEntry[] = [];

  constructor(apiKey?: string | null, options: PortkeyFeedbackClientOptions = {}) {
    this.apiKey = (apiKey ?? "").trim();
    // Keep the key out of JSON.stringify output if the client object itself is logged.
    Object.defineProperty(this, "apiKey", { enumerable: false });
    this.gatewayUrl = (options.gatewayUrl ?? DEFAULT_PORTKEY_GATEWAY_URL).replace(/\/+$/, "");
    this.feedbackUrl = options.feedbackUrl ?? this.gatewayUrl + "/feedback";
    this.fetchImpl = options.fetch ?? (globalThis.fetch as unknown as FetchLike | undefined);
  }

  private headers(): Record<string, string> {
    const headers: Record<string, string> = { "content-type": "application/json" };
    if (this.apiKey) headers["x-portkey-api-key"] = this.apiKey;
    return headers;
  }

  /** Build the Portkey /v1/feedback body from a recorded entry. */
  static feedbackPayload(entry: PortkeyLogEntry): Record<string, unknown> {
    let body: Record<string, unknown>;
    if (isRecord(entry.feedback)) {
      body = plain(entry.feedback) as Record<string, unknown>;
    } else {
      body = { value: 0, weight: 1.0, metadata: plain(isRecord(entry.metadata) ? entry.metadata : {}) };
      if (entry.trace_id) body.trace_id = entry.trace_id;
    }
    delete body["x-portkey-api-key"];
    return body;
  }

  /** Post feedback. Resolves to true on a 2xx response. */
  async log(entry: PortkeyLogEntry): Promise<boolean> {
    const body = PortkeyFeedbackClient.feedbackPayload(entry);
    if (!this.fetchImpl) {
      this.failures += 1;
      return false;
    }
    try {
      const res = await this.fetchImpl(this.feedbackUrl, {
        method: "POST",
        headers: this.headers(),
        body: JSON.stringify(body),
      });
      this.lastStatus = res.status;
      const ok = res.status >= 200 && res.status < 300;
      if (!ok) this.failures += 1;
      if (ok) this.posted.push(body);
      return ok;
    } catch {
      this.failures += 1;
      return false;
    }
  }

  record(entry: PortkeyLogEntry): Promise<boolean> {
    return this.log(entry);
  }

  addFeedback(entry: PortkeyLogEntry): Promise<boolean> {
    return this.log(entry);
  }

  toString(): string {
    return "PortkeyFeedbackClient(feedbackUrl=" + JSON.stringify(this.feedbackUrl) + ")";
  }
}
