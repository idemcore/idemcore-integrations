/**
 * Helicone logging helpers: HTTP manual logging client and in-memory fallback logger.
 * Uses the built-in global fetch (Node >= 18); zero runtime dependencies.
 */

export const DEFAULT_HELICONE_LOG_URL = "https://api.worker.helicone.ai/custom/v1/log";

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

export type HeliconeLogEntry = Record<string, unknown>;

/**
 * In-memory replacement for a Helicone logger.
 *
 * Keeps log entries in memory so offline and unit tests run without network access.
 * Each entry holds the Helicone custom properties, the `idemcore_receipt_verified` score,
 * the optional redacted `receipts/<sha256>.json` payload, and optional request/response data.
 */
export class FallbackHeliconeLogger {
  private readonly stored: HeliconeLogEntry[] = [];

  /** Store a log entry and return its id. */
  log(entry: HeliconeLogEntry = {}): string {
    const body = (plain(isRecord(entry) ? entry : { value: entry }) ?? {}) as HeliconeLogEntry;
    if (typeof body.id !== "string") body.id = nextId("helicone-log");
    if (typeof body.logged_at !== "string") body.logged_at = new Date().toISOString();
    this.stored.push(body);
    return String(body.id);
  }

  record(entry: HeliconeLogEntry = {}): string {
    return this.log(entry);
  }

  logRequest(entry: HeliconeLogEntry = {}): string {
    return this.log(entry);
  }

  /** Copies of every stored entry. */
  get entries(): HeliconeLogEntry[] {
    return plain(this.stored) as HeliconeLogEntry[];
  }

  get logs(): HeliconeLogEntry[] {
    return this.entries;
  }

  /** Custom properties of every stored entry. */
  get properties(): Array<Record<string, unknown>> {
    return this.entries.map((e) => (isRecord(e.properties) ? { ...e.properties } : {}));
  }

  /** Scores of every stored entry. */
  get scores(): Array<Record<string, unknown>> {
    return this.entries.map((e) => (isRecord(e.scores) ? { ...e.scores } : {}));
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

  toJSON(): { entries: HeliconeLogEntry[] } {
    return { entries: this.entries };
  }
}

export interface HeliconeLogClientOptions {
  /** Helicone manual logging endpoint (default https://api.worker.helicone.ai/custom/v1/log). */
  logUrl?: string;
  /** Custom fetch implementation. Defaults to globalThis.fetch. */
  fetch?: FetchLike;
}

/**
 * HTTP client for the Helicone manual (custom) logging endpoint.
 *
 * Posts log entries to `logUrl`. The Helicone API key is sent in the `Authorization`
 * request header and is never placed in the payload or in properties.
 */
export class HeliconeLogClient {
  readonly logUrl: string;
  private readonly apiKey: string;
  private readonly fetchImpl: FetchLike | undefined;
  lastStatus: number | null = null;
  failures = 0;
  /** Posted entries (copies, without headers), useful for tests. */
  private readonly posted: HeliconeLogEntry[] = [];

  constructor(apiKey?: string | null, options: HeliconeLogClientOptions = {}) {
    this.apiKey = (apiKey ?? "").trim();
    this.logUrl = options.logUrl ?? DEFAULT_HELICONE_LOG_URL;
    this.fetchImpl = options.fetch ?? (globalThis.fetch as unknown as FetchLike | undefined);
  }

  private headers(): Record<string, string> {
    const headers: Record<string, string> = { "content-type": "application/json" };
    if (this.apiKey) headers.authorization = "Bearer " + this.apiKey;
    return headers;
  }

  /** Post a log entry. Resolves to true on a 2xx response. */
  async log(entry: HeliconeLogEntry): Promise<boolean> {
    const body = plain(entry);
    if (!this.fetchImpl) {
      this.failures += 1;
      return false;
    }
    try {
      const res = await this.fetchImpl(this.logUrl, {
        method: "POST",
        headers: this.headers(),
        body: JSON.stringify(body),
      });
      this.lastStatus = res.status;
      const ok = res.status >= 200 && res.status < 300;
      if (!ok) this.failures += 1;
      return ok;
    } catch {
      this.failures += 1;
      return false;
    }
  }

  toString(): string {
    return "HeliconeLogClient(logUrl=" + JSON.stringify(this.logUrl) + ")";
  }
}
