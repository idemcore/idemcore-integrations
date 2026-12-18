/**
 * PostHog capture helpers: HTTP capture client (POST /capture/), in-memory fallback recorder,
 * duck-typed PostHog client dispatch, and event sanitization.
 * Uses the built-in global fetch (Node >= 18); zero runtime dependencies.
 */
import { randomUUID } from "node:crypto";
import { sanitizeMetadata, type SanitizeOptions } from "./recording.js";

export const DEFAULT_POSTHOG_HOST = "https://us.i.posthog.com";
export const AI_GENERATION_EVENT = "$ai_generation";

export type FetchLike = (url: string, init?: RequestInit) => Promise<Response>;

export type PostHogEvent = Record<string, unknown>;

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function env(name: string): string | undefined {
  const p = (globalThis as { process?: { env?: Record<string, string | undefined> } }).process;
  const v = p?.env?.[name];
  return v && v.trim() ? v : undefined;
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
  return (typeof obj === "object" && obj !== null) || typeof obj === "function"
    ? typeof (obj as Record<string, unknown>)[method] === "function"
    : false;
}

/** Return a new random identifier (trace or span id). */
export function newId(): string {
  return randomUUID();
}

/**
 * Return an event copy whose properties are scrubbed of secret-named keys, signature and
 * public key fields, and configured API key values. A top-level `api_key` auth field, when
 * present, is kept outside properties.
 */
export function sanitizeEvent(event: unknown, options: SanitizeOptions = {}): PostHogEvent {
  const src = plain(event);
  if (!isRecord(src)) return {};
  const out: PostHogEvent = { ...src };
  const props = out.properties;
  const cleaned = sanitizeMetadata(isRecord(props) ? { ...props } : {}, {
    dropSignature: options.dropSignature ?? true,
    ...(options.secrets !== undefined ? { secrets: options.secrets } : {}),
  });
  out.properties = isRecord(cleaned) ? cleaned : {};
  const secrets = options.secrets;
  if (secrets) {
    for (const key of Object.keys(out)) {
      if (key === "properties" || key === "api_key") continue;
      const v = out[key];
      if (typeof v === "string") {
        let s = v;
        for (const secret of secrets) {
          if (typeof secret === "string" && secret.trim().length >= 4 && s.includes(secret.trim())) {
            s = s.split(secret.trim()).join("[redacted]");
          }
        }
        out[key] = s;
      }
    }
  }
  return out;
}

let counter = 0;

function normalizeCaptureArgs(
  opening: unknown,
  second: unknown,
  third: unknown,
): PostHogEvent {
  if (isRecord(opening) && !Array.isArray(opening) && ("event" in opening || "properties" in opening || "distinctId" in opening || "distinct_id" in opening)) {
    const rec = plain(opening) as PostHogEvent;
    const distinct = rec.distinctId ?? rec.distinct_id ?? null;
    return {
      ...rec,
      event: typeof rec.event === "string" && rec.event ? rec.event : AI_GENERATION_EVENT,
      distinct_id: distinct,
      properties: isRecord(rec.properties) ? rec.properties : {},
    };
  }
  // Positional form capture(distinctId, event, properties), or capture(event) with an $-event name.
  if (typeof opening === "string" && opening.startsWith("$") && second === undefined) {
    return { event: opening, distinct_id: null, properties: isRecord(third) ? plain(third) : {} };
  }
  return {
    event: typeof second === "string" && second ? second : AI_GENERATION_EVENT,
    distinct_id: opening ?? null,
    properties: isRecord(third) ? (plain(third) as Record<string, unknown>) : {},
  };
}

/**
 * In-memory replacement for a PostHog client.
 *
 * Keeps $ai_generation events in memory so offline and unit tests run without the
 * posthog SDK and without network access. Accepts the PostHog JS SDK object form
 * capture({ distinctId, event, properties }), the positional form
 * capture(distinctId, event, properties), or a whole event mapping.
 */
export class FallbackPostHogRecorder {
  private readonly stored: PostHogEvent[] = [];

  capture(opening?: unknown, second?: unknown, third?: unknown): string {
    const record = normalizeCaptureArgs(opening, second, third);
    delete record.distinctId;
    if (typeof record.id !== "string") {
      counter += 1;
      record.id = "posthog-event-" + counter;
    }
    if (typeof record.captured_at !== "string") record.captured_at = new Date().toISOString();
    this.stored.push(record);
    return String(record.id);
  }

  record(opening?: unknown, second?: unknown, third?: unknown): string {
    return this.capture(opening, second, third);
  }

  captureEvent(event: PostHogEvent): string {
    return this.capture(event);
  }

  /** Copies of every stored event. */
  get events(): PostHogEvent[] {
    return plain(this.stored) as PostHogEvent[];
  }

  /** Properties of every stored event. */
  get properties(): Array<Record<string, unknown>> {
    return this.events.map((e) => (isRecord(e.properties) ? { ...e.properties } : {}));
  }

  /** Stored receipts/<sha256>.json payloads keyed by `<event id>/<path>`. */
  payloads(): Record<string, unknown> {
    const out: Record<string, unknown> = {};
    for (const e of this.events) {
      if (!isRecord(e.properties)) continue;
      for (const [name, value] of Object.entries(e.properties)) {
        if (name.startsWith("receipts/")) out[String(e.id) + "/" + name] = plain(value);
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

  toJSON(): { events: PostHogEvent[] } {
    return { events: this.events };
  }
}

export interface PostHogCaptureClientOptions {
  /** PostHog host (default POSTHOG_HOST or https://us.i.posthog.com). */
  host?: string;
  /** Full capture endpoint URL (default `<host>/capture/`). */
  captureUrl?: string;
  /** Custom fetch implementation. Defaults to globalThis.fetch. */
  fetch?: FetchLike;
  /** Extra literal secret strings to scrub from event properties. */
  secrets?: Iterable<string>;
}

/**
 * HTTP client posting events to the PostHog capture endpoint (POST /capture/).
 *
 * The PostHog project key is sent as the top-level `api_key` field of the capture
 * body (the PostHog capture authentication field) and is never placed inside event
 * properties, metadata, or logs.
 */
export class PostHogCaptureClient {
  readonly host: string;
  readonly captureUrl: string;
  private readonly apiKey: string;
  private readonly fetchImpl: FetchLike | undefined;
  private readonly extraSecrets: string[];
  lastStatus: number | null = null;
  failures = 0;
  /** Posted capture bodies (copies, with api_key removed), useful for tests. */
  readonly posted: PostHogEvent[] = [];

  constructor(apiKey?: string | null, options: PostHogCaptureClientOptions = {}) {
    this.apiKey = (apiKey ?? env("POSTHOG_API_KEY") ?? "").trim();
    // Keep the key out of JSON.stringify output if the client object itself is logged.
    Object.defineProperty(this, "apiKey", { enumerable: false });
    this.host = (options.host ?? env("POSTHOG_HOST") ?? DEFAULT_POSTHOG_HOST).replace(/\/+$/, "");
    this.captureUrl = options.captureUrl ?? this.host + "/capture/";
    this.fetchImpl = options.fetch ?? (globalThis.fetch as unknown as FetchLike | undefined);
    this.extraSecrets = [...(options.secrets ?? [])].filter((s) => typeof s === "string");
    Object.defineProperty(this, "extraSecrets", { enumerable: false });
    Object.defineProperty(this, "fetchImpl", { enumerable: false });
  }

  private secrets(): string[] {
    return [...this.extraSecrets, ...(this.apiKey ? [this.apiKey] : [])];
  }

  /** Build the PostHog /capture/ body from an event. */
  captureBody(event: PostHogEvent): PostHogEvent {
    const clean = sanitizeEvent(event, { secrets: this.secrets() });
    const props = isRecord(clean.properties) ? { ...clean.properties } : {};
    const body: PostHogEvent = {
      api_key: this.apiKey,
      event: typeof clean.event === "string" && clean.event ? clean.event : AI_GENERATION_EVENT,
      properties: props,
    };
    const distinct = clean.distinct_id;
    if (distinct !== undefined && distinct !== null) {
      body.distinct_id = distinct;
      if (props.distinct_id === undefined) props.distinct_id = distinct;
    }
    if (clean.timestamp) body.timestamp = clean.timestamp;
    delete props.api_key;
    return body;
  }

  /** Post one event. Resolves to true on a 2xx response. */
  async captureEvent(event: PostHogEvent): Promise<boolean> {
    const body = this.captureBody(event);
    if (!this.fetchImpl) {
      this.failures += 1;
      return false;
    }
    try {
      const res = await this.fetchImpl(this.captureUrl, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify(body),
      });
      this.lastStatus = res.status;
      const ok = res.status >= 200 && res.status < 300;
      if (!ok) this.failures += 1;
      if (ok) {
        const copy = { ...body };
        delete copy.api_key;
        this.posted.push(copy);
      }
      return ok;
    } catch {
      this.failures += 1;
      return false;
    }
  }

  /** PostHog-SDK-style capture: object form, positional form, or whole event. */
  async capture(opening?: unknown, second?: unknown, third?: unknown): Promise<boolean> {
    return this.captureEvent(normalizeCaptureArgs(opening, second, third));
  }

  record(event: PostHogEvent): Promise<boolean> {
    return this.captureEvent(event);
  }

  toString(): string {
    return "PostHogCaptureClient(captureUrl=" + JSON.stringify(this.captureUrl) + ")";
  }
}

export type PostHogTargetKind = "http" | "recorder" | "sdk" | "callable" | "list" | "dict" | null;

/**
 * Send a $ai_generation event to a PostHog target.
 *
 * Supported targets: PostHogCaptureClient, FallbackPostHogRecorder, a duck-typed
 * PostHog client with capture() (object form `capture({ distinctId, event, properties })`
 * when capture takes one argument, otherwise the positional form
 * `capture(distinctId, event, properties)`), an object with captureEvent(), record(), or log(),
 * a plain array (the event is appended), a plain object collector (stored under "events"),
 * or a function. Returns the places written.
 */
export async function emitEvent(target: unknown, event: PostHogEvent): Promise<string[]> {
  if (target === null || target === undefined) return [];
  const snapshot = plain(event) as PostHogEvent;
  const props = isRecord(snapshot.properties) ? (snapshot.properties as Record<string, unknown>) : {};
  if (target instanceof PostHogCaptureClient) {
    return (await target.captureEvent(snapshot)) ? ["PostHogCaptureClient"] : [];
  }
  if (target instanceof FallbackPostHogRecorder) {
    target.capture(snapshot);
    return ["FallbackPostHogRecorder"];
  }
  if (Array.isArray(target)) {
    target.push(snapshot);
    return ["list"];
  }
  if (typeof target === "function") {
    try {
      await (target as (e: PostHogEvent) => unknown)(snapshot);
      return ["callable"];
    } catch {
      return [];
    }
  }
  if (isRecord(target)) {
    if (isCallable(target, "capture")) {
      const fn = (target as { capture: (...a: unknown[]) => unknown }).capture;
      try {
        let result: unknown;
        if (fn.length <= 1) {
          result = fn.call(target, {
            distinctId: snapshot.distinct_id ?? undefined,
            event: snapshot.event ?? AI_GENERATION_EVENT,
            properties: props,
          });
        } else {
          result = fn.call(target, snapshot.distinct_id ?? undefined, snapshot.event ?? AI_GENERATION_EVENT, props);
        }
        await result;
        return ["capture"];
      } catch {
        return [];
      }
    }
    for (const name of ["captureEvent", "capture_event", "recordEvent", "record_event", "record", "log"]) {
      if (!isCallable(target, name)) continue;
      try {
        await (target as Record<string, (e: PostHogEvent) => unknown>)[name]!.call(target, { ...snapshot });
        return [name];
      } catch {
        return [];
      }
    }
    if (!Array.isArray(target.events)) target.events = [];
    if (Array.isArray(target.events)) {
      (target.events as unknown[]).push(snapshot);
      return ["dict"];
    }
  }
  return [];
}

export function classifyTarget(target: unknown): PostHogTargetKind {
  if (target === null || target === undefined) return null;
  if (target instanceof PostHogCaptureClient) return "http";
  if (target instanceof FallbackPostHogRecorder) return "recorder";
  if (Array.isArray(target)) return "list";
  if (typeof target === "function") return "callable";
  if (isRecord(target)) {
    if (isCallable(target, "capture")) return "sdk";
    for (const name of ["captureEvent", "capture_event", "recordEvent", "record_event", "record", "log"]) {
      if (isCallable(target, name)) return "sdk";
    }
    return "dict";
  }
  return null;
}
