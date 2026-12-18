/**
 * Duck-typed Sentry AI monitoring targets for @idemcore/sentry.
 *
 * The package never imports @sentry/node or @sentry/core. Targets are duck-typed:
 * - @sentry/node / @sentry/core v8+ style objects exposing
 *   startSpan({ op, name, attributes }, (span) => ...), addBreadcrumb({ category, message, level, data }),
 *   setContext(name, data), setTag(key, value), and optionally captureException / captureMessage.
 * - Older Sentry-style modules or scopes exposing startSpan(options) without a callback, or startTransaction.
 * - Plain Sentry-style spans exposing setAttribute / setAttributes / setData / setTag / setStatus.
 * - The in-memory {@link FallbackSentryHub} and the {@link NoOpSentryHub}.
 */
import { randomBytes } from "node:crypto";

export const GEN_AI_SYSTEM = "idemcore";
export const SPAN_OP = "gen_ai.chat";
export const BREADCRUMB_CATEGORY = "gen_ai.idemcore";
export const CONTEXT_NAME = "idemcore_receipt";

export type Dict = Record<string, unknown>;

export function isRecord(value: unknown): value is Dict {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

export function isCallable(obj: unknown, method: string): boolean {
  return ((typeof obj === "object" && obj !== null) || typeof obj === "function")
    ? typeof (obj as Dict)[method] === "function"
    : false;
}

export function plain<T = unknown>(value: unknown): T {
  if (value === undefined) return undefined as T;
  return JSON.parse(JSON.stringify(value)) as T;
}

function clone<T>(value: T): T {
  return value === undefined ? value : (JSON.parse(JSON.stringify(value)) as T);
}

/** Options passed to startSpan(...). */
export interface SentrySpanOptions {
  op?: string;
  name?: string;
  attributes?: Dict;
  [key: string]: unknown;
}

/** Breadcrumb passed to addBreadcrumb(...). */
export interface SentryBreadcrumb {
  category?: string;
  type?: string;
  message?: string;
  level?: string;
  data?: Dict;
  [key: string]: unknown;
}

function applyAttributes(target: Dict, attrs: unknown): void {
  if (!isRecord(attrs)) return;
  for (const [k, v] of Object.entries(attrs)) {
    if (v !== undefined) target[k] = clone(v);
  }
}

/** In-memory span that records attributes, tags, and status like a Sentry GenAI span. */
export class FallbackSentrySpan {
  op: string;
  name: string;
  readonly spanId: string;
  readonly traceId: string;
  attributes: Dict = {};
  tags: Dict = {};
  status: unknown = null;
  error: string | null = null;
  finished = false;

  constructor(op: string = SPAN_OP, name: string | null = null, attributes: Dict = {}) {
    this.op = op;
    this.name = name ?? op;
    this.spanId = randomBytes(8).toString("hex");
    this.traceId = randomBytes(16).toString("hex");
    applyAttributes(this.attributes, attributes);
  }

  /** Span data is the same store as attributes (Sentry v8 uses attributes). */
  get data(): Dict {
    return this.attributes;
  }

  setAttribute(key: string, value: unknown): this {
    if (value !== undefined) this.attributes[String(key)] = clone(value);
    return this;
  }

  setAttributes(attrs: Dict): this {
    applyAttributes(this.attributes, attrs);
    return this;
  }

  setData(key: string, value: unknown): this {
    return this.setAttribute(key, value);
  }

  setTag(key: string, value: unknown): this {
    this.tags[String(key)] = clone(value);
    return this;
  }

  setStatus(status: unknown): this {
    this.status = clone(status);
    return this;
  }

  getAttribute(key: string): unknown {
    return this.attributes[String(key)];
  }

  getData(key: string): unknown {
    return this.getAttribute(key);
  }

  updateName(name: string): this {
    this.name = String(name);
    return this;
  }

  end(): void {
    this.finished = true;
  }

  finish(): void {
    this.end();
  }

  spanContext(): { spanId: string; traceId: string; traceFlags: number } {
    return { spanId: this.spanId, traceId: this.traceId, traceFlags: 1 };
  }

  toJSON(): Dict {
    return clone({
      op: this.op,
      name: this.name,
      spanId: this.spanId,
      traceId: this.traceId,
      attributes: this.attributes,
      tags: this.tags,
      status: this.status,
      error: this.error,
      finished: this.finished,
    });
  }
}

/**
 * In-memory stand-in for @sentry/node / @sentry/core. Opens GenAI spans with startSpan(),
 * stores breadcrumbs, contexts, tags, and captured events, and never contacts Sentry.
 */
export class FallbackSentryHub {
  readonly spans: FallbackSentrySpan[] = [];
  readonly breadcrumbs: SentryBreadcrumb[] = [];
  readonly contexts: Dict = {};
  readonly tags: Dict = {};
  readonly captured: Array<{ kind: "exception" | "message"; value: unknown; level?: string }> = [];
  private readonly stack: FallbackSentrySpan[] = [];

  private open(options: SentrySpanOptions | string): FallbackSentrySpan {
    const opts: SentrySpanOptions = typeof options === "string" ? { name: options } : options ?? {};
    const span = new FallbackSentrySpan(
      typeof opts.op === "string" ? opts.op : SPAN_OP,
      typeof opts.name === "string" ? opts.name : null,
      isRecord(opts.attributes) ? opts.attributes : {},
    );
    this.spans.push(span);
    this.stack.push(span);
    return span;
  }

  private close(span: FallbackSentrySpan, err?: unknown): void {
    if (err !== undefined) span.error = err instanceof Error ? err.name : String(err);
    span.end();
    const i = this.stack.lastIndexOf(span);
    if (i >= 0) this.stack.splice(i, 1);
  }

  /**
   * Open a span. With a callback, runs callback(span) and ends the span when it returns
   * (or its promise settles). Without a callback, returns the started span.
   */
  startSpan<T>(options: SentrySpanOptions | string, callback?: (span: FallbackSentrySpan) => T): T | FallbackSentrySpan {
    const span = this.open(options);
    if (typeof callback !== "function") return span;
    let out: T;
    try {
      out = callback(span);
    } catch (err) {
      this.close(span, err);
      throw err;
    }
    if (out && typeof (out as { then?: unknown }).then === "function") {
      return (out as unknown as Promise<unknown>).then(
        (v) => {
          this.close(span);
          return v;
        },
        (err) => {
          this.close(span, err);
          throw err;
        },
      ) as T;
    }
    this.close(span);
    return out;
  }

  startInactiveSpan(options: SentrySpanOptions | string = {}): FallbackSentrySpan {
    return this.open(options);
  }

  startTransaction(options: SentrySpanOptions | string = {}): FallbackSentrySpan {
    return this.open(options);
  }

  getActiveSpan(): FallbackSentrySpan | null {
    return this.stack[this.stack.length - 1] ?? null;
  }

  getCurrentSpan(): FallbackSentrySpan | null {
    return this.getActiveSpan();
  }

  addBreadcrumb(breadcrumb: SentryBreadcrumb | string, hint?: unknown): void {
    void hint;
    const record: SentryBreadcrumb = typeof breadcrumb === "string" ? { message: breadcrumb } : clone(breadcrumb ?? {});
    this.breadcrumbs.push(record);
  }

  setContext(name: string, context: unknown): void {
    if (context === null || context === undefined) delete this.contexts[String(name)];
    else this.contexts[String(name)] = clone(context);
  }

  setTag(key: string, value: unknown): void {
    this.tags[String(key)] = clone(value);
  }

  setTags(tags: Dict): void {
    for (const [k, v] of Object.entries(tags ?? {})) this.setTag(k, v);
  }

  captureException(error: unknown, ..._rest: unknown[]): string {
    this.captured.push({ kind: "exception", value: error instanceof Error ? error.name + ": " + error.message : clone(error) });
    return randomBytes(16).toString("hex");
  }

  captureMessage(message: string, level?: unknown): string {
    const entry: { kind: "message"; value: unknown; level?: string } = { kind: "message", value: String(message) };
    if (typeof level === "string") entry.level = level;
    this.captured.push(entry);
    return randomBytes(16).toString("hex");
  }

  get lastSpan(): FallbackSentrySpan | null {
    return this.spans[this.spans.length - 1] ?? null;
  }

  get lastBreadcrumb(): SentryBreadcrumb | null {
    return this.breadcrumbs.length ? clone(this.breadcrumbs[this.breadcrumbs.length - 1] as SentryBreadcrumb) : null;
  }

  clear(): void {
    this.spans.length = 0;
    this.breadcrumbs.length = 0;
    this.captured.length = 0;
    this.stack.length = 0;
    for (const k of Object.keys(this.contexts)) delete this.contexts[k];
    for (const k of Object.keys(this.tags)) delete this.tags[k];
  }

  toJSON(): Dict {
    return clone({
      spans: this.spans.map((s) => s.toJSON()),
      breadcrumbs: this.breadcrumbs,
      contexts: this.contexts,
      tags: this.tags,
      captured: this.captured,
    });
  }
}

/** Disabled Sentry target: records and emits nothing. */
export class NoOpSentryHub {
  readonly enabled = false;

  startSpan<T>(_options: unknown, callback?: (span: null) => T): T | null {
    return typeof callback === "function" ? callback(null) : null;
  }

  startInactiveSpan(..._args: unknown[]): null {
    return null;
  }

  getActiveSpan(..._args: unknown[]): null {
    return null;
  }

  addBreadcrumb(..._args: unknown[]): void {}
  setContext(..._args: unknown[]): void {}
  setTag(..._args: unknown[]): void {}
  captureException(..._args: unknown[]): undefined {
    return undefined;
  }
  captureMessage(..._args: unknown[]): undefined {
    return undefined;
  }
}

export type SentryTargetKind = "noop" | "hub" | "span" | "fallback" | "unknown";

function isHub(target: unknown): boolean {
  return (
    isCallable(target, "startSpan") ||
    isCallable(target, "startInactiveSpan") ||
    isCallable(target, "startTransaction") ||
    isCallable(target, "addBreadcrumb") ||
    isCallable(target, "setContext")
  );
}

function isSpan(target: unknown): boolean {
  return (
    isCallable(target, "setAttribute") ||
    isCallable(target, "setAttributes") ||
    isCallable(target, "setData") ||
    isCallable(target, "setStatus")
  );
}

/** Classify a Sentry target by the methods it exposes. */
export function classifyTarget(target: unknown): SentryTargetKind {
  if (target === null || target === undefined) return "noop";
  if (target instanceof NoOpSentryHub) return "noop";
  if (target instanceof FallbackSentryHub) return "fallback";
  if (isHub(target)) return "hub";
  if (isSpan(target) || isCallable(target, "setTag")) return "span";
  return "unknown";
}
