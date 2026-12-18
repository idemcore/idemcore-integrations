/**
 * Duck-typed Braintrust JS helpers and an in-memory fallback logger for offline use.
 */

export type BraintrustFields = Record<string, unknown>;

/** Duck-typed Braintrust JS span. */
export interface BraintrustSpanLike {
  id?: unknown;
  log?: (...args: never[]) => unknown;
  startSpan?: (...args: never[]) => unknown;
  traced?: (...args: never[]) => unknown;
  end?: (...args: never[]) => unknown;
  close?: (...args: never[]) => unknown;
  flush?: (...args: never[]) => unknown;
  [key: string]: unknown;
}

/** Duck-typed Braintrust JS logger, experiment, or span. */
export interface BraintrustLoggerLike {
  log?: (...args: never[]) => unknown;
  startSpan?: (...args: never[]) => unknown;
  traced?: (...args: never[]) => unknown;
  flush?: (...args: never[]) => unknown;
  summarize?: (...args: never[]) => unknown;
  [key: string]: unknown;
}

let counter = 0;
function nextId(prefix: string): string {
  counter += 1;
  return prefix + "-" + counter;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function isAttachmentLike(value: unknown): value is Record<string, unknown> {
  return (
    isRecord(value) &&
    typeof value.filename === "string" &&
    "data" in value &&
    !(value instanceof Uint8Array)
  );
}

/** Deep-copy a logged value, converting attachment-like objects to plain dictionaries. */
export function plain(value: unknown): unknown {
  if (isAttachmentLike(value)) {
    let data: unknown = value.data;
    if (data instanceof Uint8Array) data = new TextDecoder().decode(data);
    return {
      filename: value.filename,
      content_type: value.contentType ?? value.content_type ?? null,
      data: plain(data),
    };
  }
  if (value === undefined) return undefined;
  if (Array.isArray(value)) return value.map((v) => plain(v));
  if (isRecord(value) && !(value instanceof Date)) {
    const out: Record<string, unknown> = {};
    for (const [k, v] of Object.entries(value)) {
      const p = plain(v);
      if (p !== undefined) out[k] = p;
    }
    return out;
  }
  if (value instanceof Date) return value.toISOString();
  return value;
}

/** Merge a logged event into a row: metadata/scores/metrics merge key by key, tags append, other fields replace. */
export function mergeEvent(row: Record<string, unknown>, event: Record<string, unknown>): void {
  for (const [key, value] of Object.entries(event)) {
    if (value === undefined || value === null) continue;
    if ((key === "metadata" || key === "scores" || key === "metrics") && isRecord(value)) {
      const current = isRecord(row[key]) ? (row[key] as Record<string, unknown>) : {};
      Object.assign(current, plain(value) as Record<string, unknown>);
      row[key] = current;
    } else if (key === "tags" && Array.isArray(value)) {
      const current = Array.isArray(row.tags) ? (row.tags as string[]) : [];
      current.push(...value.map((t) => String(t)));
      row.tags = current;
    } else {
      row[key] = plain(value);
    }
  }
}

/** Call `obj[method]` when it is a function; return undefined otherwise. */
export function safeCall(obj: unknown, method: string, ...args: unknown[]): unknown {
  if (obj === null || obj === undefined) return undefined;
  const fn = (obj as Record<string, unknown>)[method];
  if (typeof fn !== "function") return undefined;
  try {
    return (fn as (...a: unknown[]) => unknown).apply(obj, args);
  } catch {
    return undefined;
  }
}

export function isCallable(obj: unknown, method: string): boolean {
  return (
    obj !== null &&
    obj !== undefined &&
    typeof (obj as Record<string, unknown>)[method] === "function"
  );
}

/** In-memory replacement for a Braintrust attachment. */
export class FallbackAttachment {
  data: string | Uint8Array;
  filename: string;
  contentType: string;

  constructor(options: { data: string | Uint8Array; filename: string; contentType?: string }) {
    this.data = options.data;
    this.filename = options.filename;
    this.contentType = options.contentType ?? "application/json";
  }

  /** Attachment data decoded as UTF-8 text. */
  text(): string {
    return typeof this.data === "string" ? this.data : new TextDecoder().decode(this.data);
  }

  toJSON(): Record<string, unknown> {
    return { filename: this.filename, content_type: this.contentType, data: this.text() };
  }
}

/** In-memory replacement for a Braintrust span. */
export class FallbackSpan {
  readonly id: string;
  readonly name: string | null;
  readonly parentId: string | null;
  readonly row: Record<string, unknown>;
  closed = false;
  private readonly owner: FallbackBraintrustLogger;

  constructor(
    owner: FallbackBraintrustLogger,
    options: { name?: string | null; parentId?: string | null; event?: Record<string, unknown> } = {},
  ) {
    this.owner = owner;
    this.id = nextId("span");
    this.name = options.name ?? null;
    this.parentId = options.parentId ?? null;
    this.row = {
      id: this.id,
      span_id: this.id,
      parent_id: this.parentId,
      span_attributes: { name: this.name },
    };
    if (options.event) mergeEvent(this.row, options.event);
  }

  /** Merge event fields (input, output, metadata, scores, metrics, tags, ...) into the span. */
  log(event: Record<string, unknown> = {}): void {
    if (isRecord(event)) mergeEvent(this.row, event);
  }

  /** Start a child span. */
  startSpan(options: Record<string, unknown> = {}): FallbackSpan {
    const name = typeof options.name === "string" ? options.name : null;
    const { name: _n, ...event } = options;
    void _n;
    return this.owner.newSpan({ name, parentId: this.id, event });
  }

  /** Run `fn` with a child span and close it afterwards. */
  async traced<T>(fn: (span: FallbackSpan) => T | Promise<T>, options: Record<string, unknown> = {}): Promise<T> {
    const span = this.startSpan(options);
    try {
      return await fn(span);
    } finally {
      span.end();
    }
  }

  end(): void {
    this.closed = true;
  }

  close(): void {
    this.closed = true;
  }

  flush(): void {
    this.owner.flush();
  }

  /** Plain snapshot of the span row. */
  toJSON(): Record<string, unknown> {
    return plain(this.row) as Record<string, unknown>;
  }
}

/**
 * Small in-memory stand-in for a Braintrust JS logger or experiment.
 *
 * Records logged rows and spans in process memory so applications and tests can run
 * without the `braintrust` package or network access. It implements the duck-typed
 * subset used by this package: `log()`, `startSpan()`, `traced()`, `flush()` and `summarize()`.
 */
export class FallbackBraintrustLogger {
  readonly id: string;
  readonly project: string;
  readonly experiment: string | null;
  readonly rows: Array<Record<string, unknown>> = [];
  readonly spans: FallbackSpan[] = [];
  flushCount = 0;
  closed = false;

  constructor(options: { project?: string; experiment?: string } = {}) {
    this.id = nextId("braintrust");
    this.project = options.project ?? "idemcore";
    this.experiment = options.experiment ?? null;
  }

  newSpan(options: { name?: string | null; parentId?: string | null; event?: Record<string, unknown> }): FallbackSpan {
    const span = new FallbackSpan(this, options);
    this.spans.push(span);
    return span;
  }

  /** Start a root span. */
  startSpan(options: Record<string, unknown> = {}): FallbackSpan {
    const name = typeof options.name === "string" ? options.name : null;
    const { name: _n, ...event } = options;
    void _n;
    return this.newSpan({ name, parentId: null, event });
  }

  /** Run `fn` with a root span and close it afterwards. */
  async traced<T>(fn: (span: FallbackSpan) => T | Promise<T>, options: Record<string, unknown> = {}): Promise<T> {
    const span = this.startSpan(options);
    try {
      return await fn(span);
    } finally {
      span.end();
    }
  }

  /** Record one logged row and return its id. */
  log(event: Record<string, unknown> = {}): string {
    const row: Record<string, unknown> = {
      id: typeof event.id === "string" && event.id ? event.id : nextId("row"),
    };
    if (isRecord(event)) mergeEvent(row, event);
    this.rows.push(row);
    return String(row.id);
  }

  /** No-op flush that counts calls. */
  flush(): void {
    this.flushCount += 1;
  }

  /** Copies of all logged rows followed by all span rows. */
  allRecords(): Array<Record<string, unknown>> {
    return [
      ...(plain(this.rows) as Array<Record<string, unknown>>),
      ...this.spans.map((s) => s.toJSON()),
    ];
  }

  /** Small summary of recorded rows, spans and mean scores. */
  summarize(summarizeScores = true): Record<string, unknown> {
    const totals: Record<string, number[]> = {};
    if (summarizeScores) {
      for (const record of this.allRecords()) {
        const scores = record.scores;
        if (isRecord(scores)) {
          for (const [key, value] of Object.entries(scores)) {
            if (typeof value === "number" && Number.isFinite(value)) {
              (totals[key] ??= []).push(value);
            }
          }
        }
      }
    }
    const scores: Record<string, { count: number; mean: number }> = {};
    for (const [key, values] of Object.entries(totals)) {
      scores[key] = { count: values.length, mean: values.reduce((a, b) => a + b, 0) / values.length };
    }
    return { project: this.project, experiment: this.experiment, rows: this.rows.length, spans: this.spans.length, scores };
  }

  /** Every attachment-like value found in logged rows and spans. */
  attachments(): Array<Record<string, unknown>> {
    const found: Array<Record<string, unknown>> = [];
    const walk = (value: unknown): void => {
      if (isRecord(value)) {
        if (typeof value.filename === "string" && "data" in value) {
          found.push({ ...value });
          return;
        }
        for (const v of Object.values(value)) walk(v);
      } else if (Array.isArray(value)) {
        for (const v of value) walk(v);
      }
    };
    walk(this.allRecords());
    return found;
  }

  close(): void {
    this.closed = true;
  }

  /** Drop all recorded rows and spans. */
  clear(): void {
    this.rows.length = 0;
    this.spans.length = 0;
    this.flushCount = 0;
  }
}

/** Alias kept for parity with the Python `FallbackBraintrustClient`. */
export { FallbackBraintrustLogger as FallbackBraintrustClient };
