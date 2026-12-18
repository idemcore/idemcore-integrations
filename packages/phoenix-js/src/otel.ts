/**
 * Duck-typed OpenTelemetry Tracer / Span interfaces and a built-in in-memory
 * fallback tracer, so the package works without @opentelemetry/api installed.
 * Real @opentelemetry/api Tracer objects satisfy these interfaces structurally.
 */

export const INSTRUMENTATION_NAME = "@idemcore/phoenix";
export const INSTRUMENTATION_VERSION = "0.1.0";

/** Attribute values accepted on spans (mirrors the OpenTelemetry AttributeValue type). */
export type AttributeValue =
  | string
  | number
  | boolean
  | Array<null | undefined | string>
  | Array<null | undefined | number>
  | Array<null | undefined | boolean>;
export type Attributes = Record<string, AttributeValue | undefined>;

/** Span status codes, numerically identical to @opentelemetry/api SpanStatusCode. */
export const SpanStatusCode = {
  UNSET: 0,
  OK: 1,
  ERROR: 2,
} as const;
export type SpanStatusCodeValue = (typeof SpanStatusCode)[keyof typeof SpanStatusCode];

export interface SpanStatusLike {
  code: number;
  message?: string;
}

/** Minimal duck-typed span: any @opentelemetry/api Span satisfies this shape. */
export interface SpanLike {
  setAttribute(key: string, value: AttributeValue): unknown;
  setAttributes?(attributes: Attributes): unknown;
  addEvent(name: string, attributesOrStartTime?: Attributes | unknown, startTime?: unknown): unknown;
  setStatus(status: SpanStatusLike): unknown;
  recordException?(exception: unknown, time?: unknown): unknown;
  updateName?(name: string): unknown;
  end(endTime?: unknown): unknown;
  isRecording?(): boolean;
}

export interface SpanOptionsLike {
  attributes?: Attributes;
  [key: string]: unknown;
}

export type SpanCallback<F extends SpanLike, T> = (span: F) => T;

/** Minimal duck-typed tracer: any @opentelemetry/api Tracer satisfies this shape. */
export interface TracerLike<S extends SpanLike = SpanLike> {
  startSpan(name: string, options?: SpanOptionsLike, context?: unknown): S;
  startActiveSpan?<T>(name: string, fn: SpanCallback<S, T>): T;
  startActiveSpan?<T>(name: string, options: SpanOptionsLike, fn: SpanCallback<S, T>): T;
  startActiveSpan?<T>(
    name: string,
    options: SpanOptionsLike,
    context: unknown,
    fn: SpanCallback<S, T>,
  ): T;
}

export interface TracerProviderLike<S extends SpanLike = SpanLike> {
  getTracer(name: string, version?: string, options?: unknown): TracerLike<S>;
}

/** A recorded span event on a {@link FallbackPhoenixSpan}. */
export interface FallbackEvent {
  name: string;
  attributes: Attributes;
  time: number;
}

/** In-memory span implementing the duck-typed {@link SpanLike} interface. */
export class FallbackPhoenixSpan implements SpanLike {
  name: string;
  attributes: Attributes = {};
  events: FallbackEvent[] = [];
  status: SpanStatusLike = { code: SpanStatusCode.UNSET };
  exceptions: unknown[] = [];
  startTime: number = Date.now();
  endTime: number | null = null;
  ended = false;

  constructor(name: string, attributes?: Attributes) {
    this.name = name;
    if (attributes) this.setAttributes(attributes);
  }

  setAttribute(key: string, value: AttributeValue): this {
    if (this.ended || value === undefined || value === null) return this;
    this.attributes[key] = value;
    return this;
  }

  setAttributes(attributes: Attributes): this {
    for (const [k, v] of Object.entries(attributes ?? {})) {
      if (v !== undefined) this.setAttribute(k, v);
    }
    return this;
  }

  addEvent(name: string, attributesOrStartTime?: Attributes | unknown, startTime?: unknown): this {
    if (this.ended) return this;
    let attributes: Attributes = {};
    let time: unknown = startTime;
    if (
      attributesOrStartTime &&
      typeof attributesOrStartTime === "object" &&
      !(attributesOrStartTime instanceof Date) &&
      !Array.isArray(attributesOrStartTime)
    ) {
      attributes = { ...(attributesOrStartTime as Attributes) };
    } else if (attributesOrStartTime !== undefined) {
      time = attributesOrStartTime;
    }
    this.events.push({
      name,
      attributes,
      time: typeof time === "number" ? time : time instanceof Date ? time.getTime() : Date.now(),
    });
    return this;
  }

  setStatus(status: SpanStatusLike): this {
    if (this.ended) return this;
    if (this.status.code === SpanStatusCode.OK) return this;
    this.status = { code: status.code, ...(status.message !== undefined ? { message: status.message } : {}) };
    return this;
  }

  recordException(exception: unknown): void {
    this.exceptions.push(exception);
    const err = exception as { name?: string; message?: string } | undefined;
    this.addEvent("exception", {
      "exception.type": err && typeof err === "object" && err.name ? String(err.name) : typeof exception,
      "exception.message": err && typeof err === "object" && err.message ? String(err.message) : String(exception),
    });
  }

  updateName(name: string): this {
    if (!this.ended) this.name = name;
    return this;
  }

  isRecording(): boolean {
    return !this.ended;
  }

  end(): void {
    if (!this.ended) {
      this.ended = true;
      this.endTime = Date.now();
    }
  }
}

/**
 * Minimal tracer that keeps spans in memory. Used when no OpenTelemetry tracer
 * or tracer provider is supplied.
 */
export class FallbackPhoenixTracer implements TracerLike<FallbackPhoenixSpan> {
  readonly name: string;
  readonly spans: FallbackPhoenixSpan[] = [];
  /** In-memory receipt evaluation / annotation records for spans of this tracer. */
  readonly annotations: Array<Record<string, unknown>> = [];

  constructor(name: string = INSTRUMENTATION_NAME) {
    this.name = name;
  }

  startSpan(name: string, options?: SpanOptionsLike): FallbackPhoenixSpan {
    const span = new FallbackPhoenixSpan(name, options?.attributes);
    this.spans.push(span);
    return span;
  }

  startActiveSpan<T>(name: string, fn: SpanCallback<FallbackPhoenixSpan, T>): T;
  startActiveSpan<T>(name: string, options: SpanOptionsLike, fn: SpanCallback<FallbackPhoenixSpan, T>): T;
  startActiveSpan<T>(
    name: string,
    options: SpanOptionsLike,
    context: unknown,
    fn: SpanCallback<FallbackPhoenixSpan, T>,
  ): T;
  startActiveSpan<T>(name: string, a: unknown, b?: unknown, c?: unknown): T {
    const fn = (typeof a === "function" ? a : typeof b === "function" ? b : c) as SpanCallback<
      FallbackPhoenixSpan,
      T
    >;
    const options = (typeof a === "object" && a !== null ? a : {}) as SpanOptionsLike;
    const span = this.startSpan(name, options);
    let result: T;
    try {
      result = fn(span);
    } catch (err) {
      span.recordException(err);
      span.end();
      throw err;
    }
    if (result && typeof (result as { then?: unknown }).then === "function") {
      return (result as unknown as Promise<unknown>).then(
        (v) => {
          span.end();
          return v;
        },
        (err: unknown) => {
          span.recordException(err);
          span.end();
          throw err;
        },
      ) as unknown as T;
    }
    span.end();
    return result;
  }

  /** Finished spans recorded by this tracer. */
  get finishedSpans(): FallbackPhoenixSpan[] {
    return this.spans.filter((s) => s.ended);
  }

  /** Drop all recorded spans and annotation records. */
  clear(): void {
    this.spans.length = 0;
    this.annotations.length = 0;
  }
}

/** Return the given tracer, else a tracer from the provider, else a new {@link FallbackPhoenixTracer}. */
export function resolveTracer(
  tracer?: TracerLike | null,
  tracerProvider?: TracerProviderLike | null,
): TracerLike {
  if (tracer) return tracer;
  if (tracerProvider && typeof tracerProvider.getTracer === "function") {
    return tracerProvider.getTracer(INSTRUMENTATION_NAME, INSTRUMENTATION_VERSION);
  }
  return new FallbackPhoenixTracer();
}

function isPromiseLike(v: unknown): v is PromiseLike<unknown> {
  return !!v && (typeof v === "object" || typeof v === "function") && typeof (v as { then?: unknown }).then === "function";
}

export interface ActiveSpanHandle<S extends SpanLike> {
  span: S;
  /** End the span. Safe to call more than once. */
  end(): void;
}

/**
 * Start a span and, when the tracer supports it, make it the active span for the
 * duration of `fn`. Works with startActiveSpan (OpenTelemetry JS), a Python-style
 * start_as_current_span context manager, or plain startSpan.
 */
export async function withSpan<T>(
  tracer: TracerLike,
  name: string,
  options: SpanOptionsLike,
  fn: (span: SpanLike) => Promise<T>,
): Promise<T> {
  const anyTracer = tracer as TracerLike & {
    start_as_current_span?: (name: string, options?: SpanOptionsLike) => unknown;
  };
  if (typeof anyTracer.startActiveSpan === "function") {
    // OpenTelemetry JS does not end the span when the callback returns; end it here.
    return await anyTracer.startActiveSpan(name, options, async (span: SpanLike) => {
      try {
        return await fn(span);
      } finally {
        span.end();
      }
    });
  }
  if (typeof anyTracer.start_as_current_span === "function") {
    const cm = anyTracer.start_as_current_span(name, options) as {
      __enter__?: () => SpanLike;
      __exit__?: (...args: unknown[]) => unknown;
      enter_context?: () => SpanLike;
      exit?: (...args: unknown[]) => unknown;
    };
    const span = (cm.enter_context ?? cm.__enter__ ?? (() => cm as unknown as SpanLike)).call(cm);
    try {
      return await fn(span);
    } finally {
      try {
        (cm.exit ?? cm.__exit__)?.call(cm, null, null, null);
      } catch {
        span.end();
      }
    }
  }
  const span = tracer.startSpan(name, options);
  try {
    return await fn(span);
  } finally {
    span.end();
  }
}

export { isPromiseLike };
