/**
 * Duck-typed Datadog LLM Observability targets for @idemcore/datadog.
 *
 * The package never imports `dd-trace`. Targets are duck-typed:
 * - Node.js `dd-trace` LLMObs style objects exposing `trace(options, fn)` and `annotate(span, data)`,
 *   and optionally `submitEvaluation(spanContext, evaluation)` / `exportSpan(span)`.
 * - Plain `dd-trace`-style spans exposing `setTag` / `addTags` (or `setTags`).
 * - The in-memory {@link FallbackDatadogLLMObs} and the {@link NoOpDatadogLLMObs}.
 */
import { randomBytes } from "node:crypto";

export const MODEL_PROVIDER = "idemcore";
export const DEFAULT_SPAN_NAME = "idemcore.chat";

export type Dict = Record<string, unknown>;

function isRecord(value: unknown): value is Dict {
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

/** Options passed to `llmobs.trace(...)` for an LLM span. */
export interface LLMTraceOptions {
  kind: "llm";
  name: string;
  modelName?: string;
  modelProvider?: string;
  mlApp?: string;
  sessionId?: string;
}

/** Annotation payload passed to `llmobs.annotate(span, data)`. */
export interface LLMAnnotation {
  inputData?: unknown;
  outputData?: unknown;
  metadata?: Dict;
  tags?: Record<string, string>;
  metrics?: Record<string, number>;
}

/** Evaluation payload passed to `llmobs.submitEvaluation(spanContext, evaluation)`. */
export interface LLMEvaluation {
  label: string;
  metricType: string;
  value: number;
  tags?: Record<string, string>;
}

/** In-memory span that records tags like a plain dd-trace span, plus LLMObs annotations and evaluations. */
export class FallbackLLMSpan {
  name: string;
  modelName: string | null;
  modelProvider: string;
  mlApp: string | null;
  readonly spanId: string;
  readonly traceId: string;
  tags: Dict = {};
  inputData: unknown = null;
  outputData: unknown = null;
  metadata: Dict = {};
  metrics: Dict = {};
  evaluations: LLMEvaluation[] = [];
  error: string | null = null;
  finished = false;

  constructor(
    name: string = DEFAULT_SPAN_NAME,
    options: { modelName?: string | null; modelProvider?: string; mlApp?: string | null } = {},
  ) {
    this.name = name;
    this.modelName = options.modelName ?? null;
    this.modelProvider = options.modelProvider ?? MODEL_PROVIDER;
    this.mlApp = options.mlApp ?? null;
    this.spanId = randomBytes(8).toString("hex");
    this.traceId = randomBytes(16).toString("hex");
  }

  setTag(key: string, value: unknown): this {
    this.tags[String(key)] = value;
    return this;
  }

  addTags(tags: Dict): this {
    for (const [k, v] of Object.entries(tags ?? {})) this.setTag(k, v);
    return this;
  }

  setTags(tags: Dict): this {
    return this.addTags(tags);
  }

  getTag(key: string): unknown {
    return this.tags[String(key)];
  }

  finish(): void {
    this.finished = true;
  }

  context(): { spanId: string; traceId: string; toSpanId(): string; toTraceId(): string } {
    const spanId = this.spanId;
    const traceId = this.traceId;
    return { spanId, traceId, toSpanId: () => spanId, toTraceId: () => traceId };
  }

  toJSON(): Dict {
    return clone({
      name: this.name,
      modelName: this.modelName,
      modelProvider: this.modelProvider,
      mlApp: this.mlApp,
      spanId: this.spanId,
      traceId: this.traceId,
      tags: this.tags,
      inputData: this.inputData,
      outputData: this.outputData,
      metadata: this.metadata,
      metrics: this.metrics,
      evaluations: this.evaluations,
      error: this.error,
      finished: this.finished,
    });
  }
}

/**
 * In-memory stand-in for `dd-trace` LLM Observability. Opens LLM spans with `trace()`,
 * stores annotations and evaluations, and never contacts Datadog.
 */
export class FallbackDatadogLLMObs {
  mlApp: string | null;
  readonly spans: FallbackLLMSpan[] = [];
  readonly evaluations: Array<LLMEvaluation & { spanId: string | null }> = [];

  constructor(options: { mlApp?: string | null } | string = {}) {
    this.mlApp = typeof options === "string" ? options : options.mlApp ?? null;
  }

  /** Open an LLM span, run `fn(span)`, finish the span, and return the result of `fn`. */
  trace<T>(options: Partial<LLMTraceOptions> | string, fn: (span: FallbackLLMSpan) => T): T {
    const opts: Partial<LLMTraceOptions> = typeof options === "string" ? { name: options } : options ?? {};
    const span = new FallbackLLMSpan(opts.name ?? DEFAULT_SPAN_NAME, {
      modelName: opts.modelName ?? null,
      modelProvider: opts.modelProvider ?? MODEL_PROVIDER,
      mlApp: opts.mlApp ?? this.mlApp,
    });
    this.spans.push(span);
    const done = (err?: unknown): void => {
      if (err !== undefined) span.error = err instanceof Error ? err.name : String(err);
      span.finish();
    };
    let out: T;
    try {
      out = fn(span);
    } catch (err) {
      done(err);
      throw err;
    }
    if (out && typeof (out as { then?: unknown }).then === "function") {
      return (out as unknown as Promise<unknown>).then(
        (v) => {
          done();
          return v;
        },
        (err) => {
          done(err);
          throw err;
        },
      ) as T;
    }
    done();
    return out;
  }

  private resolveSpan(span: unknown): FallbackLLMSpan | null {
    if (span instanceof FallbackLLMSpan) return span;
    if (isRecord(span)) {
      const id = span.spanId ?? (typeof span.toSpanId === "function" ? (span.toSpanId as () => string)() : undefined);
      if (id !== undefined) {
        const found = this.spans.find((s) => s.spanId === String(id));
        if (found) return found;
      }
    }
    return this.spans[this.spans.length - 1] ?? null;
  }

  annotate(span: unknown, data: LLMAnnotation = {}): void {
    const target = this.resolveSpan(span);
    if (!target) return;
    if (data.inputData !== undefined && data.inputData !== null) target.inputData = clone(data.inputData);
    if (data.outputData !== undefined && data.outputData !== null) target.outputData = clone(data.outputData);
    if (isRecord(data.metadata)) Object.assign(target.metadata, clone(data.metadata));
    if (isRecord(data.metrics)) Object.assign(target.metrics, clone(data.metrics));
    if (isRecord(data.tags)) target.addTags(clone(data.tags));
  }

  submitEvaluation(spanContext: unknown, evaluation: Partial<LLMEvaluation> = {}): void {
    const target = this.resolveSpan(spanContext);
    const record = {
      label: String(evaluation.label ?? ""),
      metricType: String(evaluation.metricType ?? "score"),
      value: Number(evaluation.value ?? 0),
      tags: isRecord(evaluation.tags) ? (clone(evaluation.tags) as Record<string, string>) : {},
    };
    this.evaluations.push({ ...clone(record), spanId: target ? target.spanId : null });
    if (target) target.evaluations.push(clone(record));
  }

  exportSpan(span?: unknown): { spanId: string; traceId: string } | null {
    const target = this.resolveSpan(span ?? null);
    if (!target) return null;
    return { spanId: target.spanId, traceId: target.traceId };
  }

  get lastSpan(): FallbackLLMSpan | null {
    return this.spans[this.spans.length - 1] ?? null;
  }

  clear(): void {
    this.spans.length = 0;
    this.evaluations.length = 0;
  }
}

/** Disabled LLM Observability target: records and emits nothing. */
export class NoOpDatadogLLMObs {
  readonly enabled = false;

  async trace<T>(_options: unknown, fn: (span: null) => T): Promise<Awaited<T>> {
    return (await fn(null)) as Awaited<T>;
  }

  annotate(..._args: unknown[]): void {}
  submitEvaluation(..._args: unknown[]): void {}
  exportSpan(..._args: unknown[]): null {
    return null;
  }
}

export type DatadogTargetKind = "noop" | "llmobs" | "span" | "annotate" | "fallback" | "unknown";

/** Classify a Datadog target by the methods it exposes. */
export function classifyTarget(target: unknown): DatadogTargetKind {
  if (target === null || target === undefined) return "noop";
  if (target instanceof NoOpDatadogLLMObs) return "noop";
  if (target instanceof FallbackDatadogLLMObs) return "fallback";
  if ((isCallable(target, "trace") || isCallable(target, "llm")) && isCallable(target, "annotate")) return "llmobs";
  if (isCallable(target, "setTag") || isCallable(target, "addTags") || isCallable(target, "setTags")) return "span";
  if (isCallable(target, "annotate")) return "annotate";
  return "unknown";
}
