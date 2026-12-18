/**
 * Duck-typed Langfuse JS helpers and an in-memory fallback client for offline use.
 */

export type LangfuseFields = Record<string, unknown>;

/** Duck-typed Langfuse observation (trace, generation or span). */
export interface LangfuseObservationLike {
  id?: unknown;
  traceId?: unknown;
  trace_id?: unknown;
  generation?: (...args: never[]) => unknown;
  span?: (...args: never[]) => unknown;
  update?: (...args: never[]) => unknown;
  end?: (...args: never[]) => unknown;
  score?: (...args: never[]) => unknown;
  metadata?: unknown;
  [key: string]: unknown;
}

/** Duck-typed Langfuse JS client. */
export interface LangfuseClientLike {
  trace?: (...args: never[]) => unknown;
  generation?: (...args: never[]) => unknown;
  score?: (...args: never[]) => unknown;
  flush?: (...args: never[]) => unknown;
  flushAsync?: (...args: never[]) => unknown;
  [key: string]: unknown;
}

let counter = 0;
function nextId(prefix: string): string {
  counter += 1;
  return prefix + "-" + counter;
}

function clone<T>(value: T): T {
  return value === undefined ? value : (JSON.parse(JSON.stringify(value)) as T);
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/** Call `obj[method]` when it is a function; return undefined otherwise. Errors from the target propagate. */
export function safeCall(obj: unknown, method: string, ...args: unknown[]): unknown {
  if (obj === null || obj === undefined) return undefined;
  const fn = (obj as Record<string, unknown>)[method];
  if (typeof fn !== "function") return undefined;
  return (fn as (...a: unknown[]) => unknown).apply(obj, args);
}

export function isCallable(obj: unknown, method: string): boolean {
  return (
    obj !== null &&
    obj !== undefined &&
    typeof (obj as Record<string, unknown>)[method] === "function"
  );
}

/** Return `{ traceId, observationId }` for a duck-typed Langfuse object. */
export function observationIds(observation: unknown): { traceId: string | null; observationId: string | null } {
  if (!isRecord(observation)) return { traceId: null, observationId: null };
  const id = observation.id !== undefined && observation.id !== null ? String(observation.id) : null;
  let traceId: string | null = null;
  const t = observation.traceId ?? observation.trace_id;
  if (t !== undefined && t !== null) traceId = String(t);
  else if (observation.kind === "trace") traceId = id;
  return {
    traceId,
    observationId: observation.kind === "trace" ? null : id,
  };
}

export type FallbackKind = "trace" | "generation" | "span";

/** A score recorded by {@link FallbackLangfuseClient}. */
export interface FallbackScore {
  id: string;
  name: string;
  value: number | string | boolean;
  comment: string | null;
  dataType: string | null;
  traceId: string | null;
  observationId: string | null;
  [key: string]: unknown;
}

/** In-memory trace, generation, or span recorded by {@link FallbackLangfuseClient}. */
export class FallbackObservation {
  readonly kind: FallbackKind;
  readonly id: string;
  traceId: string;
  readonly parent: FallbackObservation | null;
  private readonly client: FallbackLangfuseClient;
  /** Creation fields other than metadata. */
  readonly fields: LangfuseFields = {};
  metadata: LangfuseFields = {};
  readonly scores: FallbackScore[] = [];
  readonly children: FallbackObservation[] = [];
  ended = false;

  constructor(
    kind: FallbackKind,
    client: FallbackLangfuseClient,
    options: { traceId?: string; parent?: FallbackObservation | null } = {},
    fields: LangfuseFields = {},
  ) {
    this.kind = kind;
    this.client = client;
    const copy = clone(fields);
    this.id = typeof copy.id === "string" && copy.id ? copy.id : nextId(kind);
    delete copy.id;
    this.traceId = options.traceId ?? (kind === "trace" ? this.id : nextId("trace"));
    this.parent = options.parent ?? null;
    const initial = copy.metadata;
    delete copy.metadata;
    if (isRecord(initial)) this.metadata = { ...initial };
    Object.assign(this.fields, copy);
  }

  private child(kind: FallbackKind, body?: LangfuseFields): FallbackObservation {
    const obs = new FallbackObservation(kind, this.client, { traceId: this.traceId, parent: this }, body ?? {});
    this.children.push(obs);
    this.client.register(obs);
    return obs;
  }

  /** Create a child generation. */
  generation(body?: LangfuseFields): FallbackObservation {
    return this.child("generation", body);
  }

  /** Create a child span. */
  span(body?: LangfuseFields): FallbackObservation {
    return this.child("span", body);
  }

  /** Merge fields; `metadata` is merged key by key. */
  update(body?: LangfuseFields): this {
    if (isRecord(body)) {
      const copy = clone(body);
      const meta = copy.metadata;
      delete copy.metadata;
      if (isRecord(meta)) Object.assign(this.metadata, meta);
      Object.assign(this.fields, copy);
    }
    return this;
  }

  /** Update fields and mark the observation as ended. */
  end(body?: LangfuseFields): this {
    if (body) this.update(body);
    this.ended = true;
    return this;
  }

  /** Attach a score to this observation. */
  score(body: LangfuseFields): FallbackScore {
    const entry = this.client.makeScore(body, this.traceId, this.kind === "trace" ? null : this.id);
    this.scores.push(entry);
    this.client.registerScore(entry);
    return entry;
  }

  /** Plain snapshot of this observation. */
  toJSON(): LangfuseFields {
    return {
      id: this.id,
      kind: this.kind,
      traceId: this.traceId,
      ended: this.ended,
      metadata: clone(this.metadata),
      scores: clone(this.scores),
      ...clone(this.fields),
    };
  }
}

/**
 * Small in-memory stand-in for a Langfuse JS client.
 *
 * Records traces, generations, spans and scores in process memory so applications
 * and tests can run without the `langfuse` package or network access. It implements
 * the duck-typed subset used by this package: `trace()`, `generation()`, `score()`,
 * `update()`, `end()` and `flush()`.
 */
export class FallbackLangfuseClient {
  readonly traces: FallbackObservation[] = [];
  readonly generations: FallbackObservation[] = [];
  readonly spans: FallbackObservation[] = [];
  readonly scores: FallbackScore[] = [];
  flushCount = 0;

  register(observation: FallbackObservation): void {
    if (observation.kind === "trace") this.traces.push(observation);
    else if (observation.kind === "generation") this.generations.push(observation);
    else this.spans.push(observation);
  }

  registerScore(entry: FallbackScore): void {
    this.scores.push(entry);
  }

  makeScore(body: LangfuseFields, traceId: string | null, observationId: string | null): FallbackScore {
    const copy = clone(isRecord(body) ? body : {});
    const entry: FallbackScore = {
      id: typeof copy.id === "string" && copy.id ? copy.id : nextId("score"),
      name: String(copy.name ?? ""),
      value: (copy.value ?? 0) as number,
      comment: copy.comment !== undefined && copy.comment !== null ? String(copy.comment) : null,
      dataType: copy.dataType !== undefined && copy.dataType !== null ? String(copy.dataType) : null,
      traceId: copy.traceId !== undefined && copy.traceId !== null ? String(copy.traceId) : traceId,
      observationId:
        copy.observationId !== undefined && copy.observationId !== null ? String(copy.observationId) : observationId,
    };
    for (const [k, v] of Object.entries(copy)) {
      if (!(k in entry)) entry[k] = v;
    }
    return entry;
  }

  /** Create a trace. */
  trace(body?: LangfuseFields): FallbackObservation {
    const obs = new FallbackObservation("trace", this, {}, body ?? {});
    this.register(obs);
    return obs;
  }

  /** Create a top-level generation. */
  generation(body?: LangfuseFields): FallbackObservation {
    const obs = new FallbackObservation("generation", this, {}, body ?? {});
    this.register(obs);
    return obs;
  }

  /** Create a top-level span. */
  span(body?: LangfuseFields): FallbackObservation {
    const obs = new FallbackObservation("span", this, {}, body ?? {});
    this.register(obs);
    return obs;
  }

  /** Record a score at client level. */
  score(body: LangfuseFields): FallbackScore {
    const entry = this.makeScore(body ?? {}, null, null);
    this.registerScore(entry);
    return entry;
  }

  /** No-op flush that counts calls. */
  flush(): void {
    this.flushCount += 1;
  }

  /** Resolves after a no-op flush. */
  async flushAsync(): Promise<void> {
    this.flush();
  }

  /** Flush and finish (no-op for the in-memory client). */
  async shutdownAsync(): Promise<void> {
    this.flush();
  }

  /** Drop all recorded traces, generations, spans and scores. */
  clear(): void {
    this.traces.length = 0;
    this.generations.length = 0;
    this.spans.length = 0;
    this.scores.length = 0;
  }
}
