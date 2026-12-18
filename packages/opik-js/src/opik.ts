/**
 * Duck-typed Comet Opik helpers and in-memory fallback client, trace, and span for offline use.
 */

export type KVMap = Record<string, unknown>;

export interface OpikAttachment {
  file_name: string;
  content_type: string;
  data: string;
}

export interface FallbackFeedback {
  id: string;
  entity: "trace" | "span";
  name: string;
  value: number;
  category_name: string | null;
  reason: string | null;
}

let counter = 0;

function nextId(prefix: string): string {
  counter += 1;
  return prefix + "-" + counter.toString(36) + "-" + Math.random().toString(16).slice(2, 10);
}

function nowIso(): string {
  return new Date().toISOString();
}

function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

function clone<T>(v: T): T {
  if (v === undefined || v === null) return v;
  try {
    return JSON.parse(JSON.stringify(v)) as T;
  } catch {
    return v;
  }
}

/** True when obj[name] is a function. */
export function isCallable(obj: unknown, name: string): boolean {
  return (
    (typeof obj === "object" || typeof obj === "function") &&
    obj !== null &&
    typeof (obj as Record<string, unknown>)[name] === "function"
  );
}

/** Call obj[name](...args) when it exists; returns [called, result]. Never throws. */
export function safeCall(obj: unknown, name: string, ...args: unknown[]): [boolean, unknown] {
  if (!isCallable(obj, name)) return [false, undefined];
  try {
    const fn = (obj as Record<string, (...a: unknown[]) => unknown>)[name] as (...a: unknown[]) => unknown;
    return [true, fn.apply(obj, args)];
  } catch {
    return [false, undefined];
  }
}

function normalizeAttachment(item: unknown, index: number): OpikAttachment | null {
  if (item === null || item === undefined) return null;
  if (isRecord(item)) {
    const name = item.file_name ?? item.fileName ?? item.name;
    let data = item.data;
    if (data instanceof Uint8Array) data = new TextDecoder().decode(data);
    return {
      file_name: name !== undefined && name !== null ? String(name) : "attachment-" + index,
      content_type: item.content_type !== undefined ? String(item.content_type) : item.contentType !== undefined ? String(item.contentType) : "application/octet-stream",
      data: typeof data === "string" ? data : data === undefined || data === null ? "" : JSON.stringify(data),
    };
  }
  return null;
}

interface ObservationStore {
  spans: FallbackOpikSpan[];
  feedback: FallbackFeedback[];
}

abstract class FallbackObservation {
  abstract readonly kind: "trace" | "span";
  id: string;
  name: string | null;
  projectName: string | null;
  input: unknown;
  output: unknown;
  metadata: KVMap;
  tags: string[];
  feedbackScores: FallbackFeedback[] = [];
  attachments: Record<string, OpikAttachment> = {};
  startTime: string;
  endTime: string | null = null;
  spans: FallbackOpikSpan[] = [];
  protected store: ObservationStore;

  constructor(opts: KVMap, store: ObservationStore, prefix: string) {
    this.store = store;
    this.id = opts.id !== undefined && opts.id !== null ? String(opts.id) : nextId(prefix);
    this.name = opts.name !== undefined && opts.name !== null ? String(opts.name) : null;
    const project = opts.projectName ?? opts.project_name;
    this.projectName = project !== undefined && project !== null ? String(project) : null;
    this.input = opts.input !== undefined ? clone(opts.input) : null;
    this.output = opts.output !== undefined ? clone(opts.output) : null;
    this.metadata = isRecord(opts.metadata) ? (clone(opts.metadata) as KVMap) : {};
    this.tags = Array.isArray(opts.tags) ? opts.tags.map(String) : [];
    this.startTime = nowIso();
    if (opts.attachments !== undefined) this.addAttachments(opts.attachments);
    if (Array.isArray(opts.feedbackScores)) {
      for (const s of opts.feedbackScores) if (isRecord(s)) this.score(s as { name: string; value: number });
    }
  }

  /** Store attachments (array or single item) keyed by file name. */
  addAttachments(attachments: unknown): void {
    if (attachments === undefined || attachments === null) return;
    const items = Array.isArray(attachments) ? attachments : [attachments];
    items.forEach((item, i) => {
      const a = normalizeAttachment(item, i);
      if (a) this.attachments[a.file_name] = a;
    });
  }

  protected merge(opts: KVMap): void {
    if (isRecord(opts.metadata)) Object.assign(this.metadata, clone(opts.metadata));
    if (opts.input !== undefined) {
      this.input = isRecord(this.input) && isRecord(opts.input) ? { ...this.input, ...clone(opts.input) } : clone(opts.input);
    }
    if (opts.output !== undefined) {
      this.output = isRecord(this.output) && isRecord(opts.output) ? { ...this.output, ...clone(opts.output) } : clone(opts.output);
    }
    if (Array.isArray(opts.tags)) {
      for (const t of opts.tags) if (!this.tags.includes(String(t))) this.tags.push(String(t));
    }
    if (opts.attachments !== undefined) this.addAttachments(opts.attachments);
  }

  /** Merge metadata, input, output, and tags. Accepts a single options object (Opik JS SDK style). */
  update(opts: KVMap = {}): this {
    if (isRecord(opts)) {
      this.merge(opts);
      if (opts.endTime !== undefined && opts.endTime !== null) this.endTime = String(opts.endTime);
    }
    return this;
  }

  /** Merge attributes and mark this observation as ended. */
  end(opts: KVMap = {}): this {
    if (isRecord(opts)) {
      this.merge(opts);
      this.endTime = opts.endTime !== undefined && opts.endTime !== null ? String(opts.endTime) : nowIso();
    } else {
      this.endTime = nowIso();
    }
    return this;
  }

  /** Record a feedback score. Accepts an object { name, value, categoryName?, reason? } (Opik JS SDK style) or positional arguments. */
  score(score: unknown, value?: unknown, reason?: unknown): void {
    let name: string;
    let val: number;
    let category: unknown = null;
    let why: unknown = reason ?? null;
    if (isRecord(score)) {
      name = String(score.name);
      val = Number(score.value ?? 0);
      category = score.categoryName ?? score.category_name ?? null;
      why = score.reason ?? null;
    } else {
      name = String(score);
      val = Number(value ?? 0);
    }
    const entry: FallbackFeedback = {
      id: this.id,
      entity: this.kind,
      name,
      value: val,
      category_name: category !== null && category !== undefined ? String(category) : null,
      reason: why !== null && why !== undefined ? String(why) : null,
    };
    this.feedbackScores.push(entry);
    this.store.feedback.push({ ...entry });
  }

  /** snake_case alias used by duck-typed Opik targets. */
  log_feedback_score(name: unknown, value: unknown, categoryName?: unknown, reason?: unknown): void {
    this.score({ name, value, categoryName, reason });
  }

  /** camelCase alias used by duck-typed Opik targets. */
  logFeedbackScore(name: unknown, value: unknown, categoryName?: unknown, reason?: unknown): void {
    this.score({ name, value, categoryName, reason });
  }

  protected base(): KVMap {
    return {
      id: this.id,
      kind: this.kind,
      name: this.name,
      project_name: this.projectName,
      input: clone(this.input),
      output: clone(this.output),
      metadata: clone(this.metadata),
      tags: [...this.tags],
      feedback_scores: clone(this.feedbackScores),
      attachments: clone(this.attachments),
      start_time: this.startTime,
      end_time: this.endTime,
    };
  }
}

function splitArgs(args: unknown[]): KVMap {
  if (args.length === 1 && isRecord(args[0])) return { ...args[0] };
  if (args.length === 0) return {};
  if (typeof args[0] === "string" && (args.length === 1 || isRecord(args[1]) || args[1] === undefined)) {
    return { name: args[0], ...(isRecord(args[1]) ? args[1] : {}) };
  }
  return {};
}

/** In-memory replacement for an Opik span. */
export class FallbackOpikSpan extends FallbackObservation {
  readonly kind = "span" as const;
  traceId: string;
  parentSpanId: string | null;
  type: string;

  constructor(opts: KVMap = {}, store?: ObservationStore) {
    super(opts, store ?? { spans: [], feedback: [] }, "span");
    this.traceId = opts.traceId !== undefined && opts.traceId !== null ? String(opts.traceId) : opts.trace_id !== undefined && opts.trace_id !== null ? String(opts.trace_id) : nextId("trace");
    const parent = opts.parentSpanId ?? opts.parent_span_id;
    this.parentSpanId = parent !== undefined && parent !== null ? String(parent) : null;
    this.type = opts.type !== undefined && opts.type !== null ? String(opts.type) : "general";
    if (!store) this.store.spans.push(this);
  }

  /** Create a nested fallback span. */
  span(...args: unknown[]): FallbackOpikSpan {
    const opts = splitArgs(args);
    const child = new FallbackOpikSpan(
      { ...opts, traceId: this.traceId, parentSpanId: opts.parentSpanId ?? this.id, projectName: opts.projectName ?? this.projectName },
      this.store,
    );
    this.spans.push(child);
    this.store.spans.push(child);
    return child;
  }

  get trace_id(): string {
    return this.traceId;
  }

  toDict(): KVMap {
    return { ...this.base(), trace_id: this.traceId, parent_span_id: this.parentSpanId, type: this.type };
  }
}

/** In-memory replacement for an Opik trace. */
export class FallbackOpikTrace extends FallbackObservation {
  readonly kind = "trace" as const;

  constructor(opts: KVMap = {}, store?: ObservationStore) {
    super(opts, store ?? { spans: [], feedback: [] }, "trace");
  }

  /** Create a fallback span under this trace. */
  span(...args: unknown[]): FallbackOpikSpan {
    const opts = splitArgs(args);
    const child = new FallbackOpikSpan(
      { ...opts, traceId: this.id, projectName: opts.projectName ?? this.projectName },
      this.store,
    );
    this.spans.push(child);
    this.store.spans.push(child);
    return child;
  }

  toDict(): KVMap {
    return { ...this.base(), spans: this.spans.map((s) => s.toDict()) };
  }
}

/**
 * In-memory replacement for the Comet Opik JS client.
 *
 * Supports trace(), span(), updateTrace(), updateSpan(), logTracesFeedbackScores(),
 * logSpansFeedbackScores(), and flush() (plus snake_case aliases), and inspection helpers
 * (traces, spans, feedback, attachments(), getTrace(), getSpan()) so unit tests run fully offline.
 */
export class FallbackOpikClient {
  projectName: string | null;
  private readonly traceList: FallbackOpikTrace[] = [];
  private readonly spanList: FallbackOpikSpan[] = [];
  private readonly feedbackList: FallbackFeedback[] = [];
  private readonly store: ObservationStore;
  flushCount = 0;

  constructor(projectName: string | null = null) {
    this.projectName = projectName;
    this.store = { spans: this.spanList, feedback: this.feedbackList };
  }

  /** Create an in-memory trace. */
  trace(...args: unknown[]): FallbackOpikTrace {
    const opts = splitArgs(args);
    const t = new FallbackOpikTrace({ ...opts, projectName: opts.projectName ?? opts.project_name ?? this.projectName }, this.store);
    this.traceList.push(t);
    return t;
  }

  /** Create an in-memory span, attached to traceId when given. */
  span(...args: unknown[]): FallbackOpikSpan {
    const opts = splitArgs(args);
    const s = new FallbackOpikSpan({ ...opts, projectName: opts.projectName ?? opts.project_name ?? this.projectName }, this.store);
    this.spanList.push(s);
    const parent = this.getTrace(s.traceId);
    if (parent && !parent.spans.includes(s)) parent.spans.push(s);
    return s;
  }

  updateTrace(id: unknown, opts: KVMap = {}): void {
    const t = this.getTrace(String(id));
    if (t) t.update(opts);
  }

  updateSpan(id: unknown, opts: KVMap = {}): void {
    const s = this.getSpan(String(id));
    if (s) s.update(opts);
  }

  private logScores(scores: unknown, entity: "trace" | "span"): void {
    if (!Array.isArray(scores)) return;
    for (const item of scores) {
      if (!isRecord(item)) continue;
      const id = String(item.id);
      const target = entity === "trace" ? this.getTrace(id) : this.getSpan(id);
      const cat = item.categoryName ?? item.category_name;
      const entry: FallbackFeedback = {
        id,
        entity,
        name: String(item.name),
        value: Number(item.value ?? 0),
        category_name: cat !== undefined && cat !== null ? String(cat) : null,
        reason: item.reason !== undefined && item.reason !== null ? String(item.reason) : null,
      };
      if (target) target.feedbackScores.push({ ...entry });
      this.feedbackList.push(entry);
    }
  }

  logTracesFeedbackScores(scores: unknown): void {
    this.logScores(scores, "trace");
  }

  logSpansFeedbackScores(scores: unknown): void {
    this.logScores(scores, "span");
  }

  log_traces_feedback_scores(scores: unknown): void {
    this.logScores(scores, "trace");
  }

  log_spans_feedback_scores(scores: unknown): void {
    this.logScores(scores, "span");
  }

  async flush(): Promise<void> {
    this.flushCount += 1;
  }

  get traces(): FallbackOpikTrace[] {
    return [...this.traceList];
  }

  get spans(): FallbackOpikSpan[] {
    return [...this.spanList];
  }

  get feedback(): FallbackFeedback[] {
    return this.feedbackList.map((f) => ({ ...f }));
  }

  getTrace(id: string | null | undefined): FallbackOpikTrace | null {
    return this.traceList.find((t) => t.id === id) ?? null;
  }

  getSpan(id: string | null | undefined): FallbackOpikSpan | null {
    return this.spanList.find((s) => s.id === id) ?? null;
  }

  /** All attachments across traces and spans, keyed by "<id>/<file_name>". */
  attachments(): Record<string, OpikAttachment> {
    const out: Record<string, OpikAttachment> = {};
    for (const obs of [...this.traceList, ...this.spanList]) {
      for (const [name, value] of Object.entries(obs.attachments)) out[obs.id + "/" + name] = { ...value };
    }
    return out;
  }

  toDict(): KVMap {
    return {
      project_name: this.projectName,
      traces: this.traceList.map((t) => t.toDict()),
      spans: this.spanList.map((s) => s.toDict()),
      feedback: this.feedbackList.map((f) => ({ ...f })),
    };
  }
}
