/**
 * Duck-typed LangSmith helpers and in-memory fallback client / run tree for offline use.
 */

export type KVMap = Record<string, unknown>;

/** Attachment value accepted by the LangSmith JS SDK: [mime type, bytes]. */
export type AttachmentTuple = [string, Uint8Array];

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

export function isCallable(obj: unknown, method: string): boolean {
  return isRecord(obj) || typeof obj === "function" ? typeof (obj as Record<string, unknown>)[method] === "function" : false;
}

/** Call obj.method when it exists; return [calledOk, result]. */
export function safeCall(obj: unknown, method: string, ...args: unknown[]): [boolean, unknown] {
  if (!isCallable(obj, method)) return [false, undefined];
  try {
    const fn = (obj as Record<string, unknown>)[method] as (...a: unknown[]) => unknown;
    const result = fn.apply(obj, args);
    if (result && typeof (result as Promise<unknown>).then === "function") {
      // Avoid unhandled rejections from async SDK calls; callers may await flush().
      (result as Promise<unknown>).then(undefined, () => undefined);
    }
    return [true, result];
  } catch {
    return [false, undefined];
  }
}

function clone<T>(value: T): T {
  return value === undefined ? value : (JSON.parse(JSON.stringify(value, replacer)) as T);
}

function replacer(_key: string, value: unknown): unknown {
  if (value instanceof Uint8Array) return new TextDecoder().decode(value);
  if (typeof ArrayBuffer !== "undefined" && value instanceof ArrayBuffer) return new TextDecoder().decode(new Uint8Array(value));
  if (typeof Blob !== "undefined" && value instanceof Blob) return "[blob]";
  return value;
}

let counter = 0;
function nextId(prefix: string): string {
  counter += 1;
  return prefix + "-" + counter;
}

function newRunId(): string {
  const c = (globalThis as { crypto?: { randomUUID?: () => string } }).crypto;
  if (c?.randomUUID) return c.randomUUID();
  return nextId("run") + "-" + Math.random().toString(16).slice(2);
}

function nowIso(): string {
  return new Date().toISOString();
}

export interface FallbackRun {
  id: string;
  name: string | null;
  run_type: string | null;
  project_name: string | null;
  inputs: KVMap;
  outputs: KVMap | null;
  extra: KVMap;
  attachments: KVMap;
  start_time: string;
  end_time: string | null;
  error?: string;
  [key: string]: unknown;
}

export interface FallbackFeedback {
  id: string;
  run_id: string | null;
  key: string;
  score: number | boolean | null;
  value: unknown;
  comment: string | null;
}

function mergeExtra(run: { extra: KVMap }, extra: unknown): void {
  if (!isRecord(extra)) return;
  if (!isRecord(run.extra)) run.extra = {};
  for (const [key, value] of Object.entries(extra)) {
    if (key === "metadata" && isRecord(value)) {
      const meta = isRecord(run.extra.metadata) ? run.extra.metadata : {};
      Object.assign(meta, clone(value));
      run.extra.metadata = meta;
    } else {
      run.extra[key] = clone(value);
    }
  }
}

function plainAttachment(value: unknown): unknown {
  if (Array.isArray(value) && value.length === 2 && typeof value[0] === "string") {
    const data = value[1];
    return {
      content_type: value[0],
      data: typeof data === "string" ? data : data instanceof Uint8Array ? new TextDecoder().decode(data) : clone(data),
    };
  }
  if (isRecord(value) && "data" in value) {
    const data = value.data;
    return {
      content_type: value.mimeType ?? value.contentType ?? value.mime_type ?? null,
      data: typeof data === "string" ? data : data instanceof Uint8Array ? new TextDecoder().decode(data) : clone(data),
    };
  }
  return clone(value);
}

function mergeAttachments(run: { attachments: KVMap }, attachments: unknown): void {
  if (!attachments) return;
  if (!isRecord(run.attachments)) run.attachments = {};
  if (isRecord(attachments)) {
    for (const [name, value] of Object.entries(attachments)) run.attachments[name] = plainAttachment(value);
  } else if (Array.isArray(attachments)) {
    for (const item of attachments) {
      if (Array.isArray(item) && item.length) run.attachments[String(item[0])] = plainAttachment(item[1] ?? null);
    }
  }
}

interface CreateArgs {
  name: string;
  inputs: KVMap;
  runType: string;
  opts: KVMap;
}

/**
 * Normalise the two call styles of createRun:
 * the LangSmith JS SDK style createRun({ name, inputs, run_type, ... }) and the
 * positional style createRun(name, inputs, runType, options).
 */
function normalizeCreateArgs(args: unknown[]): CreateArgs {
  const a0 = args[0];
  if (isRecord(a0) && args.length <= 2 && ("name" in a0 || "inputs" in a0 || "run_type" in a0)) {
    const opts = { ...a0 };
    return {
      name: String(a0.name ?? "idemcore.chat"),
      inputs: isRecord(a0.inputs) ? a0.inputs : {},
      runType: String(a0.run_type ?? "chain"),
      opts,
    };
  }
  const extra = isRecord(args[3]) ? args[3] : {};
  return {
    name: a0 !== undefined ? String(a0) : "idemcore.chat",
    inputs: isRecord(args[1]) ? args[1] : {},
    runType: args[2] !== undefined ? String(args[2]) : "chain",
    opts: extra,
  };
}

/**
 * In-memory replacement for the LangSmith JS `Client`.
 *
 * Supports `createRun`, `updateRun`, `createFeedback`, and `flush` (plus the snake_case
 * `create_run`, `update_run`, `create_feedback` names), and inspection helpers (`runs`,
 * `feedback`, `attachments`, `getRun`, `runMetadata`) so unit tests run fully offline.
 */
export class FallbackLangsmithClient {
  projectName: string | null;
  private readonly runMap = new Map<string, FallbackRun>();
  private readonly feedbackList: FallbackFeedback[] = [];
  flushCount = 0;

  constructor(projectName: string | null = null) {
    this.projectName = projectName;
  }

  createRun(...args: unknown[]): string {
    const { name, inputs, runType, opts } = normalizeCreateArgs(args);
    const runId = opts.id !== undefined && opts.id !== null ? String(opts.id) : newRunId();
    const run: FallbackRun = {
      id: runId,
      name,
      run_type: runType,
      project_name:
        typeof opts.project_name === "string" ? opts.project_name : typeof opts.projectName === "string" ? opts.projectName : this.projectName,
      inputs: clone(inputs),
      outputs: isRecord(opts.outputs) ? clone(opts.outputs) : null,
      extra: {},
      attachments: {},
      start_time: opts.start_time !== undefined ? String(opts.start_time) : nowIso(),
      end_time: opts.end_time !== undefined && opts.end_time !== null ? String(opts.end_time) : null,
    };
    mergeExtra(run, opts.extra);
    if (isRecord(opts.metadata)) mergeExtra(run, { metadata: opts.metadata });
    mergeAttachments(run, opts.attachments);
    if (opts.error !== undefined && opts.error !== null) run.error = String(opts.error);
    this.runMap.set(runId, run);
    return runId;
  }

  create_run(...args: unknown[]): string {
    return this.createRun(...args);
  }

  updateRun(runId: unknown, update: KVMap = {}, ...rest: unknown[]): void {
    const key = String(runId);
    let run = this.runMap.get(key);
    if (!run) {
      run = {
        id: key,
        name: null,
        run_type: null,
        project_name: this.projectName,
        inputs: {},
        outputs: null,
        extra: {},
        attachments: {},
        start_time: nowIso(),
        end_time: null,
      };
      this.runMap.set(key, run);
    }
    const upd: KVMap = { ...(isRecord(update) ? update : {}) };
    for (const r of rest) if (isRecord(r)) Object.assign(upd, r);
    if (upd.outputs !== undefined && upd.outputs !== null) {
      if (isRecord(run.outputs) && isRecord(upd.outputs)) Object.assign(run.outputs, clone(upd.outputs));
      else run.outputs = isRecord(upd.outputs) ? clone(upd.outputs) : null;
    }
    if (isRecord(upd.inputs)) run.inputs = clone(upd.inputs);
    if (upd.error !== undefined && upd.error !== null) run.error = String(upd.error);
    mergeExtra(run, upd.extra);
    mergeAttachments(run, upd.attachments);
    run.end_time = upd.end_time !== undefined && upd.end_time !== null ? String(upd.end_time) : nowIso();
  }

  update_run(runId: unknown, update: KVMap = {}, ...rest: unknown[]): void {
    this.updateRun(runId, update, ...rest);
  }

  createFeedback(...args: unknown[]): FallbackFeedback {
    let item: FallbackFeedback;
    if (isRecord(args[0])) {
      const p = args[0];
      item = {
        id: nextId("feedback"),
        run_id: p.runId !== undefined && p.runId !== null ? String(p.runId) : p.run_id !== undefined && p.run_id !== null ? String(p.run_id) : null,
        key: String(p.key ?? "unnamed"),
        score: (p.score as number | boolean | null | undefined) ?? null,
        value: clone(p.value ?? null),
        comment: p.comment !== undefined && p.comment !== null ? String(p.comment) : null,
      };
    } else {
      const o = isRecord(args[2]) ? args[2] : {};
      item = {
        id: nextId("feedback"),
        run_id: args[0] !== undefined && args[0] !== null ? String(args[0]) : null,
        key: args[1] !== undefined ? String(args[1]) : "unnamed",
        score: (o.score as number | boolean | null | undefined) ?? null,
        value: clone(o.value ?? null),
        comment: o.comment !== undefined && o.comment !== null ? String(o.comment) : null,
      };
    }
    this.feedbackList.push(item);
    return clone(item);
  }

  create_feedback(...args: unknown[]): FallbackFeedback {
    return this.createFeedback(...args);
  }

  /** Count a flush (nothing leaves memory). */
  async flush(): Promise<void> {
    this.flushCount += 1;
  }

  /** Copy of all recorded runs, in creation order. */
  get runs(): FallbackRun[] {
    return [...this.runMap.values()].map((r) => clone(r));
  }

  /** Copy of all recorded feedback. */
  get feedback(): FallbackFeedback[] {
    return clone(this.feedbackList);
  }

  getRun(runId: unknown): FallbackRun | null {
    const run = this.runMap.get(String(runId));
    return run ? clone(run) : null;
  }

  /** Metadata (`extra.metadata`) of one run. */
  runMetadata(runId: unknown): KVMap {
    const run = this.runMap.get(String(runId));
    if (!run || !isRecord(run.extra)) return {};
    return isRecord(run.extra.metadata) ? clone(run.extra.metadata) : {};
  }

  /** Attachments of one run, or a map of run id to attachments for all runs. */
  attachments(runId?: unknown): KVMap {
    if (runId !== undefined && runId !== null) {
      const run = this.runMap.get(String(runId));
      return run ? clone(run.attachments) : {};
    }
    const out: KVMap = {};
    for (const [id, run] of this.runMap) {
      if (Object.keys(run.attachments).length) out[id] = clone(run.attachments);
    }
    return out;
  }

  feedbackFor(runId: unknown): FallbackFeedback[] {
    const key = String(runId);
    return this.feedback.filter((f) => f.run_id === key);
  }

  clear(): void {
    this.runMap.clear();
    this.feedbackList.length = 0;
    this.flushCount = 0;
  }

  toJSON(): KVMap {
    return { project_name: this.projectName, runs: this.runs, feedback: this.feedback };
  }
}

export interface FallbackRunTreeOptions {
  runType?: string;
  inputs?: KVMap;
  id?: string;
  client?: unknown;
  projectName?: string;
}

/**
 * In-memory replacement for the LangSmith JS `RunTree`.
 *
 * Exposes `extra.metadata`, a `metadata` getter/setter (like the JS SDK), `addMetadata`,
 * `end`, `postRun`, `patchRun`, `attachments`, and a local `feedback` list.
 */
export class FallbackRunTree {
  id: string;
  name: string;
  run_type: string;
  inputs: KVMap;
  outputs: KVMap | undefined;
  extra: KVMap;
  attachments: Record<string, unknown>;
  feedback: Array<{ run_id: string; key: string; score: unknown; comment: string | null }>;
  end_time: string | null;
  error: string | null;
  client: unknown;
  project_name: string | null;
  posted = 0;
  patched = 0;

  constructor(name = "idemcore.chat", options: FallbackRunTreeOptions = {}) {
    this.id = options.id ?? newRunId();
    this.name = name;
    this.run_type = options.runType ?? "llm";
    this.inputs = options.inputs ? { ...options.inputs } : {};
    this.outputs = undefined;
    this.extra = {};
    this.attachments = {};
    this.feedback = [];
    this.end_time = null;
    this.error = null;
    this.client = options.client;
    this.project_name = options.projectName ?? null;
  }

  get metadata(): KVMap {
    return isRecord(this.extra.metadata) ? this.extra.metadata : {};
  }

  set metadata(value: KVMap) {
    this.extra.metadata = { ...this.metadata, ...(isRecord(value) ? value : {}) };
  }

  addMetadata(metadata: KVMap): void {
    this.metadata = metadata;
  }

  add_metadata(metadata: KVMap): void {
    this.metadata = metadata;
  }

  end(outputs?: KVMap, error?: string, _endTime?: unknown, metadata?: KVMap): void {
    this.end_time = nowIso();
    if (isRecord(outputs)) this.outputs = { ...(this.outputs ?? {}), ...outputs };
    if (error !== undefined && error !== null) this.error = String(error);
    if (isRecord(metadata)) this.addMetadata(metadata);
  }

  postRun(): void {
    this.posted += 1;
  }

  patchRun(): void {
    this.patched += 1;
  }

  createFeedback(key: string, options: { score?: unknown; comment?: string | null } = {}): void {
    this.feedback.push({ run_id: this.id, key, score: options.score ?? null, comment: options.comment ?? null });
  }

  toJSON(): KVMap {
    return {
      id: this.id,
      name: this.name,
      run_type: this.run_type,
      inputs: clone(this.inputs),
      outputs: clone(this.outputs ?? null),
      extra: clone(this.extra),
      attachments: Object.fromEntries(Object.entries(this.attachments).map(([k, v]) => [k, plainAttachment(v)])),
      feedback: clone(this.feedback),
      end_time: this.end_time,
      error: this.error,
    };
  }
}
