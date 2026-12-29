/**
 * Idemcore chat client that logs calls and signed receipts to a duck-typed Comet Opik JS client, trace, or span.
 * Uses the built-in global fetch (Node >= 18) and node:crypto; zero runtime dependencies.
 */
import { appendFileSync, mkdirSync } from "node:fs";
import { dirname } from "node:path";
import type { KeyObject } from "node:crypto";
import { FallbackOpikClient, isCallable, safeCall } from "./opik.js";
import {
  ReceiptLedger,
  extractReceipt,
  type IdemcoreReceipt,
  type ReceiptVerificationResult,
} from "./receipts.js";
import { DEFAULT_TRACE_NAME, DEFAULT_SPAN_TYPE, recordReceiptInOpik, sanitizeMetadata, type OpikRecordResult } from "./recording.js";

export const DEFAULT_BASE_URL = "https://api.idemcore.net/v1";
export const DEFAULT_MODEL = "qwen3-30b-a3b-fp8";
export const IDEMCORE_MODELS = [
  "qwen3-30b-a3b-fp8",
  "qwen3-coder-30b-a3b-fp8",
  "qwen3-vl-30b-a3b-fp8",
] as const;
export type IdemcoreModel = (typeof IDEMCORE_MODELS)[number];
/** Every request is sent with this temperature. */
export const REQUIRED_TEMPERATURE = 0;
export const DEFAULT_MAX_RETRIES = 2;
const PACKAGE_VERSION = "0.1.2";
const RETRY_STATUS = new Set([408, 409, 429, 500, 502, 503, 504]);
const RESERVED_BODY_KEYS = new Set(["temperature", "model", "messages", "stream"]);

export type FetchLike = (url: string, init?: RequestInit) => Promise<Response>;

export interface ChatMessage {
  role: string;
  content: string | Array<Record<string, unknown>>;
}

export type ChatMessages = string | ChatMessage | Array<string | ChatMessage>;

/** Base error for this package. */
export class IdemcoreError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "IdemcoreError";
  }
}

/** Invalid client configuration (missing API key, unsupported model, bad option). */
export class IdemcoreConfigError extends IdemcoreError {
  constructor(message: string) {
    super(message);
    this.name = "IdemcoreConfigError";
  }
}

/** Non-2xx or unusable response from the Idemcore API. */
export class IdemcoreAPIError extends IdemcoreError {
  readonly status: number | null;
  constructor(message: string, status: number | null = null) {
    super(message);
    this.name = "IdemcoreAPIError";
    this.status = status;
  }
}

/** Raised in strict mode when a receipt is missing, malformed, or fails verification. */
export class IdemcoreReceiptError extends IdemcoreError {
  readonly verification: ReceiptVerificationResult;
  /** Result of the call whose receipt failed verification, when available. */
  readonly result: OpikChatResult | null;
  constructor(message: string, verification: ReceiptVerificationResult, result: OpikChatResult | null = null) {
    super(message);
    this.name = "IdemcoreReceiptError";
    this.verification = verification;
    this.result = result;
  }
}

export interface IdemcoreOpikClientOptions {
  /** Idemcore API key. Defaults to the IDEMCORE_API_KEY environment variable. */
  apiKey?: string;
  /** API base URL. Defaults to IDEMCORE_BASE_URL or https://api.idemcore.net/v1. */
  baseUrl?: string;
  /** Default model. Defaults to qwen3-30b-a3b-fp8. */
  model?: string;
  /** Allow models outside IDEMCORE_MODELS (default false). */
  allowUnknownModel?: boolean;
  /** Duck-typed Comet Opik JS client, trace, or span. A new in-memory FallbackOpikClient is used when omitted. */
  opik?: object;
  /** Alias for `opik`. */
  client?: object;
  /** Opik trace target (alias for `opik`). */
  trace?: object;
  /** Opik span target (alias for `opik`; takes precedence over `trace`). */
  span?: object;
  /** Name of a new trace created per call on a client target (default "idemcore.chat"). */
  traceName?: string;
  /** Name of a new span created per call (default "idemcore.chat"). */
  spanName?: string;
  /** Type of a new span (default "llm"). */
  spanType?: string;
  /** Create an `llm` span under a client or trace target (default true). */
  createSpan?: boolean;
  /** Opik project name for new traces. */
  projectName?: string;
  /** Record the `idemcore_receipt_verified` feedback score (default true). */
  recordFeedback?: boolean;
  /** End created traces and spans after each call (default true). Set false to let the caller end them. */
  endObservation?: boolean;
  /** Attach the redacted canonical receipt as `receipts/<sha256>.json` (default false). */
  attachReceipts?: boolean;
  /** Log request messages as `input` (default true). */
  logInputs?: boolean;
  /** Log the response text as `output` (default true). */
  logOutputs?: boolean;
  /** Metadata added to every logged event (sanitized). */
  metadata?: Record<string, unknown>;
  /** Optional system prompt prepended to every request. */
  systemPrompt?: string;
  /** Default max_tokens. */
  maxTokens?: number;
  /** Optional JSONL file that receives one line per call with the receipt and its verification outcome. */
  receiptLogPath?: string;
  /** Number of retries for transient HTTP errors (default 2). */
  maxRetries?: number;
  /** Verify receipts offline (default true). */
  verifyReceipts?: boolean;
  /** Fail closed: record the failed metadata and 0.0 score, then throw IdemcoreReceiptError. */
  strictReceipts?: boolean;
  /** Ed25519 public key to verify receipts against; defaults to the bundled Idemcore production keys. */
  publicKey?: string | Uint8Array | KeyObject;
  /** Custom fetch implementation, useful for tests. Defaults to globalThis.fetch. */
  fetch?: FetchLike;
  /** Accepted for compatibility; requests are always sent with temperature 0. */
  temperature?: number;
  /** Extra fields merged into the request body. temperature, model, messages and stream are controlled by the client. */
  extraBody?: Record<string, unknown>;
  /** Extra HTTP headers. */
  headers?: Record<string, string>;
  /** Ledger that records receipts. A new ledger is created when omitted. */
  receiptLedger?: ReceiptLedger;
}

export interface ChatOptions {
  model?: string;
  stop?: string | string[];
  maxTokens?: number;
  /** Accepted for compatibility; requests are always sent with temperature 0. */
  temperature?: number;
  extraBody?: Record<string, unknown>;
  signal?: AbortSignal;
  /** Opik target for this call: client, trace, or span (overrides the client target). */
  opik?: object | null;
  /** Opik trace target for this call. */
  trace?: object | null;
  /** Opik span target for this call (takes precedence over `trace`). */
  span?: object | null;
  /** Extra metadata for this call (sanitized). */
  metadata?: Record<string, unknown>;
}

export interface OpikChatResult {
  content: string;
  model: string;
  responseId: string | null;
  finishReason: string | null;
  usage: Record<string, unknown> | null;
  receipt: IdemcoreReceipt | null;
  receiptSha256: string | null;
  verification: ReceiptVerificationResult;
  receiptVerified: boolean;
  raw: Record<string, unknown>;
  metadata: Record<string, unknown>;
  scoreValue: number | null;
  attachmentPath: string | null;
  /** Opik trace id the call was recorded on, when known. */
  traceId: string | null;
  /** Opik span id the call was recorded on, when known. */
  spanId: string | null;
}

function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

function isWholeNumber(n: number): boolean {
  return typeof n === "number" && Number.isFinite(n) && Math.floor(n) === n;
}

function env(name: string): string | undefined {
  const p = (globalThis as { process?: { env?: Record<string, string | undefined> } }).process;
  const v = p?.env?.[name];
  return v && v.trim() ? v : undefined;
}

function contentToText(content: unknown): string {
  if (content === null || content === undefined) return "";
  if (typeof content === "string") return content;
  if (Array.isArray(content)) {
    return content
      .map((item) =>
        typeof item === "string"
          ? item
          : isRecord(item) && (item.type ?? "text") === "text"
            ? String(item.text ?? "")
            : "",
      )
      .join("");
  }
  return String(content);
}

function normalizeMessages(messages: ChatMessages, systemPrompt?: string | null): Array<Record<string, unknown>> {
  const out: Array<Record<string, unknown>> = [];
  if (systemPrompt) out.push({ role: "system", content: systemPrompt });
  if (typeof messages === "string") {
    out.push({ role: "user", content: messages });
    return out;
  }
  const list = Array.isArray(messages) ? messages : [messages];
  for (const m of list) {
    if (typeof m === "string") {
      out.push({ role: "user", content: m });
    } else if (isRecord(m)) {
      out.push({
        role: String(m.role ?? "user"),
        content: Array.isArray(m.content) ? m.content : contentToText(m.content),
      });
    }
  }
  return out;
}

function sleep(delay: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, delay));
}

/** Idemcore chat client that logs each call to Comet Opik with receipt metadata and a verification feedback score. */
export class IdemcoreOpikClient {
  readonly baseUrl: string;
  readonly model: string;
  readonly endpoint: string;
  readonly ledger: ReceiptLedger;
  readonly receiptLogPath: string | undefined;
  readonly strictReceipts: boolean;
  readonly verifyReceipts: boolean;
  readonly allowUnknownModel: boolean;
  readonly maxRetries: number;
  readonly traceName: string;
  readonly spanName: string;
  readonly spanType: string;
  readonly createSpan: boolean;
  readonly projectName: string | null;
  readonly attachReceipts: boolean;
  readonly metadata: Record<string, unknown>;
  opik: object;
  private readonly apiKey: string | undefined;
  private readonly fetchImpl: FetchLike;
  private readonly headers: Record<string, string>;
  private readonly extraBody: Record<string, unknown>;
  private readonly systemPrompt: string | undefined;
  private readonly maxTokens: number | undefined;
  private readonly publicKey: string | Uint8Array | KeyObject | undefined;
  private readonly recordFeedback: boolean;
  private readonly endObservation: boolean;
  private readonly logInputs: boolean;
  private readonly logOutputs: boolean;
  private requestCounter = 0;
  lastResult: OpikChatResult | null = null;

  constructor(options: IdemcoreOpikClientOptions = {}) {
    this.apiKey = options.apiKey ?? env("IDEMCORE_API_KEY");
    this.baseUrl = (options.baseUrl ?? env("IDEMCORE_BASE_URL") ?? DEFAULT_BASE_URL).replace(/\/+$/, "");
    this.endpoint = this.baseUrl.endsWith("/chat/completions")
      ? this.baseUrl
      : this.baseUrl + "/chat/completions";
    this.allowUnknownModel = options.allowUnknownModel ?? false;
    this.model = this.checkModel(options.model ?? DEFAULT_MODEL);
    if (options.maxTokens !== undefined && (!isWholeNumber(options.maxTokens) || options.maxTokens <= 0)) {
      throw new IdemcoreConfigError("maxTokens must be a positive whole number.");
    }
    this.maxTokens = options.maxTokens;
    const retries = options.maxRetries ?? DEFAULT_MAX_RETRIES;
    if (!isWholeNumber(retries) || retries < 0) {
      throw new IdemcoreConfigError("maxRetries must be a whole number >= 0.");
    }
    this.maxRetries = retries;
    const f = options.fetch ?? (globalThis.fetch as unknown as FetchLike | undefined);
    if (!f) throw new IdemcoreConfigError("No fetch implementation available; pass options.fetch.");
    this.fetchImpl = f;
    this.receiptLogPath = options.receiptLogPath || undefined;
    this.ledger = options.receiptLedger ?? new ReceiptLedger();
    this.strictReceipts = Boolean(options.strictReceipts);
    this.verifyReceipts = options.verifyReceipts ?? true;
    this.publicKey = options.publicKey;
    this.systemPrompt = options.systemPrompt || undefined;
    this.opik = options.span ?? options.trace ?? options.client ?? options.opik ?? new FallbackOpikClient();
    this.traceName = options.traceName || DEFAULT_TRACE_NAME;
    this.spanName = options.spanName || this.traceName;
    this.spanType = options.spanType || DEFAULT_SPAN_TYPE;
    this.createSpan = options.createSpan ?? true;
    this.projectName = options.projectName ?? null;
    this.recordFeedback = options.recordFeedback ?? true;
    this.endObservation = options.endObservation ?? true;
    this.attachReceipts = Boolean(options.attachReceipts);
    this.logInputs = options.logInputs ?? true;
    this.logOutputs = options.logOutputs ?? true;
    const meta = options.metadata ? sanitizeMetadata(options.metadata) : {};
    this.metadata = isRecord(meta) ? meta : {};
    this.headers = { ...(options.headers ?? {}) };
    const body = { ...(options.extraBody ?? {}) };
    for (const k of Object.keys(body)) if (RESERVED_BODY_KEYS.has(k)) delete body[k];
    this.extraBody = body;
  }

  private checkModel(model: string): string {
    const m = String(model).trim();
    if (!this.allowUnknownModel && !(IDEMCORE_MODELS as readonly string[]).includes(m)) {
      throw new IdemcoreConfigError(
        "Unsupported model " + JSON.stringify(m) + "; supported models: " + IDEMCORE_MODELS.join(", ") + ".",
      );
    }
    return m;
  }

  private requireKey(): string {
    if (!this.apiKey) {
      throw new IdemcoreConfigError("Missing Idemcore API key: pass apiKey or set IDEMCORE_API_KEY.");
    }
    return this.apiKey;
  }

  /** The temperature sent on every request (always 0). */
  get temperature(): number {
    return REQUIRED_TEMPERATURE;
  }

  get lastReceipt(): IdemcoreReceipt | null {
    return this.ledger.lastReceipt;
  }

  get receipts(): IdemcoreReceipt[] {
    return this.ledger.receipts;
  }

  /** Flush the underlying Opik target, when it supports flushing. */
  async flush(): Promise<void> {
    for (const m of ["awaitPendingTraceBatches", "flush"]) {
      if (isCallable(this.opik, m)) {
        const [, r] = safeCall(this.opik, m);
        await r;
        return;
      }
    }
  }

  /** Build the JSON body for /chat/completions with temperature 0. */
  buildPayload(messages: ChatMessages, options: ChatOptions = {}): Record<string, unknown> {
    const payload: Record<string, unknown> = { ...this.extraBody };
    for (const [k, v] of Object.entries(options.extraBody ?? {})) {
      if (!RESERVED_BODY_KEYS.has(k)) payload[k] = v;
    }
    payload.model = options.model !== undefined ? this.checkModel(options.model) : this.model;
    payload.messages = normalizeMessages(messages, this.systemPrompt);
    payload.stream = false;
    const limit = options.maxTokens ?? this.maxTokens;
    if (limit !== undefined) payload.max_tokens = limit;
    if (options.stop !== undefined) {
      payload.stop = Array.isArray(options.stop) ? options.stop : [options.stop];
    }
    payload.temperature = REQUIRED_TEMPERATURE;
    return payload;
  }

  private appendLog(line: Record<string, unknown>): void {
    if (!this.receiptLogPath) return;
    const dir = dirname(this.receiptLogPath);
    if (dir && dir !== ".") mkdirSync(dir, { recursive: true });
    appendFileSync(this.receiptLogPath, JSON.stringify(line) + "\n", "utf8");
  }

  private async send(payload: Record<string, unknown>, signal?: AbortSignal): Promise<Response> {
    const key = this.requireKey();
    let attempt = 0;
    for (;;) {
      let res: Response;
      try {
        res = await this.fetchImpl(this.endpoint, {
          method: "POST",
          headers: {
            "content-type": "application/json",
            accept: "application/json",
            authorization: "Bearer " + key,
            "user-agent": "@idemcore/opik/" + PACKAGE_VERSION,
            ...this.headers,
          },
          body: JSON.stringify(payload),
          ...(signal ? { signal } : {}),
        });
      } catch (err) {
        if (signal?.aborted || attempt >= this.maxRetries) {
          throw new IdemcoreAPIError(
            "Idemcore API request failed: " + (err instanceof Error ? err.message : String(err)),
          );
        }
        await sleep(Math.min(2 ** attempt * 500, 8000));
        attempt += 1;
        continue;
      }
      if (RETRY_STATUS.has(res.status) && attempt < this.maxRetries) {
        await sleep(Math.min(2 ** attempt * 500, 8000));
        attempt += 1;
        continue;
      }
      return res;
    }
  }

  private async parse(res: Response): Promise<{
    data: Record<string, unknown>;
    receipt: IdemcoreReceipt | null;
    digest: string | null;
  }> {
    const text = await res.text();
    if (!res.ok) {
      let message = text.slice(0, 500);
      try {
        const j = JSON.parse(text) as unknown;
        if (isRecord(j)) {
          const e = j.error;
          if (isRecord(e) && e.message) message = String(e.message).slice(0, 500);
          else if (typeof e === "string") message = e.slice(0, 500);
        }
      } catch {
        // keep raw text
      }
      throw new IdemcoreAPIError(
        "Idemcore API request failed with HTTP " + res.status + (message ? ": " + message : ""),
        res.status,
      );
    }
    let data: unknown;
    try {
      data = JSON.parse(text);
    } catch {
      throw new IdemcoreAPIError("Idemcore API returned a non-JSON response.", res.status);
    }
    if (!isRecord(data)) {
      throw new IdemcoreAPIError("Idemcore API returned an unexpected response body.", res.status);
    }
    if (!Array.isArray(data.choices) || data.choices.length === 0) {
      throw new IdemcoreAPIError("Idemcore API response has no choices.", res.status);
    }
    const { receipt, receiptSha256 } = extractReceipt(data, res.headers);
    return { data, receipt, digest: receiptSha256 };
  }

  private finish(
    payload: Record<string, unknown>,
    options: ChatOptions,
    data: Record<string, unknown>,
    receipt: IdemcoreReceipt | null,
    digest: string | null,
    requestIndex: number,
  ): OpikChatResult {
    const responseId = data.id !== undefined && data.id !== null ? String(data.id) : null;
    const model = String(data.model || this.model);
    if (receipt !== null) {
      const entry = this.ledger.record(receipt, { receiptSha256: digest, responseId, model });
      digest = entry.receiptSha256;
    }
    const choices = Array.isArray(data.choices) ? data.choices : [];
    const choice = isRecord(choices[0]) ? choices[0] : {};
    const message = isRecord(choice.message) ? choice.message : undefined;
    const text = message ? contentToText(message.content) : "";
    const usage = isRecord(data.usage) ? { ...data.usage } : null;

    const extra: Record<string, unknown> = { ...this.metadata };
    if (options.metadata) {
      const clean = sanitizeMetadata(options.metadata);
      if (isRecord(clean)) Object.assign(extra, clean);
    }
    extra["idemcore.temperature"] = REQUIRED_TEMPERATURE;

    const target = options.span ?? options.trace ?? options.opik ?? this.opik;
    const doVerify = this.verifyReceipts || this.strictReceipts;
    const rec: OpikRecordResult = recordReceiptInOpik(target, receipt, {
      receiptSha256: receipt !== null ? digest : null,
      ...(this.publicKey !== undefined ? { publicKey: this.publicKey } : {}),
      verify: doVerify,
      ...(this.logInputs ? { inputs: payload.messages } : {}),
      ...(this.logOutputs ? { outputs: text } : {}),
      model,
      responseId,
      traceName: this.traceName,
      spanName: this.spanName,
      spanType: this.spanType,
      createSpan: this.createSpan,
      projectName: this.projectName,
      recordFeedback: this.recordFeedback,
      endObservation: this.endObservation,
      attachReceipt: this.attachReceipts,
      extraMetadata: extra,
    });

    this.appendLog({
      request_index: requestIndex,
      response_id: responseId,
      model,
      receipt,
      receipt_sha256: receipt !== null ? digest : null,
      receipt_verified: doVerify ? rec.verification.valid : null,
    });

    const result: OpikChatResult = {
      content: text,
      model,
      responseId,
      finishReason:
        choice.finish_reason !== undefined && choice.finish_reason !== null ? String(choice.finish_reason) : null,
      usage,
      receipt,
      receiptSha256: receipt !== null ? digest : null,
      verification: rec.verification,
      receiptVerified: Boolean(rec.verification.valid),
      raw: data,
      metadata: rec.metadata,
      scoreValue: rec.scoreValue,
      attachmentPath: rec.attachmentPath,
      traceId: rec.traceId,
      spanId: rec.spanId,
    };
    this.lastResult = result;
    if (this.strictReceipts && !rec.verification.valid) {
      throw new IdemcoreReceiptError(
        "Idemcore receipt verification failed: " + rec.verification.reason,
        rec.verification,
        result,
      );
    }
    return result;
  }

  /** Send a chat completion and log it to Comet Opik with receipt metadata and a verification feedback score. */
  async chat(messages: ChatMessages, options: ChatOptions = {}): Promise<OpikChatResult> {
    const payload = this.buildPayload(messages, options);
    const requestIndex = this.requestCounter++;
    const res = await this.send(payload, options.signal);
    const { data, receipt, digest } = await this.parse(res);
    return this.finish(payload, options, data, receipt, digest, requestIndex);
  }
}

/** Create an {@link IdemcoreOpikClient}. */
export function createIdemcoreOpikClient(
  options: IdemcoreOpikClientOptions = {},
): IdemcoreOpikClient {
  return new IdemcoreOpikClient(options);
}
