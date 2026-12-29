/**
 * Traced Idemcore chat client that emits GenAI and receipt span attributes.
 * Uses the built-in global fetch (Node >= 18) and node:crypto; zero runtime dependencies.
 */
import { appendFileSync, mkdirSync } from "node:fs";
import { dirname } from "node:path";
import type { KeyObject } from "node:crypto";
import {
  FallbackTracer,
  resolveTracer,
  withSpan,
  type SpanLike,
  type TracerLike,
  type TracerProviderLike,
} from "./otel.js";
import {
  ReceiptLedger,
  extractReceipt,
  type IdemcoreReceipt,
  type ReceiptVerificationResult,
} from "./receipts.js";
import {
  recordReceiptOnSpan,
  setRequestAttributes,
  setResponseAttributes,
  setSpanError,
} from "./tracing.js";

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
  /** Result of the call whose receipt failed verification. */
  readonly result: TracedChatResult | null;
  constructor(message: string, verification: ReceiptVerificationResult, result: TracedChatResult | null = null) {
    super(message);
    this.name = "IdemcoreReceiptError";
    this.verification = verification;
    this.result = result;
  }
}

export interface IdemcoreTracedClientOptions {
  /** Idemcore API key. Defaults to the IDEMCORE_API_KEY environment variable. */
  apiKey?: string;
  /** API base URL. Defaults to IDEMCORE_BASE_URL or https://api.idemcore.net/v1. */
  baseUrl?: string;
  /** Default model. Defaults to qwen3-30b-a3b-fp8. */
  model?: string;
  /** Allow models outside IDEMCORE_MODELS (default false). */
  allowUnknownModel?: boolean;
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
  /** Fail closed: mark the span as error and throw IdemcoreReceiptError on a bad receipt. */
  strictReceipts?: boolean;
  /** Ed25519 public key to verify receipts against; defaults to the bundled Idemcore production keys. */
  publicKey?: string | Uint8Array | KeyObject;
  /** Custom fetch implementation, useful for tests. Defaults to globalThis.fetch. */
  fetch?: FetchLike;
  /** Duck-typed OpenTelemetry tracer (or a FallbackTracer). */
  tracer?: TracerLike;
  /** OpenTelemetry tracer provider; used when no tracer is given. */
  tracerProvider?: TracerProviderLike;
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
}

export interface TracedChatResult {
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
  span: SpanLike;
}

function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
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

function serverAddressOf(url: string): string | null {
  try {
    return new URL(url).hostname || null;
  } catch {
    return null;
  }
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

/** Idemcore chat client that wraps each call in an OpenTelemetry span. */
export class IdemcoreTracedClient {
  readonly baseUrl: string;
  readonly model: string;
  readonly endpoint: string;
  readonly ledger: ReceiptLedger;
  readonly receiptLogPath: string | undefined;
  readonly strictReceipts: boolean;
  readonly verifyReceipts: boolean;
  readonly allowUnknownModel: boolean;
  readonly maxRetries: number;
  tracer: TracerLike;
  private readonly apiKey: string | undefined;
  private readonly fetchImpl: FetchLike;
  private readonly headers: Record<string, string>;
  private readonly extraBody: Record<string, unknown>;
  private readonly systemPrompt: string | undefined;
  private readonly maxTokens: number | undefined;
  private readonly publicKey: string | Uint8Array | KeyObject | undefined;
  private requestCounter = 0;
  lastResult: TracedChatResult | null = null;

  constructor(options: IdemcoreTracedClientOptions = {}) {
    this.apiKey = options.apiKey ?? env("IDEMCORE_API_KEY");
    this.baseUrl = (options.baseUrl ?? env("IDEMCORE_BASE_URL") ?? DEFAULT_BASE_URL).replace(/\/+$/, "");
    this.endpoint = this.baseUrl.endsWith("/chat/completions")
      ? this.baseUrl
      : this.baseUrl + "/chat/completions";
    this.allowUnknownModel = options.allowUnknownModel ?? false;
    this.model = this.checkModel(options.model ?? DEFAULT_MODEL);
    if (options.maxTokens !== undefined && (!Number.isInteger(options.maxTokens) || options.maxTokens <= 0)) {
      throw new IdemcoreConfigError("maxTokens must be a positive whole number.");
    }
    this.maxTokens = options.maxTokens;
    const retries = options.maxRetries ?? DEFAULT_MAX_RETRIES;
    if (!Number.isInteger(retries) || retries < 0) {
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
    this.tracer = resolveTracer(options.tracer, options.tracerProvider);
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
            "user-agent": "@idemcore/opentelemetry/" + PACKAGE_VERSION,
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
    span: SpanLike,
    data: Record<string, unknown>,
    receipt: IdemcoreReceipt | null,
    digest: string | null,
    requestIndex: number,
  ): TracedChatResult {
    setResponseAttributes(span, data);
    const responseId = data.id !== undefined && data.id !== null ? String(data.id) : null;
    const model = String(data.model || this.model);
    if (receipt !== null) {
      const entry = this.ledger.record(receipt, { receiptSha256: digest, responseId, model });
      digest = entry.receiptSha256;
    }
    const doVerify = this.verifyReceipts || this.strictReceipts;
    const verification = recordReceiptOnSpan(span, receipt, {
      receiptSha256: receipt !== null ? digest : null,
      ...(this.publicKey !== undefined ? { publicKey: this.publicKey } : {}),
      verify: doVerify,
      strict: this.strictReceipts,
    });
    this.appendLog({
      request_index: requestIndex,
      response_id: responseId,
      model,
      receipt,
      receipt_sha256: receipt !== null ? digest : null,
      receipt_verified: doVerify ? verification.valid : null,
    });
    const choices = Array.isArray(data.choices) ? data.choices : [];
    const choice = isRecord(choices[0]) ? choices[0] : {};
    const message = isRecord(choice.message) ? choice.message : undefined;
    const result: TracedChatResult = {
      content: message ? contentToText(message.content) : "",
      model,
      responseId,
      finishReason: choice.finish_reason !== undefined && choice.finish_reason !== null ? String(choice.finish_reason) : null,
      usage: isRecord(data.usage) ? { ...data.usage } : null,
      receipt,
      receiptSha256: receipt !== null ? digest : null,
      verification,
      receiptVerified: Boolean(verification.valid),
      raw: data,
      span,
    };
    this.lastResult = result;
    if (this.strictReceipts && !verification.valid) {
      throw new IdemcoreReceiptError(
        "Idemcore receipt verification failed: " + verification.reason,
        verification,
        result,
      );
    }
    return result;
  }

  /** Send a traced chat completion. */
  async chat(messages: ChatMessages, options: ChatOptions = {}): Promise<TracedChatResult> {
    const payload = this.buildPayload(messages, options);
    this.requireKey();
    const requestIndex = this.requestCounter++;
    const model = String(payload.model);
    return await withSpan(this.tracer, "chat " + model, {}, async (span) => {
      setRequestAttributes(span, {
        model,
        temperature: REQUIRED_TEMPERATURE,
        maxTokens: typeof payload.max_tokens === "number" ? payload.max_tokens : null,
        serverAddress: serverAddressOf(this.endpoint),
      });
      try {
        const res = await this.send(payload, options.signal);
        const { data, receipt, digest } = await this.parse(res);
        return this.finish(span, data, receipt, digest, requestIndex);
      } catch (err) {
        if (!(err instanceof IdemcoreReceiptError)) {
          const errorType =
            err instanceof IdemcoreAPIError && err.status !== null
              ? String(err.status)
              : err instanceof Error
                ? err.name
                : typeof err;
          try {
            span.recordException?.(err);
          } catch {
            // ignore
          }
          setSpanError(span, errorType, err instanceof Error ? err.message : String(err));
        }
        throw err;
      }
    });
  }
}

/** Create an {@link IdemcoreTracedClient}. */
export function createIdemcoreTracedClient(options: IdemcoreTracedClientOptions = {}): IdemcoreTracedClient {
  return new IdemcoreTracedClient(options);
}

/** A chat function that can be wrapped with tracing by {@link instrumentIdemcore}. */
export type ChatFunction = (
  messages: ChatMessages,
  options?: ChatOptions,
) => Promise<unknown> | unknown;

export interface InstrumentedChat {
  (messages: ChatMessages, options?: ChatOptions): Promise<TracedChatResult | InstrumentedRawResult>;
  readonly tracer: TracerLike;
}

export interface InstrumentedRawResult {
  content: string;
  receipt: IdemcoreReceipt | null;
  receiptSha256: string | null;
  verification: ReceiptVerificationResult;
  receiptVerified: boolean;
  raw: unknown;
  span: SpanLike;
}

export interface InstrumentOptions extends IdemcoreTracedClientOptions {}

/**
 * Return a traced Idemcore client.
 *
 * - `instrumentIdemcore()` or `instrumentIdemcore(options)` creates a new {@link IdemcoreTracedClient}.
 * - `instrumentIdemcore(client, { tracer })` rebinds an existing client to a tracer or tracer provider.
 */
export function instrumentIdemcore(options?: InstrumentOptions): IdemcoreTracedClient;
export function instrumentIdemcore(
  client: IdemcoreTracedClient,
  options?: Pick<InstrumentOptions, "tracer" | "tracerProvider">,
): IdemcoreTracedClient;
export function instrumentIdemcore(
  fn: ChatFunction,
  options?: InstrumentOptions,
): InstrumentedChat;
export function instrumentIdemcore(
  target?: InstrumentOptions | IdemcoreTracedClient | ChatFunction,
  options: InstrumentOptions = {},
): IdemcoreTracedClient | InstrumentedChat {
  if (target === undefined) return new IdemcoreTracedClient(options);
  if (target instanceof IdemcoreTracedClient) {
    if (options.tracer || options.tracerProvider) {
      target.tracer = resolveTracer(options.tracer, options.tracerProvider);
    }
    return target;
  }
  if (typeof target === "function") {
    return instrumentChatFunction(target, options);
  }
  return new IdemcoreTracedClient({ ...(target as InstrumentOptions), ...options });
}

function responseParts(value: unknown): {
  body: unknown;
  headers: Headers | Record<string, string> | null;
} {
  if (isRecord(value) && "raw" in value && !("choices" in value)) {
    return { body: value.raw, headers: null };
  }
  return { body: value, headers: null };
}

/**
 * Wrap an arbitrary chat caller with a span that records GenAI request/response
 * attributes and Idemcore receipt attributes.
 */
export function instrumentChatFunction(fn: ChatFunction, options: InstrumentOptions = {}): InstrumentedChat {
  const tracer = resolveTracer(options.tracer, options.tracerProvider);
  const model = options.model ?? DEFAULT_MODEL;
  const strict = Boolean(options.strictReceipts);
  const verify = (options.verifyReceipts ?? true) || strict;
  const wrapped = async (messages: ChatMessages, callOptions: ChatOptions = {}) => {
    const reqModel = callOptions.model ?? model;
    return await withSpan(tracer, "chat " + reqModel, {}, async (span) => {
      setRequestAttributes(span, {
        model: reqModel,
        temperature: REQUIRED_TEMPERATURE,
        maxTokens: callOptions.maxTokens ?? null,
      });
      let value: unknown;
      try {
        value = await fn(messages, { ...callOptions, temperature: REQUIRED_TEMPERATURE });
      } catch (err) {
        try {
          span.recordException?.(err);
        } catch {
          // ignore
        }
        setSpanError(span, err instanceof Error ? err.name : typeof err, err instanceof Error ? err.message : String(err));
        throw err;
      }
      const { body } = responseParts(value);
      const source = isRecord(body) ? body : isRecord(value) ? value : null;
      setResponseAttributes(span, source);
      let receipt: IdemcoreReceipt | null = null;
      let digest: string | null = null;
      if (isRecord(value) && isRecord(value.receipt)) {
        receipt = value.receipt as IdemcoreReceipt;
        digest = typeof value.receiptSha256 === "string" ? value.receiptSha256 : null;
      }
      if (!receipt) {
        const ex = extractReceipt(source);
        receipt = ex.receipt;
        digest = ex.receiptSha256;
      }
      const verification = recordReceiptOnSpan(span, receipt, {
        receiptSha256: digest,
        ...(options.publicKey !== undefined ? { publicKey: options.publicKey } : {}),
        verify,
        strict,
      });
      if (strict && !verification.valid) {
        throw new IdemcoreReceiptError("Idemcore receipt verification failed: " + verification.reason, verification);
      }
      let content = "";
      if (isRecord(value) && typeof value.content === "string") content = value.content;
      else if (source && Array.isArray(source.choices) && isRecord(source.choices[0])) {
        const msg = (source.choices[0] as Record<string, unknown>).message;
        if (isRecord(msg)) content = contentToText(msg.content);
      }
      const out: InstrumentedRawResult = {
        content,
        receipt,
        receiptSha256: receipt ? digest : null,
        verification,
        receiptVerified: Boolean(verification.valid),
        raw: value,
        span,
      };
      return out;
    });
  };
  Object.defineProperty(wrapped, "tracer", { value: tracer, enumerable: true });
  return wrapped as InstrumentedChat;
}

export { FallbackTracer };
