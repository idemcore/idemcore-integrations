/**
 * Idemcore chat client for TypeScript/Node.js that emits PostHog LLM Analytics $ai_generation
 * events with offline signed receipt verification.
 * Uses the built-in global fetch (Node >= 18) and node:crypto; zero runtime dependencies.
 */
import type { KeyObject } from "node:crypto";
import {
  DEFAULT_POSTHOG_HOST,
  FallbackPostHogRecorder,
  PostHogCaptureClient,
  plain,
  type FetchLike,
  type PostHogEvent,
} from "./posthog.js";
import {
  ReceiptLedger,
  extractReceipt,
  verifyReceipt,
  type IdemcoreReceipt,
  type ReceiptEntry,
  type ReceiptVerificationResult,
} from "./receipts.js";
import {
  IdemcoreReceiptError,
  recordReceiptInPostHog,
  sanitizeMetadata,
  type BuildEventOptions,
  type PostHogRecordResult,
} from "./recording.js";

export const DEFAULT_BASE_URL = "https://api.idemcore.net/v1";
export { DEFAULT_POSTHOG_HOST };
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

export type { FetchLike };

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

export { IdemcoreReceiptError };

export interface IdemcorePostHogClientOptions {
  /** Idemcore API key. Defaults to the IDEMCORE_API_KEY environment variable. */
  apiKey?: string;
  /** PostHog project API key. Defaults to the POSTHOG_API_KEY environment variable. */
  posthogApiKey?: string;
  /** Idemcore API base URL. Defaults to IDEMCORE_BASE_URL or https://api.idemcore.net/v1. */
  baseUrl?: string;
  /** PostHog host (default POSTHOG_HOST or https://us.i.posthog.com). */
  posthogHost?: string;
  /** Full PostHog capture endpoint URL (default `<posthogHost>/capture/`). */
  posthogCaptureUrl?: string;
  /**
   * PostHog target: duck-typed PostHog client with capture(), PostHogCaptureClient,
   * FallbackPostHogRecorder, array or object collector, or null to disable recording.
   * Defaults to a PostHogCaptureClient when a PostHog key is configured, else a new FallbackPostHogRecorder.
   */
  posthogClient?: unknown;
  /** Default model. Defaults to qwen3-30b-a3b-fp8. */
  model?: string;
  /** Allow models outside IDEMCORE_MODELS (default false). */
  allowUnknownModel?: boolean;
  /** Default PostHog distinct id (default "idemcore"). */
  distinctId?: string;
  /** Default PostHog LLM Analytics trace id ($ai_trace_id). A random id is generated per call when omitted. */
  traceId?: string;
  /** Default custom properties added to each $ai_generation event (sanitized). */
  properties?: Record<string, unknown>;
  /** Omit $ai_input and $ai_output_choices from events while keeping receipt proofs (default false). */
  privacyMode?: boolean;
  /** Attach the redacted canonical receipt payload receipts/<sha256>.json to events (default false). */
  attachReceipts?: boolean;
  /** Emit a $ai_generation event after each call (default true). */
  recordEvents?: boolean;
  /** Optional system prompt prepended to every request. */
  systemPrompt?: string;
  /** Default max_tokens. */
  maxTokens?: number;
  /** Optional JSONL file that receives one line per recorded receipt. */
  receiptLogPath?: string;
  /** Number of retries for transient HTTP errors (default 2). */
  maxRetries?: number;
  /** Verify receipts offline (default true). */
  verifyReceipts?: boolean;
  /** Fail closed: emit the failed $ai_generation event, then throw IdemcoreReceiptError. */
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
  /** Extra custom properties for this call (sanitized). */
  properties?: Record<string, unknown>;
  distinctId?: string;
  traceId?: string;
  spanId?: string;
  parentId?: string;
  privacyMode?: boolean;
  /** PostHog target for this call (overrides the client target). */
  posthogClient?: unknown;
  /** Emit the event for this call (default: client recordEvents). */
  record?: boolean;
}

export interface PostHogChatResult {
  content: string;
  model: string;
  responseId: string | null;
  finishReason: string | null;
  usage: Record<string, unknown> | null;
  receipt: IdemcoreReceipt | null;
  receiptSha256: string | null;
  verification: ReceiptVerificationResult;
  receiptVerified: boolean;
  status: number;
  messages: Array<Record<string, unknown>>;
  raw: Record<string, unknown>;
  traceId: string | null;
  spanId: string | null;
  /** The $ai_generation event built (and emitted, unless recording is disabled) for this call. */
  event: PostHogEvent;
  /** Properties of the $ai_generation event. */
  properties: Record<string, unknown>;
  /** Places the event was written to. */
  written: string[];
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
  if (messages === undefined || messages === null) throw new IdemcoreConfigError("At least one message is required.");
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
    } else {
      throw new IdemcoreConfigError("Unsupported message entry.");
    }
  }
  if (out.length === 0) throw new IdemcoreConfigError("At least one message is required.");
  return out;
}

function outputChoices(data: Record<string, unknown>, content: string): Array<Record<string, unknown>> {
  const out: Array<Record<string, unknown>> = [];
  if (Array.isArray(data.choices)) {
    for (const choice of data.choices) {
      if (!isRecord(choice)) continue;
      let role = "assistant";
      let text = content;
      if (isRecord(choice.message)) {
        role = String(choice.message.role ?? "assistant");
        text = contentToText(choice.message.content);
      } else if ("text" in choice) {
        text = contentToText(choice.text);
      }
      out.push({ role, content: text });
    }
  }
  if (out.length === 0) out.push({ role: "assistant", content });
  return out;
}

function sleep(delay: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, delay));
}

/**
 * Idemcore chat client that emits PostHog LLM Analytics $ai_generation events with the
 * signed receipt properties and the idemcore_receipt_verified score.
 */
export class IdemcorePostHogClient {
  readonly baseUrl: string;
  readonly model: string;
  readonly endpoint: string;
  readonly ledger: ReceiptLedger;
  readonly receiptLogPath: string | undefined;
  readonly strictReceipts: boolean;
  readonly verifyReceipts: boolean;
  readonly allowUnknownModel: boolean;
  readonly maxRetries: number;
  readonly attachReceipts: boolean;
  readonly recordEvents: boolean;
  readonly privacyMode: boolean;
  readonly distinctId: string | undefined;
  readonly traceId: string | undefined;
  readonly properties: Record<string, unknown>;
  /** PostHog target used after each call, or null when recording is disabled. */
  posthogClient: unknown;
  private readonly apiKey: string | undefined;
  private readonly posthogApiKey: string;
  private readonly fetchImpl: FetchLike;
  private readonly headers: Record<string, string>;
  private readonly extraBody: Record<string, unknown>;
  private readonly systemPrompt: string | undefined;
  private readonly maxTokens: number | undefined;
  private readonly publicKey: string | Uint8Array | KeyObject | undefined;
  lastResult!: PostHogChatResult | null;

  constructor(options: IdemcorePostHogClientOptions = {}) {
    this.apiKey = options.apiKey ?? env("IDEMCORE_API_KEY");
    this.posthogApiKey = (options.posthogApiKey ?? env("POSTHOG_API_KEY") ?? "").trim();
    // Keep API keys out of JSON.stringify output if the client object itself is logged.
    Object.defineProperty(this, "apiKey", { enumerable: false });
    Object.defineProperty(this, "posthogApiKey", { enumerable: false });
    Object.defineProperty(this, "lastResult", { enumerable: false, writable: true, value: null });
    Object.defineProperty(this, "fetchImpl", { enumerable: false });
    this.baseUrl = (options.baseUrl ?? env("IDEMCORE_BASE_URL") ?? DEFAULT_BASE_URL).replace(/\/+$/, "");
    this.endpoint = this.baseUrl.endsWith("/chat/completions") ? this.baseUrl : this.baseUrl + "/chat/completions";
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

    if (options.posthogClient !== undefined) {
      this.posthogClient = options.posthogClient;
    } else if (options.posthogCaptureUrl !== undefined || this.posthogApiKey) {
      this.posthogClient = new PostHogCaptureClient(this.posthogApiKey, {
        ...(options.posthogHost !== undefined ? { host: options.posthogHost } : {}),
        ...(options.posthogCaptureUrl !== undefined ? { captureUrl: options.posthogCaptureUrl } : {}),
        fetch: this.fetchImpl,
        secrets: this.apiKey ? [this.apiKey] : [],
      });
    } else {
      this.posthogClient = new FallbackPostHogRecorder();
    }

    this.receiptLogPath = options.receiptLogPath || undefined;
    this.ledger =
      options.receiptLedger ??
      new ReceiptLedger(this.receiptLogPath ? { receiptLogPath: this.receiptLogPath } : {});
    this.strictReceipts = Boolean(options.strictReceipts);
    this.verifyReceipts = options.verifyReceipts ?? true;
    this.publicKey = options.publicKey;
    this.systemPrompt = options.systemPrompt || undefined;
    this.attachReceipts = Boolean(options.attachReceipts);
    this.recordEvents = options.recordEvents ?? true;
    this.privacyMode = Boolean(options.privacyMode);
    this.distinctId = options.distinctId || undefined;
    this.traceId = options.traceId || undefined;
    const props = options.properties ? sanitizeMetadata(options.properties, { secrets: this.secrets() }) : {};
    this.properties = isRecord(props) ? props : {};
    this.headers = { ...(options.headers ?? {}) };
    const body = { ...(options.extraBody ?? {}) };
    for (const k of Object.keys(body)) {
      if (k === "temperature" && Number(body[k]) !== REQUIRED_TEMPERATURE) {
        throw new IdemcoreConfigError("Idemcore requires deterministic decoding with temperature 0.");
      }
      if (RESERVED_BODY_KEYS.has(k)) delete body[k];
    }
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

  /** Configured API keys, used to scrub recorded data. */
  private secrets(): string[] {
    return [this.apiKey, this.posthogApiKey].filter((s): s is string => Boolean(s));
  }

  private scrubText(text: string): string {
    let out = text;
    for (const s of this.secrets()) if (s.length >= 4 && out.includes(s)) out = out.split(s).join("[redacted]");
    return out;
  }

  /** The temperature sent on every request (always 0). */
  get temperature(): number {
    return REQUIRED_TEMPERATURE;
  }

  get lastReceipt(): IdemcoreReceipt | null {
    return this.ledger.lastReceipt;
  }

  get lastReceiptEntry(): ReceiptEntry | null {
    return this.ledger.lastReceiptEntry ?? null;
  }

  get receipts(): IdemcoreReceipt[] {
    return this.ledger.receipts;
  }

  /** Build the JSON body for /chat/completions with temperature 0. */
  buildPayload(messages: ChatMessages, options: ChatOptions = {}): Record<string, unknown> {
    if (options.temperature !== undefined && options.temperature !== null && Number(options.temperature) !== REQUIRED_TEMPERATURE) {
      throw new IdemcoreConfigError("Idemcore requires deterministic decoding with temperature 0.");
    }
    const payload: Record<string, unknown> = { ...this.extraBody };
    for (const [k, v] of Object.entries(options.extraBody ?? {})) {
      if (k === "temperature" && Number(v) !== REQUIRED_TEMPERATURE) {
        throw new IdemcoreConfigError("Idemcore requires deterministic decoding with temperature 0.");
      }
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

  /**
   * Return the receipt copy written to the ledger and JSONL log. Configured API keys and
   * authorization values are scrubbed if they were echoed into a receipt; the signature and
   * public key stay so the stored receipt can still be verified offline.
   */
  private logSafeReceipt(receipt: IdemcoreReceipt): IdemcoreReceipt {
    const secrets = this.secrets();
    const walk = (v: unknown): unknown => {
      if (Array.isArray(v)) return v.map(walk);
      if (isRecord(v)) {
        const out: Record<string, unknown> = {};
        for (const [k, item] of Object.entries(v)) {
          out[k] = k.toLowerCase() === "authorization" ? "[redacted]" : walk(item);
        }
        return out;
      }
      if (typeof v === "string") return this.scrubText(v);
      return v;
    };
    void secrets;
    const cleaned = walk(plain(receipt));
    return isRecord(cleaned) ? cleaned : { ...receipt };
  }

  private async send(payload: Record<string, unknown>, options: ChatOptions): Promise<Response> {
    const headers: Record<string, string> = {
      "content-type": "application/json",
      accept: "application/json",
      authorization: "Bearer " + this.requireKey(),
      "user-agent": "@idemcore/posthog/" + PACKAGE_VERSION,
      ...this.headers,
    };
    const signal = options.signal;
    let attempt = 0;
    for (;;) {
      let res: Response;
      try {
        res = await this.fetchImpl(this.endpoint, {
          method: "POST",
          headers,
          body: JSON.stringify(payload),
          ...(signal ? { signal } : {}),
        });
      } catch (err) {
        if (signal?.aborted || attempt >= this.maxRetries) {
          throw new IdemcoreAPIError(
            "Idemcore API request failed: " + this.scrubText(err instanceof Error ? err.message : String(err)),
          );
        }
        await sleep(Math.min(2 ** attempt * 250, 2000));
        attempt += 1;
        continue;
      }
      if (RETRY_STATUS.has(res.status) && attempt < this.maxRetries) {
        await sleep(Math.min(2 ** attempt * 250, 2000));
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
        "Idemcore API request failed with HTTP " + res.status + (message ? ": " + this.scrubText(message) : ""),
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

  private eventOptions(result: PostHogChatResult, options: ChatOptions): BuildEventOptions {
    const custom: Record<string, unknown> = { ...this.properties };
    if (options.properties) Object.assign(custom, options.properties);
    const traceId = options.traceId ?? this.traceId;
    return {
      receiptSha256: result.receiptSha256,
      model: result.model,
      aiInput: result.messages,
      outputChoices: outputChoices(result.raw, result.content),
      httpStatus: result.status,
      ...(traceId ? { traceId } : {}),
      ...(options.spanId ? { spanId: options.spanId } : {}),
      ...(options.parentId ? { parentId: options.parentId } : {}),
      distinctId: options.distinctId ?? this.distinctId ?? null,
      privacyMode: options.privacyMode ?? this.privacyMode,
      attachReceipt: this.attachReceipts,
      properties: custom,
      secrets: this.secrets(),
    };
  }

  /** Send a chat completion and emit a PostHog $ai_generation event with receipt properties. */
  async chat(messages: ChatMessages, options: ChatOptions = {}): Promise<PostHogChatResult> {
    const payload = this.buildPayload(messages, options);
    const res = await this.send(payload, options);
    const { data, receipt, digest: rawDigest } = await this.parse(res);
    let digest = rawDigest;

    const responseId = data.id !== undefined && data.id !== null ? String(data.id) : null;
    const model = String(data.model || String(payload.model));
    if (receipt !== null) {
      const stored = this.logSafeReceipt(receipt);
      const entry = this.ledger.record(stored, { receiptSha256: digest, responseId, model });
      digest = entry.receiptSha256;
    }

    let verification = verifyReceipt(receipt, {
      ...(this.publicKey !== undefined ? { publicKey: this.publicKey } : {}),
      ...(receipt !== null && digest ? { expectedSha256: digest } : {}),
    });
    if (!this.verifyReceipts && receipt !== null && !this.strictReceipts) {
      verification = { ...verification, valid: false, reason: "verification_skipped" };
    }

    const choices = Array.isArray(data.choices) ? data.choices : [];
    const choice = isRecord(choices[0]) ? choices[0] : {};
    const message = isRecord(choice.message) ? choice.message : undefined;
    const text = message ? contentToText(message.content) : contentToText(choice.text);

    const result: PostHogChatResult = {
      content: text,
      model,
      responseId,
      finishReason:
        choice.finish_reason !== undefined && choice.finish_reason !== null ? String(choice.finish_reason) : null,
      usage: isRecord(data.usage) ? { ...data.usage } : null,
      receipt,
      receiptSha256: receipt !== null ? digest : null,
      verification,
      receiptVerified: Boolean(verification.valid),
      status: res.status,
      messages: plain(payload.messages) as Array<Record<string, unknown>>,
      raw: data,
      traceId: null,
      spanId: null,
      event: {},
      properties: {},
      written: [],
    };

    const target = options.posthogClient !== undefined ? options.posthogClient : this.posthogClient;
    const failedStrict = this.strictReceipts && !verification.valid;
    const shouldRecord = (options.record ?? this.recordEvents) || failedStrict;
    const rec = await recordReceiptInPostHog(shouldRecord ? target : null, receipt, {
      ...this.eventOptions(result, options),
      verification,
    });
    result.event = { event: rec.event, distinct_id: rec.distinctId, properties: rec.properties, written: rec.written };
    result.properties = rec.properties;
    result.written = rec.written;
    result.traceId = typeof rec.properties.$ai_trace_id === "string" ? rec.properties.$ai_trace_id : null;
    result.spanId = typeof rec.properties.$ai_span_id === "string" ? rec.properties.$ai_span_id : null;
    this.lastResult = result;
    if (failedStrict) {
      const error = new IdemcoreReceiptError(
        "Idemcore receipt verification failed: " + verification.reason,
        verification,
        result.event,
      );
      throw error;
    }
    return result;
  }

  /** Emit the $ai_generation event of a result (default: the last completion) on a PostHog target. */
  async recordReceipt(
    options: ChatOptions & { target?: unknown; result?: PostHogChatResult; attachReceipt?: boolean; strictReceipts?: boolean } = {},
  ): Promise<PostHogRecordResult> {
    const chosen = options.result ?? this.lastResult;
    if (!chosen) throw new IdemcoreConfigError("No completion is available to record.");
    let target = options.target !== undefined ? options.target : this.posthogClient;
    if (target === undefined) target = new FallbackPostHogRecorder();
    const built = this.eventOptions(chosen, options);
    return recordReceiptInPostHog(target, chosen.receipt, {
      ...built,
      ...(options.attachReceipt !== undefined ? { attachReceipt: options.attachReceipt } : {}),
      verification: chosen.verification,
      strictReceipts: options.strictReceipts ?? this.strictReceipts,
    });
  }
}

/** Create an {@link IdemcorePostHogClient}. */
export function createIdemcorePostHogClient(
  options: IdemcorePostHogClientOptions = {},
): IdemcorePostHogClient {
  return new IdemcorePostHogClient(options);
}
