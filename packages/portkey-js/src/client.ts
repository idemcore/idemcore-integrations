/**
 * Idemcore chat client for TypeScript/Node.js with Portkey AI Gateway (proxy header mode) or
 * direct/manual/async Portkey feedback recording, plus offline signed receipt verification.
 * Uses the built-in global fetch (Node >= 18) and node:crypto; zero runtime dependencies.
 */
import { appendFileSync, mkdirSync } from "node:fs";
import { dirname } from "node:path";
import type { KeyObject } from "node:crypto";
import {
  DEFAULT_PORTKEY_GATEWAY_URL,
  FallbackPortkeyLogger,
  PortkeyFeedbackClient,
  newTraceId,
  type FetchLike,
} from "./portkey.js";
import {
  ReceiptLedger,
  extractReceipt,
  type IdemcoreReceipt,
  type ReceiptEntry,
  type ReceiptVerificationResult,
} from "./receipts.js";
import {
  IdemcoreReceiptError,
  configHeaderValue,
  metadataHeaderValue,
  recordReceiptInPortkey,
  sanitizeMetadata,
  type PortkeyRecordResult,
  type RecordReceiptOptions,
} from "./recording.js";

export const DEFAULT_BASE_URL = "https://api.idemcore.net/v1";
export { DEFAULT_PORTKEY_GATEWAY_URL };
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

export const MODE_DIRECT = "direct";
export const MODE_PROXY = "proxy";
export const PORTKEY_MODES = [MODE_DIRECT, MODE_PROXY] as const;
export type PortkeyMode = (typeof PORTKEY_MODES)[number];

export const HEADER_PORTKEY_API_KEY = "x-portkey-api-key";
export const HEADER_PORTKEY_PROVIDER = "x-portkey-provider";
export const HEADER_PORTKEY_CUSTOM_HOST = "x-portkey-custom-host";
export const HEADER_PORTKEY_TRACE_ID = "x-portkey-trace-id";
export const HEADER_PORTKEY_METADATA = "x-portkey-metadata";
export const HEADER_PORTKEY_CONFIG = "x-portkey-config";
export const PORTKEY_PROVIDER_CUSTOM = "custom";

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

/** Invalid client configuration (missing API key, unsupported model or mode, bad option). */
export class IdemcoreConfigError extends IdemcoreError {
  constructor(message: string) {
    super(message);
    this.name = "IdemcoreConfigError";
  }
}

/** Non-2xx or unusable response from the Idemcore API or the Portkey gateway. */
export class IdemcoreAPIError extends IdemcoreError {
  readonly status: number | null;
  constructor(message: string, status: number | null = null) {
    super(message);
    this.name = "IdemcoreAPIError";
    this.status = status;
  }
}

export { IdemcoreReceiptError };

export interface IdemcorePortkeyClientOptions {
  /** Idemcore API key. Defaults to the IDEMCORE_API_KEY environment variable. */
  apiKey?: string;
  /** Portkey API key. Defaults to the PORTKEY_API_KEY environment variable. */
  portkeyApiKey?: string;
  /** Idemcore API base URL. Defaults to IDEMCORE_BASE_URL or https://api.idemcore.net/v1. */
  baseUrl?: string;
  /** "direct" (direct + manual/async feedback recording, default) or "proxy" (Portkey gateway header mode). */
  mode?: PortkeyMode | string;
  /** Shortcut for mode "proxy". */
  useProxy?: boolean;
  /** Portkey gateway base URL (default https://api.portkey.ai/v1). Setting it selects proxy mode. */
  portkeyGatewayUrl?: string;
  /** Portkey feedback endpoint URL (default `<portkeyGatewayUrl>/feedback`). Setting it selects the HTTP PortkeyFeedbackClient. */
  portkeyFeedbackUrl?: string;
  /** Logging target: duck-typed logger, PortkeyFeedbackClient, FallbackPortkeyLogger, collector, or null to disable logging. */
  portkeyLogger?: unknown;
  /** Default model. Defaults to qwen3-30b-a3b-fp8. */
  model?: string;
  /** Allow models outside IDEMCORE_MODELS (default false). */
  allowUnknownModel?: boolean;
  /** Default metadata sent in the sanitized `x-portkey-metadata` JSON header (proxy) and recorded with each entry. */
  metadata?: Record<string, unknown>;
  /** Default Portkey trace id (`x-portkey-trace-id`). A random id is generated per call when omitted. */
  traceId?: string;
  /** Optional Portkey gateway config (`x-portkey-config`), as a JSON string or object (sanitized). */
  portkeyConfig?: string | Record<string, unknown>;
  /** Include the redacted canonical receipt payload receipts/<sha256>.json in log entries (default false). */
  attachReceipts?: boolean;
  /** Log request messages (default true). */
  logInputs?: boolean;
  /** Log the response text (default true). */
  logOutputs?: boolean;
  /** Optional system prompt prepended to every request. */
  systemPrompt?: string;
  /** Default max_tokens. */
  maxTokens?: number;
  /** Optional JSONL file that receives one line per call with the receipt and its digest. */
  receiptLogPath?: string;
  /** Number of retries for transient HTTP errors (default 2). */
  maxRetries?: number;
  /** Verify receipts offline (default true). */
  verifyReceipts?: boolean;
  /** Fail closed: record the failed metadata and the 0 feedback value, then throw IdemcoreReceiptError. */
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
  /** Extra metadata for this call (sanitized). */
  metadata?: Record<string, unknown>;
  /** Portkey trace id for this call (proxy mode). */
  traceId?: string;
  /** Portkey gateway config for this call (proxy mode). */
  portkeyConfig?: string | Record<string, unknown>;
  /** Logging target for this call (overrides the client target). */
  portkeyLogger?: unknown;
}

export interface PortkeyChatResult {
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
  /** Portkey metadata written for this call, including the receipt fields and feedback score field. */
  portkeyMetadata: Record<string, unknown>;
  /** Receipt fields written for this call. */
  metadata: Record<string, unknown>;
  /** Weighted feedback record written for this call. */
  feedback: Record<string, unknown>;
  scoreValue: number | null;
  payloadPath: string | null;
  logId: string | null;
  /** Portkey trace id used to correlate this call (response `x-portkey-trace-id`, else the sent id). */
  traceId: string | null;
  mode: PortkeyMode;
  logged: boolean;
  /** The log entry written for this call. */
  entry: Record<string, unknown>;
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
    } else {
      throw new IdemcoreConfigError("Unsupported message entry.");
    }
  }
  if (out.length === 0) throw new IdemcoreConfigError("At least one message is required.");
  return out;
}

function sleep(delay: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, delay));
}

/**
 * Idemcore chat client that records each call in Portkey with receipt metadata and
 * weighted feedback.
 *
 * Modes:
 * - "direct" (default): requests go straight to the Idemcore API and the receipt metadata
 *   and feedback are written after the call through recordReceiptInPortkey (manual/async recording).
 * - "proxy": requests go through the Portkey gateway with x-portkey-api-key,
 *   x-portkey-provider: "custom", x-portkey-custom-host, x-portkey-trace-id,
 *   x-portkey-metadata, and optional x-portkey-config headers. A post-call record
 *   correlated by the trace id is written on the logging target.
 */
export class IdemcorePortkeyClient {
  readonly baseUrl: string;
  readonly model: string;
  readonly mode: PortkeyMode;
  readonly endpoint: string;
  readonly portkeyGatewayUrl: string;
  readonly traceId: string | undefined;
  readonly portkeyConfig: string | Record<string, unknown> | undefined;
  readonly ledger: ReceiptLedger;
  readonly receiptLogPath: string | undefined;
  readonly strictReceipts: boolean;
  readonly verifyReceipts: boolean;
  readonly allowUnknownModel: boolean;
  readonly maxRetries: number;
  readonly attachReceipts: boolean;
  readonly metadata: Record<string, unknown>;
  /** Logging target used after each call, or null when logging is disabled. */
  portkeyLogger: unknown;
  private readonly apiKey: string | undefined;
  private readonly portkeyApiKey: string;
  private readonly fetchImpl: FetchLike;
  private readonly headers: Record<string, string>;
  private readonly extraBody: Record<string, unknown>;
  private readonly systemPrompt: string | undefined;
  private readonly maxTokens: number | undefined;
  private readonly publicKey: string | Uint8Array | KeyObject | undefined;
  private readonly logInputs: boolean;
  private readonly logOutputs: boolean;
  private requestCounter = 0;
  lastResult: PortkeyChatResult | null = null;

  constructor(options: IdemcorePortkeyClientOptions = {}) {
    this.apiKey = options.apiKey ?? env("IDEMCORE_API_KEY");
    this.portkeyApiKey = (options.portkeyApiKey ?? env("PORTKEY_API_KEY") ?? "").trim();
    // Keep API keys out of JSON.stringify output if the client object itself is logged.
    Object.defineProperty(this, "apiKey", { enumerable: false });
    Object.defineProperty(this, "portkeyApiKey", { enumerable: false });
    this.baseUrl = (options.baseUrl ?? env("IDEMCORE_BASE_URL") ?? DEFAULT_BASE_URL).replace(/\/+$/, "");
    this.allowUnknownModel = options.allowUnknownModel ?? false;
    this.model = this.checkModel(options.model ?? DEFAULT_MODEL);

    let mode = options.mode;
    if (mode === undefined || mode === null) {
      mode = options.useProxy || options.portkeyGatewayUrl ? MODE_PROXY : MODE_DIRECT;
    }
    const normalized = String(mode).trim().toLowerCase();
    if (!(PORTKEY_MODES as readonly string[]).includes(normalized)) {
      throw new IdemcoreConfigError(
        "Unsupported mode " + JSON.stringify(mode) + "; supported modes: " + PORTKEY_MODES.join(", ") + ".",
      );
    }
    this.mode = normalized as PortkeyMode;
    this.portkeyGatewayUrl = (options.portkeyGatewayUrl ?? DEFAULT_PORTKEY_GATEWAY_URL).replace(/\/+$/, "");
    this.traceId = options.traceId || undefined;
    this.portkeyConfig = options.portkeyConfig;
    if (this.mode === MODE_PROXY) {
      if (!this.portkeyApiKey) {
        throw new IdemcoreConfigError(
          "Portkey API key is required in proxy mode: pass portkeyApiKey or set PORTKEY_API_KEY.",
        );
      }
      this.endpoint = this.portkeyGatewayUrl + "/chat/completions";
    } else {
      this.endpoint = this.baseUrl.endsWith("/chat/completions") ? this.baseUrl : this.baseUrl + "/chat/completions";
    }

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

    if (options.portkeyLogger !== undefined) {
      this.portkeyLogger = options.portkeyLogger;
    } else if (options.portkeyFeedbackUrl !== undefined || (this.mode === MODE_DIRECT && this.portkeyApiKey)) {
      this.portkeyLogger = new PortkeyFeedbackClient(this.portkeyApiKey, {
        gatewayUrl: this.portkeyGatewayUrl,
        ...(options.portkeyFeedbackUrl !== undefined ? { feedbackUrl: options.portkeyFeedbackUrl } : {}),
        fetch: this.fetchImpl,
      });
    } else {
      this.portkeyLogger = new FallbackPortkeyLogger();
    }

    this.receiptLogPath = options.receiptLogPath || undefined;
    this.ledger = options.receiptLedger ?? new ReceiptLedger();
    this.strictReceipts = Boolean(options.strictReceipts);
    this.verifyReceipts = options.verifyReceipts ?? true;
    this.publicKey = options.publicKey;
    this.systemPrompt = options.systemPrompt || undefined;
    this.attachReceipts = Boolean(options.attachReceipts);
    this.logInputs = options.logInputs ?? true;
    this.logOutputs = options.logOutputs ?? true;
    const meta = options.metadata ? sanitizeMetadata(options.metadata, { secrets: this.secrets() }) : {};
    this.metadata = isRecord(meta) ? meta : {};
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

  /** Configured API keys, used to scrub logged data. */
  private secrets(): string[] {
    return [this.apiKey, this.portkeyApiKey].filter((s): s is string => Boolean(s));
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

  /**
   * Build the Portkey gateway headers for proxy mode. Contains the Portkey API key in
   * `x-portkey-api-key`; never log the returned headers.
   */
  buildProxyHeaders(
    metadata?: Record<string, unknown>,
    ids: { traceId?: string; portkeyConfig?: string | Record<string, unknown> } = {},
  ): Record<string, string> {
    const secrets = this.secrets();
    const merged: Record<string, unknown> = { ...this.metadata };
    if (metadata) {
      const clean = sanitizeMetadata(metadata, { secrets });
      if (isRecord(clean)) Object.assign(merged, clean);
    }
    merged["idemcore.temperature"] = REQUIRED_TEMPERATURE;
    const headers: Record<string, string> = {
      [HEADER_PORTKEY_API_KEY]: this.portkeyApiKey,
      [HEADER_PORTKEY_PROVIDER]: PORTKEY_PROVIDER_CUSTOM,
      [HEADER_PORTKEY_CUSTOM_HOST]: this.baseUrl,
      [HEADER_PORTKEY_TRACE_ID]: ids.traceId || this.traceId || newTraceId(),
      [HEADER_PORTKEY_METADATA]: metadataHeaderValue(merged, { secrets }),
    };
    const config = ids.portkeyConfig !== undefined ? ids.portkeyConfig : this.portkeyConfig;
    if (config !== undefined && config !== null) {
      headers[HEADER_PORTKEY_CONFIG] = configHeaderValue(config, { secrets });
    }
    return headers;
  }

  /** Request headers plus the trace id sent in proxy mode (null in direct mode). */
  private requestHeaders(options: ChatOptions): { headers: Record<string, string>; sentTraceId: string | null } {
    const headers: Record<string, string> = {
      "content-type": "application/json",
      accept: "application/json",
      authorization: "Bearer " + this.requireKey(),
      "user-agent": "@idemcore/portkey/" + PACKAGE_VERSION,
      ...this.headers,
    };
    let sentTraceId: string | null = options.traceId ?? this.traceId ?? null;
    if (this.mode === MODE_PROXY) {
      const proxy = this.buildProxyHeaders(options.metadata, {
        ...(sentTraceId ? { traceId: sentTraceId } : {}),
        ...(options.portkeyConfig !== undefined ? { portkeyConfig: options.portkeyConfig } : {}),
      });
      Object.assign(headers, proxy);
      sentTraceId = proxy[HEADER_PORTKEY_TRACE_ID] ?? null;
    }
    return { headers, sentTraceId };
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

  private appendLog(line: Record<string, unknown>): void {
    if (!this.receiptLogPath) return;
    const dir = dirname(this.receiptLogPath);
    if (dir && dir !== ".") mkdirSync(dir, { recursive: true });
    appendFileSync(this.receiptLogPath, JSON.stringify(line) + "\n", "utf8");
  }

  private async send(
    payload: Record<string, unknown>,
    options: ChatOptions,
  ): Promise<{ res: Response; sentTraceId: string | null }> {
    const { headers, sentTraceId } = this.requestHeaders(options);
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
        await sleep(Math.min(2 ** attempt * 500, 8000));
        attempt += 1;
        continue;
      }
      if (RETRY_STATUS.has(res.status) && attempt < this.maxRetries) {
        await sleep(Math.min(2 ** attempt * 500, 8000));
        attempt += 1;
        continue;
      }
      return { res, sentTraceId };
    }
  }

  private async parse(res: Response): Promise<{
    data: Record<string, unknown>;
    receipt: IdemcoreReceipt | null;
    digest: string | null;
    traceId: string | null;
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
    const hid = res.headers.get(HEADER_PORTKEY_TRACE_ID);
    return { data, receipt, digest: receiptSha256, traceId: hid && hid.trim() ? hid.trim() : null };
  }

  private async finish(
    payload: Record<string, unknown>,
    options: ChatOptions,
    data: Record<string, unknown>,
    receipt: IdemcoreReceipt | null,
    digest: string | null,
    traceId: string | null,
    requestIndex: number,
  ): Promise<PortkeyChatResult> {
    const responseId = data.id !== undefined && data.id !== null ? String(data.id) : null;
    const model = String(data.model || this.model);
    if (receipt !== null) {
      const entry = this.ledger.record(receipt, { receiptSha256: digest, responseId, model });
      digest = entry.receiptSha256;
    }
    this.appendLog({
      request_index: requestIndex,
      response_id: responseId,
      model,
      receipt,
      receipt_sha256: receipt !== null ? digest : null,
    });
    const choices = Array.isArray(data.choices) ? data.choices : [];
    const choice = isRecord(choices[0]) ? choices[0] : {};
    const message = isRecord(choice.message) ? choice.message : undefined;
    const text = message ? contentToText(message.content) : "";
    const usage = isRecord(data.usage) ? { ...data.usage } : null;

    const extra: Record<string, unknown> = { ...this.metadata };
    if (options.metadata) {
      const clean = sanitizeMetadata(options.metadata, { secrets: this.secrets() });
      if (isRecord(clean)) Object.assign(extra, clean);
    }
    extra["idemcore.temperature"] = REQUIRED_TEMPERATURE;
    extra["idemcore.mode"] = this.mode;

    const target = options.portkeyLogger !== undefined ? options.portkeyLogger : this.portkeyLogger;
    const rec: PortkeyRecordResult = await recordReceiptInPortkey(target, receipt, {
      receiptSha256: receipt !== null ? digest : null,
      ...(this.publicKey !== undefined ? { publicKey: this.publicKey } : {}),
      verify: this.verifyReceipts || this.strictReceipts,
      inputs: this.logInputs ? payload.messages : null,
      outputs: this.logOutputs ? text : null,
      model,
      responseId,
      traceId,
      attachReceipt: this.attachReceipts,
      extraMetadata: extra,
      secrets: this.secrets(),
    });

    const result: PortkeyChatResult = {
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
      portkeyMetadata: rec.portkeyMetadata,
      metadata: rec.metadata,
      feedback: rec.feedback,
      scoreValue: rec.scoreValue,
      payloadPath: rec.payloadPath,
      logId: rec.logId,
      traceId,
      mode: this.mode,
      logged: rec.recorded,
      entry: rec.entry,
    };
    this.lastResult = result;
    if (this.strictReceipts && !rec.verification.valid) {
      throw new IdemcoreReceiptError(
        "Idemcore receipt verification failed: " + rec.verification.reason,
        rec.verification,
        null,
      );
    }
    return result;
  }

  /** Send a chat completion and record it in Portkey with receipt metadata and weighted feedback. */
  async chat(messages: ChatMessages, options: ChatOptions = {}): Promise<PortkeyChatResult> {
    const payload = this.buildPayload(messages, options);
    const requestIndex = this.requestCounter++;
    const { res, sentTraceId } = await this.send(payload, options);
    const { data, receipt, digest, traceId } = await this.parse(res);
    const chosenTrace = traceId ?? sentTraceId ?? options.traceId ?? null;
    return this.finish(payload, options, data, receipt, digest, chosenTrace, requestIndex);
  }

  /** Record a receipt post-call on the configured (or given) Portkey logging target. */
  async recordReceipt(
    receipt: IdemcoreReceipt | null | undefined,
    options: RecordReceiptOptions & { target?: unknown } = {},
  ): Promise<PortkeyRecordResult> {
    const { target, ...rest } = options;
    let chosen = target !== undefined ? target : this.portkeyLogger;
    if (chosen === undefined) chosen = new FallbackPortkeyLogger();
    return recordReceiptInPortkey(chosen, receipt, {
      ...(this.publicKey !== undefined ? { publicKey: this.publicKey } : {}),
      attachReceipt: this.attachReceipts,
      strictReceipts: this.strictReceipts,
      secrets: this.secrets(),
      ...rest,
    });
  }
}

/** Create an {@link IdemcorePortkeyClient}. */
export function createIdemcorePortkeyClient(
  options: IdemcorePortkeyClientOptions = {},
): IdemcorePortkeyClient {
  return new IdemcorePortkeyClient(options);
}
