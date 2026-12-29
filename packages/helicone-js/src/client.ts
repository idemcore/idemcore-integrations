/**
 * Idemcore chat client for TypeScript/Node.js with Helicone gateway (proxy header mode) or
 * manual/async Helicone logging, plus offline signed receipt verification.
 * Uses the built-in global fetch (Node >= 18) and node:crypto; zero runtime dependencies.
 */
import { appendFileSync, mkdirSync } from "node:fs";
import { dirname } from "node:path";
import type { KeyObject } from "node:crypto";
import { DEFAULT_HELICONE_LOG_URL, FallbackHeliconeLogger, HeliconeLogClient, type FetchLike } from "./helicone.js";
import {
  ReceiptLedger,
  extractReceipt,
  type IdemcoreReceipt,
  type ReceiptEntry,
  type ReceiptVerificationResult,
} from "./receipts.js";
import {
  IdemcoreReceiptError,
  propertyHeaderValue,
  propertyHeaders,
  recordReceiptInHelicone,
  sanitizeMetadata,
  type HeliconeRecordResult,
  type RecordReceiptOptions,
} from "./recording.js";

export const DEFAULT_BASE_URL = "https://api.idemcore.net/v1";
export const DEFAULT_HELICONE_PROXY_URL = "https://gateway.helicone.ai/v1";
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
export const HELICONE_MODES = [MODE_DIRECT, MODE_PROXY] as const;
export type HeliconeMode = (typeof HELICONE_MODES)[number];

export const HEADER_HELICONE_AUTH = "Helicone-Auth";
export const HEADER_HELICONE_TARGET_URL = "Helicone-Target-Url";
export const HEADER_HELICONE_USER_ID = "Helicone-User-Id";
export const HEADER_HELICONE_SESSION_ID = "Helicone-Session-Id";
export const HEADER_HELICONE_ID = "helicone-id";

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

/** Non-2xx or unusable response from the Idemcore API or the Helicone gateway. */
export class IdemcoreAPIError extends IdemcoreError {
  readonly status: number | null;
  constructor(message: string, status: number | null = null) {
    super(message);
    this.name = "IdemcoreAPIError";
    this.status = status;
  }
}

export { IdemcoreReceiptError };

export interface IdemcoreHeliconeClientOptions {
  /** Idemcore API key. Defaults to the IDEMCORE_API_KEY environment variable. */
  apiKey?: string;
  /** Helicone API key. Defaults to the HELICONE_API_KEY environment variable. */
  heliconeApiKey?: string;
  /** Idemcore API base URL. Defaults to IDEMCORE_BASE_URL or https://api.idemcore.net/v1. */
  baseUrl?: string;
  /** "direct" (manual/async logging, default) or "proxy" (Helicone gateway header mode). */
  mode?: HeliconeMode | string;
  /** Shortcut for mode "proxy". */
  useProxy?: boolean;
  /** Helicone gateway base URL (default https://gateway.helicone.ai/v1). Setting it selects proxy mode. */
  heliconeProxyUrl?: string;
  /** Helicone manual logging endpoint. Setting it selects the HTTP HeliconeLogClient. */
  heliconeLogUrl?: string;
  /** Logging target: duck-typed logger, HeliconeLogClient, FallbackHeliconeLogger, collector, or null to disable logging. */
  heliconeLogger?: unknown;
  /** Default model. Defaults to qwen3-30b-a3b-fp8. */
  model?: string;
  /** Allow models outside IDEMCORE_MODELS (default false). */
  allowUnknownModel?: boolean;
  /** Default custom properties sent as Helicone-Property-* headers (proxy) and logged with each entry (sanitized). */
  properties?: Record<string, unknown>;
  /** Optional Helicone-User-Id header (proxy mode). */
  userId?: string;
  /** Optional Helicone-Session-Id header (proxy mode). */
  sessionId?: string;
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
  /** Fail closed: record the failed properties and 0.0 score, then throw IdemcoreReceiptError. */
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
  userId?: string;
  sessionId?: string;
  /** Logging target for this call (overrides the client target). */
  heliconeLogger?: unknown;
}

export interface HeliconeChatResult {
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
  /** Custom properties written for this call, including the receipt fields and score. */
  properties: Record<string, unknown>;
  /** Receipt fields written for this call. */
  metadata: Record<string, unknown>;
  scores: Record<string, number>;
  scoreValue: number | null;
  payloadPath: string | null;
  logId: string | null;
  /** Value of the Helicone-Id response header, when present. */
  heliconeId: string | null;
  mode: HeliconeMode;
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
 * Idemcore chat client that logs each call to Helicone with receipt properties and a
 * verification score.
 *
 * Modes:
 * - "direct" (default): requests go straight to the Idemcore API and the receipt properties
 *   and score are written after the call through recordReceiptInHelicone (manual/async logging).
 * - "proxy": requests go through the Helicone gateway with Helicone-Auth, Helicone-Target-Url,
 *   Helicone-Property-* and optional Helicone-User-Id / Helicone-Session-Id headers. A post-call
 *   log entry correlated by the Helicone-Id response header is written on the logging target.
 */
export class IdemcoreHeliconeClient {
  readonly baseUrl: string;
  readonly model: string;
  readonly mode: HeliconeMode;
  readonly endpoint: string;
  readonly heliconeProxyUrl: string;
  readonly ledger: ReceiptLedger;
  readonly receiptLogPath: string | undefined;
  readonly strictReceipts: boolean;
  readonly verifyReceipts: boolean;
  readonly allowUnknownModel: boolean;
  readonly maxRetries: number;
  readonly attachReceipts: boolean;
  readonly properties: Record<string, unknown>;
  readonly userId: string | undefined;
  readonly sessionId: string | undefined;
  /** Logging target used after each call, or null when logging is disabled. */
  heliconeLogger: unknown;
  private readonly apiKey: string | undefined;
  private readonly heliconeApiKey: string;
  private readonly fetchImpl: FetchLike;
  private readonly headers: Record<string, string>;
  private readonly extraBody: Record<string, unknown>;
  private readonly systemPrompt: string | undefined;
  private readonly maxTokens: number | undefined;
  private readonly publicKey: string | Uint8Array | KeyObject | undefined;
  private readonly logInputs: boolean;
  private readonly logOutputs: boolean;
  private requestCounter = 0;
  lastResult: HeliconeChatResult | null = null;

  constructor(options: IdemcoreHeliconeClientOptions = {}) {
    this.apiKey = options.apiKey ?? env("IDEMCORE_API_KEY");
    this.heliconeApiKey = (options.heliconeApiKey ?? env("HELICONE_API_KEY") ?? "").trim();
    this.baseUrl = (options.baseUrl ?? env("IDEMCORE_BASE_URL") ?? DEFAULT_BASE_URL).replace(/\/+$/, "");
    this.allowUnknownModel = options.allowUnknownModel ?? false;
    this.model = this.checkModel(options.model ?? DEFAULT_MODEL);

    let mode = options.mode;
    if (mode === undefined || mode === null) {
      mode = options.useProxy || options.heliconeProxyUrl ? MODE_PROXY : MODE_DIRECT;
    }
    const normalized = String(mode).trim().toLowerCase();
    if (!(HELICONE_MODES as readonly string[]).includes(normalized)) {
      throw new IdemcoreConfigError(
        "Unsupported mode " + JSON.stringify(mode) + "; supported modes: " + HELICONE_MODES.join(", ") + ".",
      );
    }
    this.mode = normalized as HeliconeMode;
    this.heliconeProxyUrl = (options.heliconeProxyUrl ?? DEFAULT_HELICONE_PROXY_URL).replace(/\/+$/, "");
    if (this.mode === MODE_PROXY) {
      if (!this.heliconeApiKey) {
        throw new IdemcoreConfigError(
          "Helicone API key is required in proxy mode: pass heliconeApiKey or set HELICONE_API_KEY.",
        );
      }
      this.endpoint = this.heliconeProxyUrl + "/chat/completions";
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

    if (options.heliconeLogger !== undefined) {
      this.heliconeLogger = options.heliconeLogger;
    } else if (options.heliconeLogUrl !== undefined || (this.mode === MODE_DIRECT && this.heliconeApiKey)) {
      this.heliconeLogger = new HeliconeLogClient(this.heliconeApiKey, {
        logUrl: options.heliconeLogUrl ?? DEFAULT_HELICONE_LOG_URL,
        fetch: this.fetchImpl,
      });
    } else {
      this.heliconeLogger = new FallbackHeliconeLogger();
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
    this.userId = options.userId || undefined;
    this.sessionId = options.sessionId || undefined;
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

  /** Configured API keys, used to scrub logged data. */
  private secrets(): string[] {
    return [this.apiKey, this.heliconeApiKey].filter((s): s is string => Boolean(s));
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

  /** Build the Helicone proxy headers. Contains the Helicone API key in Helicone-Auth; never log it. */
  buildProxyHeaders(
    properties?: Record<string, unknown>,
    ids: { userId?: string; sessionId?: string } = {},
  ): Record<string, string> {
    const headers: Record<string, string> = {
      [HEADER_HELICONE_AUTH]: "Bearer " + this.heliconeApiKey,
      [HEADER_HELICONE_TARGET_URL]: this.baseUrl,
    };
    const merged: Record<string, unknown> = { ...this.properties, ...(properties ?? {}) };
    const secrets = this.secrets();
    Object.assign(headers, propertyHeaders(merged, { secrets }));
    const uid = ids.userId ?? this.userId;
    const sid = ids.sessionId ?? this.sessionId;
    if (uid) headers[HEADER_HELICONE_USER_ID] = propertyHeaderValue(uid, { secrets });
    if (sid) headers[HEADER_HELICONE_SESSION_ID] = propertyHeaderValue(sid, { secrets });
    return headers;
  }

  private requestHeaders(options: ChatOptions): Record<string, string> {
    const headers: Record<string, string> = {
      "content-type": "application/json",
      accept: "application/json",
      authorization: "Bearer " + this.requireKey(),
      "user-agent": "@idemcore/helicone/" + PACKAGE_VERSION,
      ...this.headers,
    };
    if (this.mode === MODE_PROXY) {
      Object.assign(
        headers,
        this.buildProxyHeaders(options.properties, {
          ...(options.userId !== undefined ? { userId: options.userId } : {}),
          ...(options.sessionId !== undefined ? { sessionId: options.sessionId } : {}),
        }),
      );
    }
    return headers;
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

  private async send(payload: Record<string, unknown>, options: ChatOptions): Promise<Response> {
    const headers = this.requestHeaders(options);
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
      return res;
    }
  }

  private async parse(res: Response): Promise<{
    data: Record<string, unknown>;
    receipt: IdemcoreReceipt | null;
    digest: string | null;
    heliconeId: string | null;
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
    const hid = res.headers.get(HEADER_HELICONE_ID);
    return { data, receipt, digest: receiptSha256, heliconeId: hid && hid.trim() ? hid.trim() : null };
  }

  private async finish(
    payload: Record<string, unknown>,
    options: ChatOptions,
    data: Record<string, unknown>,
    receipt: IdemcoreReceipt | null,
    digest: string | null,
    heliconeId: string | null,
    requestIndex: number,
  ): Promise<HeliconeChatResult> {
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

    const extra: Record<string, unknown> = { ...this.properties };
    if (options.properties) {
      const clean = sanitizeMetadata(options.properties, { secrets: this.secrets() });
      if (isRecord(clean)) Object.assign(extra, clean);
    }
    extra["idemcore.temperature"] = REQUIRED_TEMPERATURE;
    extra["idemcore.mode"] = this.mode;

    const target = options.heliconeLogger !== undefined ? options.heliconeLogger : this.heliconeLogger;
    const rec: HeliconeRecordResult = await recordReceiptInHelicone(target, receipt, {
      receiptSha256: receipt !== null ? digest : null,
      ...(this.publicKey !== undefined ? { publicKey: this.publicKey } : {}),
      verify: this.verifyReceipts || this.strictReceipts,
      inputs: this.logInputs ? payload.messages : null,
      outputs: this.logOutputs ? text : null,
      model,
      responseId,
      heliconeId,
      attachReceipt: this.attachReceipts,
      extraMetadata: extra,
      secrets: this.secrets(),
    });

    const result: HeliconeChatResult = {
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
      properties: rec.properties,
      metadata: rec.metadata,
      scores: rec.scores,
      scoreValue: rec.scoreValue,
      payloadPath: rec.payloadPath,
      logId: rec.logId,
      heliconeId,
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

  /** Send a chat completion and log it to Helicone with receipt properties and a verification score. */
  async chat(messages: ChatMessages, options: ChatOptions = {}): Promise<HeliconeChatResult> {
    const payload = this.buildPayload(messages, options);
    const requestIndex = this.requestCounter++;
    const res = await this.send(payload, options);
    const { data, receipt, digest, heliconeId } = await this.parse(res);
    return this.finish(payload, options, data, receipt, digest, heliconeId, requestIndex);
  }

  /** Record a receipt post-call on the configured (or given) Helicone logging target. */
  async recordReceipt(
    receipt: IdemcoreReceipt | null | undefined,
    options: RecordReceiptOptions & { target?: unknown } = {},
  ): Promise<HeliconeRecordResult> {
    const { target, ...rest } = options;
    let chosen = target !== undefined ? target : this.heliconeLogger;
    if (chosen === undefined) chosen = new FallbackHeliconeLogger();
    return recordReceiptInHelicone(chosen, receipt, {
      ...(this.publicKey !== undefined ? { publicKey: this.publicKey } : {}),
      attachReceipt: this.attachReceipts,
      strictReceipts: this.strictReceipts,
      secrets: this.secrets(),
      ...rest,
    });
  }
}

/** Create an {@link IdemcoreHeliconeClient}. */
export function createIdemcoreHeliconeClient(
  options: IdemcoreHeliconeClientOptions = {},
): IdemcoreHeliconeClient {
  return new IdemcoreHeliconeClient(options);
}
