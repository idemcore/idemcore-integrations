/**
 * Structured-output client for Idemcore hosted models with signed receipts.
 * Uses the built-in global fetch (Node >= 18) and node:crypto; zero runtime dependencies.
 */
import {
  ReceiptLedger,
  extractReceipt,
  type IdemcoreReceipt,
} from "./receipts.js";
import {
  compileSchema,
  extractJson,
  formatIssues,
  type JsonSchema,
  type ResponseSchema,
  type SchemaKind,
  type ValidationIssue,
} from "./schema.js";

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

export type FetchLike = (
  url: string,
  init?: RequestInit,
) => Promise<Response>;

export interface ChatMessage {
  role: "system" | "user" | "assistant";
  content: string;
}

/** Base error for this package. */
export class IdemcoreError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "IdemcoreError";
  }
}

/** Invalid client configuration (missing API key, unsupported model, bad schema). */
export class IdemcoreConfigError extends IdemcoreError {
  constructor(message: string) {
    super(message);
    this.name = "IdemcoreConfigError";
  }
}

/** Non-2xx HTTP response from the Idemcore API. */
export class IdemcoreAPIError extends IdemcoreError {
  readonly status: number;
  readonly body: string;
  constructor(status: number, body: string) {
    super("Idemcore API request failed with HTTP " + status + (body ? ": " + body.slice(0, 500) : ""));
    this.name = "IdemcoreAPIError";
    this.status = status;
    this.body = body;
  }
}

/** One failed validation attempt. */
export interface AttemptError {
  attempt: number;
  kind: "json" | "validation";
  message: string;
  issues: ValidationIssue[];
  content: string | null;
}

/** Raised when the model output still fails JSON parsing or schema validation after all retries. */
export class IdemcoreValidationError extends IdemcoreError {
  readonly attempts: number;
  readonly errors: AttemptError[];
  readonly lastRaw: unknown;
  constructor(attempts: number, errors: AttemptError[], lastRaw: unknown) {
    const last = errors[errors.length - 1];
    super(
      "Structured output failed validation after " +
        attempts +
        " attempt(s)" +
        (last ? ": " + last.message : ""),
    );
    this.name = "IdemcoreValidationError";
    this.attempts = attempts;
    this.errors = errors;
    this.lastRaw = lastRaw;
  }
}

export interface IdemcoreInstructorOptions {
  /** Idemcore API key. Defaults to the IDEMCORE_API_KEY environment variable. */
  apiKey?: string;
  /** API base URL. Defaults to IDEMCORE_BASE_URL or https://api.idemcore.net/v1. */
  baseUrl?: string;
  /** Default model. Defaults to qwen3-30b-a3b-fp8. */
  model?: string;
  /** Allow models outside IDEMCORE_MODELS (default false). */
  allowUnknownModel?: boolean;
  /** Default number of validation retries after the initial request (default 2). */
  maxRetries?: number;
  /** Custom fetch implementation, useful for tests. Defaults to globalThis.fetch. */
  fetch?: FetchLike;
  /** Optional JSONL file that receives one line per recorded receipt. */
  receiptLogPath?: string;
  /** Ledger that records receipts. A new ledger is created when omitted. */
  receiptLedger?: ReceiptLedger;
  /** Extra HTTP headers. */
  headers?: Record<string, string>;
  /** Extra fields merged into the request body. temperature, stream and messages are always controlled by the client. */
  extraBody?: Record<string, unknown>;
}

export interface CreateOptions<T = unknown> {
  /** Zod-compatible schema (safeParse/parse) or a JSON Schema object. */
  schema?: ResponseSchema<T>;
  /** Alias for schema. */
  responseModel?: ResponseSchema<T>;
  /** Explicit JSON Schema to include in the prompt. */
  jsonSchema?: JsonSchema;
  /** Force schema interpretation. */
  schemaKind?: SchemaKind;
  /** Conversation messages. */
  messages?: ChatMessage[];
  /** Shorthand user prompt, appended after messages. */
  prompt?: string;
  /** Optional system instruction, prepended before the JSON instruction. */
  system?: string;
  /** Model override for this call. */
  model?: string;
  /** Validation retries after the initial request for this call. */
  maxRetries?: number;
  /** Accepted for compatibility; requests are always sent with temperature 0. */
  temperature?: number;
  maxTokens?: number;
  stop?: string | string[];
  seed?: number;
  /** Extra fields merged into the request body for this call. */
  extraBody?: Record<string, unknown>;
  signal?: AbortSignal;
}

export interface InstructorResult<T = unknown> {
  /** Parsed and validated output. */
  data: T;
  /** Signed receipt of the response that produced data, or null when the response carried none. */
  receipt: IdemcoreReceipt | null;
  /** Canonical SHA-256 digest of the receipt, or null. */
  receiptSha256: string | null;
  /** Number of API requests made, including retries. */
  attempts: number;
  /** Parsed JSON body of the response that produced data. */
  raw: unknown;
}

function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

function env(name: string): string | undefined {
  const p = (globalThis as { process?: { env?: Record<string, string | undefined> } }).process;
  const v = p?.env?.[name];
  return v && v.trim() ? v : undefined;
}

/** Structured-output client for Idemcore hosted models. */
export class IdemcoreInstructor {
  readonly baseUrl: string;
  readonly model: string;
  readonly maxRetries: number;
  readonly ledger: ReceiptLedger;
  readonly endpoint: string;
  private readonly apiKey: string | undefined;
  private readonly fetchImpl: FetchLike;
  private readonly headers: Record<string, string>;
  private readonly extraBody: Record<string, unknown>;
  private readonly allowUnknownModel: boolean;

  constructor(options: IdemcoreInstructorOptions = {}) {
    this.apiKey = options.apiKey ?? env("IDEMCORE_API_KEY");
    this.baseUrl = (options.baseUrl ?? env("IDEMCORE_BASE_URL") ?? DEFAULT_BASE_URL).replace(/\/+$/, "");
    this.endpoint = this.baseUrl.endsWith("/chat/completions")
      ? this.baseUrl
      : this.baseUrl + "/chat/completions";
    this.allowUnknownModel = options.allowUnknownModel ?? false;
    this.model = this.checkModel(options.model ?? DEFAULT_MODEL);
    const retries = options.maxRetries ?? DEFAULT_MAX_RETRIES;
    if (!Number.isInteger(retries) || retries < 0) {
      throw new IdemcoreConfigError("maxRetries must be a whole number >= 0.");
    }
    this.maxRetries = retries;
    const f = options.fetch ?? (globalThis.fetch as unknown as FetchLike | undefined);
    if (!f) throw new IdemcoreConfigError("No fetch implementation available; pass options.fetch.");
    this.fetchImpl = f;
    this.ledger =
      options.receiptLedger ??
      new ReceiptLedger(options.receiptLogPath ? { receiptLogPath: options.receiptLogPath } : {});
    this.headers = { ...(options.headers ?? {}) };
    this.extraBody = { ...(options.extraBody ?? {}) };
  }

  private checkModel(model: string): string {
    if (!this.allowUnknownModel && !(IDEMCORE_MODELS as readonly string[]).includes(model)) {
      throw new IdemcoreConfigError(
        "Unsupported model " + JSON.stringify(model) + "; supported models: " + IDEMCORE_MODELS.join(", ") + ".",
      );
    }
    return model;
  }

  private requireKey(): string {
    if (!this.apiKey) {
      throw new IdemcoreConfigError("Missing Idemcore API key: pass apiKey or set IDEMCORE_API_KEY.");
    }
    return this.apiKey;
  }

  /** Request structured output validated against a schema, retrying with error feedback. */
  async create<T = unknown>(options: CreateOptions<T>): Promise<InstructorResult<T>> {
    const key = this.requireKey();
    const model = this.checkModel(options.model ?? this.model);
    const schema = options.schema ?? options.responseModel;
    let compiled;
    try {
      compiled = compileSchema<T>(schema, {
        ...(options.jsonSchema ? { jsonSchema: options.jsonSchema } : {}),
        ...(options.schemaKind ? { schemaKind: options.schemaKind } : {}),
      });
    } catch (err) {
      throw new IdemcoreConfigError(err instanceof Error ? err.message : String(err));
    }
    const retries = options.maxRetries ?? this.maxRetries;
    if (!Number.isInteger(retries) || retries < 0) {
      throw new IdemcoreConfigError("maxRetries must be a whole number >= 0.");
    }

    let instruction =
      "Respond with a single JSON value and no other text.";
    if (compiled.jsonSchema) {
      instruction += " The JSON must conform to this JSON Schema:\n" + JSON.stringify(compiled.jsonSchema);
    } else {
      instruction += " The JSON must conform to the schema described by the user.";
    }
    const messages: ChatMessage[] = [];
    if (options.system) messages.push({ role: "system", content: options.system });
    messages.push({ role: "system", content: instruction });
    for (const m of options.messages ?? []) messages.push({ role: m.role, content: m.content });
    if (options.prompt !== undefined) messages.push({ role: "user", content: options.prompt });

    const errors: AttemptError[] = [];
    let lastRaw: unknown = null;

    for (let attempt = 1; attempt <= retries + 1; attempt++) {
      const body: Record<string, unknown> = {
        ...this.extraBody,
        ...(options.extraBody ?? {}),
        model,
        messages,
        temperature: REQUIRED_TEMPERATURE,
        stream: false,
        response_format: { type: "json_object" },
      };
      if (options.maxTokens !== undefined) body.max_tokens = options.maxTokens;
      if (options.stop !== undefined) body.stop = options.stop;
      if (options.seed !== undefined) body.seed = options.seed;
      body.temperature = REQUIRED_TEMPERATURE;

      const res = await this.fetchImpl(this.endpoint, {
        method: "POST",
        headers: {
          "content-type": "application/json",
          accept: "application/json",
          authorization: "Bearer " + key,
          ...this.headers,
        },
        body: JSON.stringify(body),
        ...(options.signal ? { signal: options.signal } : {}),
      });
      const text = await res.text();
      if (!res.ok) throw new IdemcoreAPIError(res.status, text);

      let raw: unknown;
      try {
        raw = JSON.parse(text);
      } catch {
        throw new IdemcoreAPIError(res.status, "Response body is not valid JSON: " + text.slice(0, 200));
      }
      lastRaw = raw;

      const { receipt, receiptSha256 } = extractReceipt(raw, res.headers);
      if (receipt) {
        this.ledger.record(receipt, {
          receiptSha256,
          responseId: isRecord(raw) && typeof raw.id === "string" ? raw.id : null,
          model: isRecord(raw) && typeof raw.model === "string" ? raw.model : model,
          attempt,
        });
      }

      const content = messageContent(raw);
      const parsed = extractJson(content ?? "");
      let failure: AttemptError | null = null;
      if (!parsed.ok) {
        failure = { attempt, kind: "json", message: parsed.error, issues: [], content };
      } else {
        const outcome = compiled.validate(parsed.value);
        if (outcome.success) {
          return {
            data: outcome.data,
            receipt,
            receiptSha256: receipt ? receiptSha256 : null,
            attempts: attempt,
            raw,
          };
        }
        failure = {
          attempt,
          kind: "validation",
          message: "schema validation failed:\n" + formatIssues(outcome.issues),
          issues: outcome.issues,
          content,
        };
      }
      errors.push(failure);
      messages.push({ role: "assistant", content: content ?? "" });
      messages.push({
        role: "user",
        content:
          "Your previous response was invalid: " +
          failure.message +
          "\nFix these problems and respond again with a single valid JSON value and no other text.",
      });
    }

    throw new IdemcoreValidationError(retries + 1, errors, lastRaw);
  }
}

function messageContent(raw: unknown): string | null {
  if (!isRecord(raw) || !Array.isArray(raw.choices) || raw.choices.length === 0) return null;
  const choice = raw.choices[0];
  if (!isRecord(choice) || !isRecord(choice.message)) return null;
  const c = choice.message.content;
  if (typeof c === "string") return c;
  if (Array.isArray(c)) {
    return c
      .map((p) => (isRecord(p) && typeof p.text === "string" ? p.text : ""))
      .join("");
  }
  return null;
}

/** Create an {@link IdemcoreInstructor} client. */
export function createIdemcoreInstructor(options: IdemcoreInstructorOptions = {}): IdemcoreInstructor {
  return new IdemcoreInstructor(options);
}
