/**
 * Promptfoo custom ApiProvider for Idemcore hosted models.
 *
 * Calls the OpenAI-compatible /v1/chat/completions endpoint with temperature 0 on every request.
 * Signed receipts returned by the API are exposed on \`metadata.idemcore_receipt\` of the Promptfoo
 * provider response, recorded in a {@link ReceiptLedger}, and optionally appended to a JSONL log.
 */
import { appendFile, mkdir } from "node:fs/promises";
import { dirname } from "node:path";

import {
  ReceiptLedger,
  extractReceipt,
  type IdemcoreReceipt,
  type IdemcoreReceiptMetadata,
  type ReceiptEntry,
} from "./receipt.js";

export const DEFAULT_IDEMCORE_BASE_URL = "https://api.idemcore.net/v1";
export const DEFAULT_IDEMCORE_MODEL = "qwen3-30b-a3b-fp8";

/** Hosted Idemcore model identifiers. */
export const IDEMCORE_MODELS = [
  "qwen3-30b-a3b-fp8",
  "qwen3-coder-30b-a3b-fp8",
  "qwen3-vl-30b-a3b-fp8",
] as const;

export type IdemcoreModelId = (typeof IDEMCORE_MODELS)[number] | (string & {});

export type FetchLike = (
  input: string,
  init?: RequestInit,
) => Promise<Response>;

type Json = Record<string, unknown>;

export function isRecord(value: unknown): value is Json {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/** Strip an optional "idemcore/" provider prefix from a model name. */
export function normalizeModelName(name: string): string {
  return name.startsWith("idemcore/") ? name.slice("idemcore/".length) : name;
}

// ------------------------------------------------- Promptfoo structural types
// These mirror the public Promptfoo provider types so the package has no runtime dependency.

/** Subset of Promptfoo \`ProviderOptions\`. */
export interface PromptfooProviderOptions {
  id?: string;
  label?: string;
  config?: IdemcoreProviderConfig;
  [key: string]: unknown;
}

/** Subset of Promptfoo \`CallApiContextParams\` used by this provider and the assertion helper. */
export interface PromptfooCallApiContext {
  vars?: Record<string, unknown>;
  prompt?: { raw?: string; label?: string; [key: string]: unknown };
  originalProvider?: unknown;
  evaluationId?: string;
  testCaseId?: string;
  repeatIndex?: number;
  testIdx?: number;
  promptIdx?: number;
  [key: string]: unknown;
}

/** Subset of Promptfoo \`CallApiOptionsParams\`. */
export interface PromptfooCallApiOptions {
  includeLogProbs?: boolean;
  abortSignal?: AbortSignal;
  [key: string]: unknown;
}

/** Promptfoo \`TokenUsage\`. */
export interface PromptfooTokenUsage {
  total?: number;
  prompt?: number;
  completion?: number;
  cached?: number;
  numRequests?: number;
  [key: string]: unknown;
}

/** Promptfoo \`ProviderResponse\`. */
export interface PromptfooProviderResponse {
  output?: string | object;
  error?: string;
  tokenUsage?: PromptfooTokenUsage;
  cached?: boolean;
  cost?: number;
  logProbs?: number[];
  metadata?: Record<string, unknown>;
  [key: string]: unknown;
}

export interface IdemcoreProviderConfig {
  /** Model identifier. Defaults to qwen3-30b-a3b-fp8. An "idemcore/" prefix is stripped. */
  model?: IdemcoreModelId;
  /** API key. Defaults to IDEMCORE_API_KEY. */
  apiKey?: string;
  /** API base URL. Defaults to IDEMCORE_BASE_URL or https://api.idemcore.net/v1. */
  baseUrl?: string;
  /** System message prepended to every prompt. */
  systemPrompt?: string;
  /** Mapped to \`max_tokens\`. */
  maxTokens?: number;
  /** Stop sequence(s) mapped to \`stop\`. */
  stop?: string | string[];
  /** Optional JSONL file that receives one line per call with the signed receipt. */
  receiptLogPath?: string;
  /** Request timeout in milliseconds. */
  timeoutMs?: number;
  /** Extra fields merged into the request body. \`temperature\` and \`stream\` are always overridden. */
  extraBody?: Record<string, unknown>;
  /** Accepted for compatibility; requests are always sent with temperature 0. */
  temperature?: number;
  /** Extra headers sent with every request. */
  headers?: Record<string, string>;
  /** Custom fetch implementation (useful for tests). Defaults to global fetch. */
  fetch?: FetchLike;
  /** Ledger that records receipts. A new ledger is created when omitted. */
  receiptLedger?: ReceiptLedger;
}

/** One line written to \`receiptLogPath\`. */
export interface ReceiptLogLine {
  recordedAt: string;
  providerId: string;
  model: string;
  responseId: string | null;
  receipt: IdemcoreReceipt;
  receiptSha256: string | null;
  prompt: string;
  test: {
    evaluationId?: string;
    testCaseId?: string;
    testIdx?: number;
    promptIdx?: number;
    repeatIndex?: number;
    promptLabel?: string;
    vars?: Record<string, unknown>;
  };
}

type ChatMessage = { role: string; content: unknown; [key: string]: unknown };

function isChatMessage(value: unknown): value is ChatMessage {
  return (
    isRecord(value) && typeof value.role === "string" && "content" in value
  );
}

/**
 * Convert a Promptfoo prompt into chat messages.
 *
 * Promptfoo passes chat prompts as a JSON-encoded array of \`{ role, content }\` messages; any other
 * string is sent as a single user message. A configured system prompt is prepended.
 */
export function promptToMessages(
  prompt: string,
  systemPrompt?: string,
): ChatMessage[] {
  let messages: ChatMessage[] | null = null;
  const trimmed = prompt.trim();
  if (trimmed.startsWith("[")) {
    try {
      const parsed = JSON.parse(trimmed) as unknown;
      if (
        Array.isArray(parsed) &&
        parsed.length > 0 &&
        parsed.every(isChatMessage)
      ) {
        messages = parsed.map((m) => ({ ...m }));
      }
    } catch {
      messages = null;
    }
  }
  if (messages === null) messages = [{ role: "user", content: prompt }];
  if (systemPrompt)
    messages = [{ role: "system", content: systemPrompt }, ...messages];
  return messages;
}

function textOfContent(content: unknown): string {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";
  return content
    .map((part) => {
      if (typeof part === "string") return part;
      if (isRecord(part) && typeof part.text === "string") return part.text;
      return "";
    })
    .join("");
}

function num(value: unknown): number {
  return typeof value === "number" && Number.isFinite(value) ? value : 0;
}

/**
 * Promptfoo \`ApiProvider\` for Idemcore hosted models.
 *
 * Usage in \`promptfooconfig.yaml\`:
 * \`\`\`yaml
 * providers:
 *   - id: '@idemcore/promptfoo'
 *     config:
 *       model: qwen3-30b-a3b-fp8
 * \`\`\`
 */
export class IdemcoreProvider {
  readonly model: string;
  readonly apiKey: string | undefined;
  readonly baseUrl: string;
  /** Always 0: Idemcore requests are sent with temperature 0. */
  readonly temperature = 0;
  readonly systemPrompt: string | undefined;
  readonly maxTokens: number | undefined;
  readonly stop: string | string[] | undefined;
  readonly receiptLogPath: string | undefined;
  readonly timeoutMs: number | undefined;
  readonly extraBody: Record<string, unknown>;
  readonly headers: Record<string, string>;
  readonly receiptLedger: ReceiptLedger;
  readonly config: IdemcoreProviderConfig;
  private readonly customId: string | undefined;
  private readonly fetchImpl: FetchLike;
  private logQueue: Promise<void> = Promise.resolve();

  constructor(options: PromptfooProviderOptions = {}) {
    const config: IdemcoreProviderConfig = isRecord(options.config)
      ? (options.config as IdemcoreProviderConfig)
      : {};
    this.config = config;
    this.customId =
      typeof options.id === "string" && options.id ? options.id : undefined;
    this.model = normalizeModelName(config.model ?? DEFAULT_IDEMCORE_MODEL);
    this.apiKey = config.apiKey ?? process.env.IDEMCORE_API_KEY;
    this.baseUrl = (
      config.baseUrl ??
      process.env.IDEMCORE_BASE_URL ??
      DEFAULT_IDEMCORE_BASE_URL
    ).replace(/\/+$/, "");
    this.systemPrompt = config.systemPrompt;
    this.maxTokens = config.maxTokens;
    this.stop = config.stop;
    this.receiptLogPath = config.receiptLogPath;
    this.timeoutMs = config.timeoutMs;
    this.extraBody = isRecord(config.extraBody) ? config.extraBody : {};
    this.headers = config.headers ?? {};
    this.receiptLedger = config.receiptLedger ?? new ReceiptLedger();
    const injected = config.fetch;
    this.fetchImpl = injected ?? ((input, init) => fetch(input, init));
  }

  /** Promptfoo provider id: the configured \`id\`, or \`idemcore:<model>\`. */
  id(): string {
    return this.customId ?? "idemcore:" + this.model;
  }

  toString(): string {
    return "[Idemcore Provider " + this.model + "]";
  }

  get label(): string | undefined {
    return undefined;
  }

  // ---------------------------------------------------------------- ledger
  get ledger(): ReceiptLedger {
    return this.receiptLedger;
  }

  get lastReceipt(): IdemcoreReceipt | null {
    return this.receiptLedger.lastReceipt;
  }

  get lastReceiptEntry(): ReceiptEntry | null {
    return this.receiptLedger.lastReceiptEntry;
  }

  get receipts(): IdemcoreReceipt[] {
    return this.receiptLedger.receipts;
  }

  get receiptEntries(): ReceiptEntry[] {
    return this.receiptLedger.receiptEntries;
  }

  clearReceipts(): void {
    this.receiptLedger.clearReceipts();
  }

  // -------------------------------------------------------------- requests
  private endpoint(): string {
    return this.baseUrl.endsWith("/chat/completions")
      ? this.baseUrl
      : this.baseUrl + "/chat/completions";
  }

  /** Build the request body. temperature is always 0, whatever the configuration passed. */
  buildRequestBody(prompt: string): Json {
    const body: Json = { ...this.extraBody };
    body.model = this.model;
    body.messages = promptToMessages(prompt, this.systemPrompt);
    body.stream = false;
    if (this.maxTokens !== undefined) body.max_tokens = this.maxTokens;
    if (this.stop !== undefined) body.stop = this.stop;
    body.temperature = 0;
    return body;
  }

  private async writeLog(line: ReceiptLogLine): Promise<void> {
    const path = this.receiptLogPath;
    if (!path) return;
    const text = JSON.stringify(line) + "\n";
    const job = this.logQueue.then(async () => {
      await mkdir(dirname(path), { recursive: true });
      await appendFile(path, text, "utf8");
    });
    this.logQueue = job.catch(() => undefined);
    return job;
  }

  /** Promptfoo \`callApi\`. Returns \`{ error }\` on HTTP, network or configuration failures. */
  async callApi(
    prompt: string,
    context?: PromptfooCallApiContext,
    options?: PromptfooCallApiOptions,
  ): Promise<PromptfooProviderResponse> {
    if (!this.apiKey) {
      return {
        error:
          "Missing Idemcore API key. Set config.apiKey or IDEMCORE_API_KEY.",
      };
    }
    const signals: AbortSignal[] = [];
    if (options?.abortSignal) signals.push(options.abortSignal);
    if (this.timeoutMs !== undefined)
      signals.push(AbortSignal.timeout(this.timeoutMs));
    const init: RequestInit = {
      method: "POST",
      headers: {
        "content-type": "application/json",
        accept: "application/json",
        authorization: "Bearer " + this.apiKey,
        ...this.headers,
      },
      body: JSON.stringify(this.buildRequestBody(String(prompt ?? ""))),
    };
    if (signals.length === 1) init.signal = signals[0];
    else if (signals.length > 1) init.signal = AbortSignal.any(signals);

    let res: Response;
    try {
      res = await this.fetchImpl(this.endpoint(), init);
    } catch (err) {
      return {
        error:
          "Idemcore request failed: " +
          (err instanceof Error ? err.message : String(err)),
      };
    }
    if (!res.ok) {
      let text = "";
      try {
        text = await res.text();
      } catch {
        text = "";
      }
      return {
        error:
          "Idemcore API returned HTTP " +
          res.status +
          (text ? ": " + text.slice(0, 500) : ""),
      };
    }
    let data: unknown;
    try {
      data = await res.json();
    } catch {
      return { error: "Idemcore API returned a body that is not valid JSON." };
    }
    if (!isRecord(data)) {
      return { error: "Idemcore API returned an unexpected response shape." };
    }

    const choices = Array.isArray(data.choices) ? data.choices : [];
    const choice = isRecord(choices[0]) ? choices[0] : {};
    const message = isRecord(choice.message) ? choice.message : {};
    const content = textOfContent(message.content);
    const toolCalls = Array.isArray(message.tool_calls)
      ? message.tool_calls
      : [];

    const { receipt, receiptSha256 } = extractReceipt(data, res.headers);
    const meta: IdemcoreReceiptMetadata | undefined = receipt
      ? { receipt, receiptSha256 }
      : undefined;
    const responseId = typeof data.id === "string" ? data.id : null;
    const responseModel =
      typeof data.model === "string" ? data.model : this.model;

    if (receipt) {
      this.receiptLedger.record(receipt, {
        receiptSha256,
        responseId,
        model: responseModel,
      });
    }

    const usage = isRecord(data.usage) ? data.usage : undefined;
    const tokenUsage: PromptfooTokenUsage = { numRequests: 1 };
    if (usage) {
      const p = num(usage.prompt_tokens ?? usage.input_tokens);
      const c = num(usage.completion_tokens ?? usage.output_tokens);
      tokenUsage.prompt = p;
      tokenUsage.completion = c;
      tokenUsage.total =
        typeof usage.total_tokens === "number" ? usage.total_tokens : p + c;
    }

    const metadata: Record<string, unknown> = { model: responseModel };
    if (responseId) metadata.responseId = responseId;
    if (typeof choice.finish_reason === "string")
      metadata.finishReason = choice.finish_reason;
    if (toolCalls.length > 0) metadata.toolCalls = toolCalls;
    if (meta) metadata.idemcore_receipt = meta;

    let output: string | object = content;
    if (!content && toolCalls.length > 0) output = { tool_calls: toolCalls };

    const result: PromptfooProviderResponse = { output, tokenUsage, metadata };

    if (receipt && this.receiptLogPath) {
      const test: ReceiptLogLine["test"] = {};
      if (context) {
        if (typeof context.evaluationId === "string")
          test.evaluationId = context.evaluationId;
        if (typeof context.testCaseId === "string")
          test.testCaseId = context.testCaseId;
        if (typeof context.testIdx === "number") test.testIdx = context.testIdx;
        if (typeof context.promptIdx === "number")
          test.promptIdx = context.promptIdx;
        if (typeof context.repeatIndex === "number")
          test.repeatIndex = context.repeatIndex;
        if (typeof context.prompt?.label === "string")
          test.promptLabel = context.prompt.label;
        if (isRecord(context.vars)) test.vars = context.vars;
      }
      try {
        await this.writeLog({
          recordedAt: new Date().toISOString(),
          providerId: this.id(),
          model: responseModel,
          responseId,
          receipt,
          receiptSha256,
          prompt: String(prompt ?? ""),
          test,
        });
      } catch (err) {
        metadata.receiptLogError =
          err instanceof Error ? err.message : String(err);
      }
    }
    return result;
  }
}

export default IdemcoreProvider;
