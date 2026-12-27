import {
  ToolCallLLM,
  type BaseTool,
  type ChatMessage,
  type ChatResponse,
  type ChatResponseChunk,
  type CompletionResponse,
  type LLMChatParamsNonStreaming,
  type LLMChatParamsStreaming,
  type LLMCompletionParamsNonStreaming,
  type LLMCompletionParamsStreaming,
  type LLMMetadata,
  type MessageContent,
  type PartialToolCall,
  type ToolCall,
  type ToolCallLLMMessageOptions,
  type ToolResult,
} from "@llamaindex/core/llms";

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
export const IDEMCORE_MODELS = ["qwen3-30b-a3b-fp8", "qwen3-coder-30b-a3b-fp8", "qwen3-vl-30b-a3b-fp8"] as const;

export type IdemcoreModelId = (typeof IDEMCORE_MODELS)[number] | (string & {});

export type FetchLike = (input: string, init?: RequestInit) => Promise<Response>;

export type OpenAIToolDefinition = {
  type: "function";
  function: { name: string; description?: string; parameters?: Record<string, unknown> };
};

/** Token usage as returned by the OpenAI-compatible API. */
export interface IdemcoreUsage {
  prompt_tokens?: number;
  completion_tokens?: number;
  total_tokens?: number;
  [key: string]: unknown;
}

/** Error raised when the Idemcore API returns a non-success response or an invalid body. */
export class IdemcoreAPIError extends Error {
  readonly status: number | undefined;
  readonly body: string | undefined;

  constructor(message: string, status?: number, body?: string) {
    super(message);
    this.name = "IdemcoreAPIError";
    this.status = status;
    this.body = body;
  }
}

/** Extra per-call options accepted through `additionalChatOptions`. `temperature` is always ignored. */
export interface IdemcoreChatOptions {
  /** Accepted for compatibility; requests are always sent with temperature 0. */
  temperature?: number;
  maxTokens?: number;
  max_tokens?: number;
  stop?: string | string[];
  toolChoice?: "auto" | "none" | "required" | { type: "function"; function: { name: string } };
  topP?: number;
  seed?: number;
  /** Extra fields merged into the request body (cannot change `temperature`). */
  extraBody?: Record<string, unknown>;
}

/** Message options used by IdemcoreLLM: LlamaIndex.TS tool options plus receipt and usage metadata. */
export type IdemcoreMessageOptions =
  | ToolCallLLMMessageOptions
  | {
      toolCall?: (ToolCall | PartialToolCall)[];
      toolResult?: ToolResult;
      idemcore_receipt?: IdemcoreReceiptMetadata;
      usage?: IdemcoreUsage;
      finish_reason?: string;
      [key: string]: unknown;
    };

export interface IdemcoreLLMInput {
  /** Model identifier. Defaults to qwen3-30b-a3b-fp8. */
  model?: IdemcoreModelId;
  /** API key. Defaults to IDEMCORE_API_KEY. */
  apiKey?: string;
  /** API base URL. Defaults to IDEMCORE_BASE_URL or https://api.idemcore.net/v1. */
  baseUrl?: string;
  /** Accepted for compatibility; requests are always sent with temperature 0. */
  temperature?: number;
  maxTokens?: number;
  topP?: number;
  /** Context window reported in `metadata`. Defaults to 32768. */
  contextWindow?: number;
  /** Extra headers sent with every request. */
  defaultHeaders?: Record<string, string>;
  /** Custom fetch implementation (useful for tests). Defaults to global fetch. */
  fetch?: FetchLike;
  /** Request timeout in milliseconds. */
  timeout?: number;
  /** Ledger that records receipts. A new ledger is created when omitted. */
  receiptLedger?: ReceiptLedger;
}

type OpenAIMessage = Record<string, unknown>;

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/** Extract plain text from LlamaIndex.TS message content. */
export function contentToText(content: MessageContent | unknown): string {
  if (typeof content === "string") return content;
  if (Array.isArray(content)) {
    return content
      .map((part) => {
        if (typeof part === "string") return part;
        if (isRecord(part) && part.type === "text" && typeof part.text === "string") return part.text;
        return "";
      })
      .join("");
  }
  return "";
}

function contentToOpenAI(content: MessageContent | unknown): unknown {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";
  const parts: unknown[] = [];
  for (const part of content) {
    if (!isRecord(part)) continue;
    if (part.type === "text" && typeof part.text === "string") {
      parts.push({ type: "text", text: part.text });
    } else if (part.type === "image_url" && isRecord(part.image_url)) {
      parts.push({ type: "image_url", image_url: part.image_url });
    } else if (part.type === "image" && typeof part.data === "string" && typeof part.mimeType === "string") {
      parts.push({ type: "image_url", image_url: { url: "data:" + part.mimeType + ";base64," + part.data } });
    }
  }
  if (parts.length === 1 && isRecord(parts[0]) && parts[0].type === "text") return parts[0].text;
  return parts;
}

function roleToOpenAI(role: string): string {
  if (role === "system" || role === "developer") return "system";
  if (role === "assistant") return "assistant";
  return "user";
}

function toolResultText(result: unknown, fallback: unknown): string {
  if (typeof result === "string") return result;
  if (result !== undefined) {
    try {
      return JSON.stringify(result);
    } catch {
      // fall through
    }
  }
  return contentToText(fallback);
}

/** Convert LlamaIndex.TS chat messages (including tool calls and tool results) to OpenAI chat messages. */
export function convertMessagesToOpenAI(messages: ChatMessage<IdemcoreMessageOptions>[]): OpenAIMessage[] {
  const out: OpenAIMessage[] = [];
  for (const m of messages) {
    const options: Record<string, unknown> = isRecord(m.options) ? m.options : {};
    if (isRecord(options.toolResult)) {
      const tr = options.toolResult;
      out.push({
        role: "tool",
        tool_call_id: typeof tr.id === "string" ? tr.id : "",
        content: toolResultText(tr.result, m.content),
      });
      continue;
    }
    if (Array.isArray(options.toolCall)) {
      const text = contentToText(m.content);
      out.push({
        role: "assistant",
        content: text || null,
        tool_calls: options.toolCall.map((tc) => {
          const call = isRecord(tc) ? tc : {};
          const input = call.input;
          return {
            id: typeof call.id === "string" ? call.id : "",
            type: "function",
            function: {
              name: typeof call.name === "string" ? call.name : "",
              arguments: typeof input === "string" ? input : JSON.stringify(input ?? {}),
            },
          };
        }),
      });
      continue;
    }
    const role = roleToOpenAI(m.role);
    out.push({ role, content: role === "user" ? contentToOpenAI(m.content) : contentToText(m.content) });
  }
  return out;
}

function toOpenAITools(tools: BaseTool[] | undefined): OpenAIToolDefinition[] | undefined {
  if (!tools || tools.length === 0) return undefined;
  return tools.map((t) => ({
    type: "function",
    function: {
      name: t.metadata.name,
      description: t.metadata.description,
      parameters: (t.metadata.parameters as Record<string, unknown> | undefined) ?? {
        type: "object",
        properties: {},
      },
    },
  }));
}

function toolCallsFromMessage(message: Record<string, unknown>): PartialToolCall[] {
  const calls: PartialToolCall[] = [];
  if (!Array.isArray(message.tool_calls)) return calls;
  for (const tc of message.tool_calls) {
    if (!isRecord(tc)) continue;
    const fn = isRecord(tc.function) ? tc.function : {};
    calls.push({
      id: typeof tc.id === "string" ? tc.id : "",
      name: typeof fn.name === "string" ? fn.name : "",
      input: typeof fn.arguments === "string" ? fn.arguments : JSON.stringify(fn.arguments ?? {}),
    });
  }
  return calls;
}

function usageFrom(value: unknown): IdemcoreUsage | undefined {
  return isRecord(value) ? (value as IdemcoreUsage) : undefined;
}

interface StreamToolCall {
  id: string;
  name: string;
  input: string;
}

/**
 * LlamaIndex.TS `ToolCallLLM` for Idemcore hosted models.
 *
 * Calls the OpenAI-compatible /v1/chat/completions endpoint and always sends temperature 0.
 * Signed receipts returned by the API are attached to `raw.idemcore_receipt` (and to
 * `message.options.idemcore_receipt` / chunk `options.idemcore_receipt`) and recorded in a
 * {@link ReceiptLedger}.
 */
export class IdemcoreLLM extends ToolCallLLM<IdemcoreChatOptions, IdemcoreMessageOptions> {
  readonly supportToolCall = true;
  model: IdemcoreModelId;
  apiKey: string | undefined;
  baseUrl: string;
  /** Always 0: Idemcore requests are sent with temperature 0. */
  readonly temperature = 0;
  maxTokens: number | undefined;
  topP: number;
  contextWindow: number;
  defaultHeaders: Record<string, string>;
  timeout: number | undefined;
  readonly receiptLedger: ReceiptLedger;
  private readonly fetchImpl: FetchLike;

  constructor(fields: IdemcoreLLMInput = {}) {
    super();
    this.model = fields.model ?? DEFAULT_IDEMCORE_MODEL;
    this.apiKey = fields.apiKey ?? process.env.IDEMCORE_API_KEY;
    this.baseUrl = (fields.baseUrl ?? process.env.IDEMCORE_BASE_URL ?? DEFAULT_IDEMCORE_BASE_URL).replace(/\/+$/, "");
    this.maxTokens = fields.maxTokens;
    this.topP = fields.topP ?? 1;
    this.contextWindow = fields.contextWindow ?? 32768;
    this.defaultHeaders = fields.defaultHeaders ?? {};
    this.timeout = fields.timeout;
    this.receiptLedger = fields.receiptLedger ?? new ReceiptLedger();
    this.fetchImpl = fields.fetch ?? ((input, init) => fetch(input, init));
  }

  get metadata(): LLMMetadata {
    return {
      model: String(this.model),
      temperature: 0,
      topP: this.topP,
      maxTokens: this.maxTokens,
      contextWindow: this.contextWindow,
      tokenizer: undefined,
      structuredOutput: false,
    };
  }

  // ---------------------------------------------------------------- ledger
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
    return this.baseUrl.endsWith("/chat/completions") ? this.baseUrl : this.baseUrl + "/chat/completions";
  }

  private headers(stream: boolean): Record<string, string> {
    if (!this.apiKey) {
      throw new IdemcoreAPIError("Missing Idemcore API key. Pass apiKey to IdemcoreLLM or set IDEMCORE_API_KEY.");
    }
    return {
      "content-type": "application/json",
      accept: stream ? "text/event-stream" : "application/json",
      authorization: "Bearer " + this.apiKey,
      ...this.defaultHeaders,
    };
  }

  /** Build the request body. temperature is always 0, whatever the caller passed. */
  buildRequestBody(
    messages: ChatMessage<IdemcoreMessageOptions>[],
    tools: BaseTool[] | undefined,
    additional: IdemcoreChatOptions | undefined,
    stream: boolean,
  ): Record<string, unknown> {
    const extra = additional ?? {};
    const body: Record<string, unknown> = { ...(extra.extraBody ?? {}) };
    body.model = this.model;
    body.messages = convertMessagesToOpenAI(messages);
    body.stream = stream;
    const maxTokens = extra.maxTokens ?? extra.max_tokens ?? this.maxTokens;
    if (maxTokens !== undefined) body.max_tokens = maxTokens;
    if (extra.topP !== undefined) body.top_p = extra.topP;
    if (extra.seed !== undefined) body.seed = extra.seed;
    if (extra.stop !== undefined) body.stop = extra.stop;
    const oaiTools = toOpenAITools(tools);
    if (oaiTools) {
      body.tools = oaiTools;
      if (extra.toolChoice !== undefined) body.tool_choice = extra.toolChoice;
    }
    if (stream) body.stream_options = { include_usage: true };
    body.temperature = 0;
    return body;
  }

  private async post(body: Record<string, unknown>, stream: boolean): Promise<Response> {
    const init: RequestInit = { method: "POST", headers: this.headers(stream), body: JSON.stringify(body) };
    if (this.timeout !== undefined) init.signal = AbortSignal.timeout(this.timeout);
    let res: Response;
    try {
      res = await this.fetchImpl(this.endpoint(), init);
    } catch (err) {
      throw new IdemcoreAPIError("Idemcore request failed: " + (err instanceof Error ? err.message : String(err)));
    }
    if (!res.ok) {
      let text = "";
      try {
        text = await res.text();
      } catch {
        text = "";
      }
      throw new IdemcoreAPIError(
        "Idemcore API returned HTTP " + res.status + (text ? ": " + text.slice(0, 500) : ""),
        res.status,
        text,
      );
    }
    return res;
  }

  private recordReceipt(
    receipt: IdemcoreReceipt | null,
    receiptSha256: string | null,
    responseId: string | null,
    model: string | null,
  ): void {
    if (!receipt) return;
    this.receiptLedger.record(receipt, { receiptSha256, responseId, model });
  }

  // ------------------------------------------------------------------ chat
  chat(
    params: LLMChatParamsStreaming<IdemcoreChatOptions, IdemcoreMessageOptions>,
  ): Promise<AsyncIterable<ChatResponseChunk<IdemcoreMessageOptions>>>;
  chat(
    params: LLMChatParamsNonStreaming<IdemcoreChatOptions, IdemcoreMessageOptions>,
  ): Promise<ChatResponse<IdemcoreMessageOptions>>;
  async chat(
    params:
      | LLMChatParamsStreaming<IdemcoreChatOptions, IdemcoreMessageOptions>
      | LLMChatParamsNonStreaming<IdemcoreChatOptions, IdemcoreMessageOptions>,
  ): Promise<ChatResponse<IdemcoreMessageOptions> | AsyncIterable<ChatResponseChunk<IdemcoreMessageOptions>>> {
    const messages = params.messages as ChatMessage<IdemcoreMessageOptions>[];
    if (params.stream) {
      const body = this.buildRequestBody(messages, params.tools, params.additionalChatOptions, true);
      const res = await this.post(body, true);
      return this.streamChat(res);
    }
    const body = this.buildRequestBody(messages, params.tools, params.additionalChatOptions, false);
    return this.chatOnce(body);
  }

  private async chatOnce(body: Record<string, unknown>): Promise<ChatResponse<IdemcoreMessageOptions>> {
    const res = await this.post(body, false);
    let data: unknown;
    try {
      data = await res.json();
    } catch {
      throw new IdemcoreAPIError("Idemcore API returned a body that is not valid JSON.", res.status);
    }
    if (!isRecord(data)) {
      throw new IdemcoreAPIError("Idemcore API returned an unexpected response shape.", res.status);
    }
    const choices = Array.isArray(data.choices) ? data.choices : [];
    const choice = isRecord(choices[0]) ? choices[0] : {};
    const message = isRecord(choice.message) ? choice.message : {};
    const text = contentToText(message.content);
    const role = "assistant" as const;

    const { receipt, receiptSha256 } = extractReceipt(data, res.headers);
    const responseId = typeof data.id === "string" ? data.id : null;
    const model = typeof data.model === "string" ? data.model : String(this.model);
    this.recordReceipt(receipt, receiptSha256, responseId, model);
    const meta: IdemcoreReceiptMetadata | undefined = receipt ? { receipt, receiptSha256 } : undefined;
    const usage = usageFrom(data.usage);

    const options: Record<string, unknown> = {};
    const toolCalls = toolCallsFromMessage(message);
    if (toolCalls.length > 0) options.toolCall = toolCalls;
    if (meta) options.idemcore_receipt = meta;
    if (usage) options.usage = usage;
    if (typeof choice.finish_reason === "string") options.finish_reason = choice.finish_reason;

    const raw: Record<string, unknown> = { ...data };
    if (meta) raw.idemcore_receipt = meta;

    return {
      raw,
      message: {
        role,
        content: text,
        options: options as IdemcoreMessageOptions,
      },
    };
  }

  private async *streamChat(res: Response): AsyncGenerator<ChatResponseChunk<IdemcoreMessageOptions>> {
    if (!res.body) throw new IdemcoreAPIError("Idemcore API returned an empty stream.", res.status);

    const headerReceipt = extractReceipt(null, res.headers);
    let receipt = headerReceipt.receipt;
    let receiptSha256 = headerReceipt.receiptSha256;
    let responseId: string | null = null;
    let model: string = String(this.model);
    let finishReason: string | undefined;
    let usage: IdemcoreUsage | undefined;
    const toolCalls = new Map<number, StreamToolCall>();
    let sawToolCall = false;
    const rawChunks: unknown[] = [];

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let streamDone = false;
    const pending: ChatResponseChunk<IdemcoreMessageOptions>[] = [];

    const handleEvent = (payload: string): void => {
      if (payload === "[DONE]") return;
      let chunk: unknown;
      try {
        chunk = JSON.parse(payload);
      } catch {
        return;
      }
      if (!isRecord(chunk)) return;
      rawChunks.push(chunk);
      if (typeof chunk.id === "string") responseId = chunk.id;
      if (typeof chunk.model === "string") model = chunk.model;
      const found = extractReceipt(chunk, null);
      if (found.receipt) {
        receipt = found.receipt;
        receiptSha256 = found.receiptSha256;
      }
      const u = usageFrom(chunk.usage);
      if (u) usage = u;
      const choices = Array.isArray(chunk.choices) ? chunk.choices : [];
      const choice = isRecord(choices[0]) ? choices[0] : undefined;
      if (!choice) return;
      if (typeof choice.finish_reason === "string") finishReason = choice.finish_reason;
      const delta = isRecord(choice.delta) ? choice.delta : {};
      const text = contentToText(delta.content);
      let touchedToolCall = false;
      if (Array.isArray(delta.tool_calls)) {
        for (const tc of delta.tool_calls) {
          if (!isRecord(tc)) continue;
          const index = typeof tc.index === "number" ? tc.index : 0;
          const fn = isRecord(tc.function) ? tc.function : {};
          const current = toolCalls.get(index) ?? { id: "", name: "", input: "" };
          if (typeof tc.id === "string" && tc.id) current.id = tc.id;
          if (typeof fn.name === "string" && fn.name && !current.name) current.name = fn.name;
          if (typeof fn.arguments === "string") current.input += fn.arguments;
          toolCalls.set(index, current);
          touchedToolCall = true;
          sawToolCall = true;
        }
      }
      if (!text && !touchedToolCall) return;
      const out: ChatResponseChunk<IdemcoreMessageOptions> = { raw: chunk, delta: text };
      if (sawToolCall && touchedToolCall) {
        out.options = { toolCall: this.snapshotToolCalls(toolCalls, false) } as IdemcoreMessageOptions;
      }
      pending.push(out);
    };

    const drainLines = (final: boolean): void => {
      const lines = buffer.split(/\r?\n/);
      buffer = final ? "" : (lines.pop() ?? "");
      for (const line of lines) {
        const trimmed = line.trim();
        if (!trimmed.startsWith("data:")) continue;
        handleEvent(trimmed.slice(5).trim());
      }
    };

    try {
      while (!streamDone) {
        const r = await reader.read();
        if (r.done) {
          buffer += decoder.decode();
          streamDone = true;
          drainLines(true);
        } else {
          buffer += decoder.decode(r.value, { stream: true });
          drainLines(false);
        }
        while (pending.length > 0) yield pending.shift() as ChatResponseChunk<IdemcoreMessageOptions>;
      }
    } finally {
      reader.releaseLock();
    }

    if (receipt) this.recordReceipt(receipt, receiptSha256, responseId, model);
    const meta: IdemcoreReceiptMetadata | undefined = receipt ? { receipt, receiptSha256 } : undefined;
    const options: Record<string, unknown> = {};
    if (sawToolCall) options.toolCall = this.snapshotToolCalls(toolCalls, true);
    if (meta) options.idemcore_receipt = meta;
    if (usage) options.usage = usage;
    if (finishReason !== undefined) options.finish_reason = finishReason;
    const raw: Record<string, unknown> = { id: responseId, model, chunks: rawChunks };
    if (usage) raw.usage = usage;
    if (finishReason !== undefined) raw.finish_reason = finishReason;
    if (meta) raw.idemcore_receipt = meta;
    yield { raw, delta: "", options: options as IdemcoreMessageOptions };
  }

  private snapshotToolCalls(map: Map<number, StreamToolCall>, final: boolean): (ToolCall | PartialToolCall)[] {
    return [...map.entries()]
      .sort((a, b) => a[0] - b[0])
      .map(([, c]) => {
        if (final) {
          let parsed: unknown = c.input;
          if (c.input.trim()) {
            try {
              parsed = JSON.parse(c.input);
            } catch {
              parsed = c.input;
            }
          } else {
            parsed = {};
          }
          return { id: c.id, name: c.name, input: parsed } as ToolCall;
        }
        return { id: c.id, name: c.name, input: c.input };
      });
  }

  // -------------------------------------------------------------- complete
  complete(params: LLMCompletionParamsStreaming): Promise<AsyncIterable<CompletionResponse>>;
  complete(params: LLMCompletionParamsNonStreaming): Promise<CompletionResponse>;
  async complete(
    params: LLMCompletionParamsStreaming | LLMCompletionParamsNonStreaming,
  ): Promise<CompletionResponse | AsyncIterable<CompletionResponse>> {
    const messages: ChatMessage<IdemcoreMessageOptions>[] = [{ role: "user", content: params.prompt }];
    if (params.stream) {
      const stream = await this.chat({ messages, stream: true });
      return (async function* (): AsyncGenerator<CompletionResponse> {
        for await (const chunk of stream) {
          yield { text: chunk.delta, raw: chunk.raw };
        }
      })();
    }
    const response = await this.chat({ messages });
    return { text: contentToText(response.message.content), raw: response.raw };
  }
}
