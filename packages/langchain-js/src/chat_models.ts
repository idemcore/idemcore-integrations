import {
  AIMessage,
  AIMessageChunk,
  type BaseMessage,
  ToolMessage,
} from "@langchain/core/messages";
import {
  BaseChatModel,
  type BaseChatModelCallOptions,
  type BaseChatModelParams,
  type BindToolsInput,
} from "@langchain/core/language_models/chat_models";
import { ChatGenerationChunk, type ChatResult } from "@langchain/core/outputs";
import type { CallbackManagerForLLMRun } from "@langchain/core/callbacks/manager";
import { RunnableBinding, type Runnable } from "@langchain/core/runnables";
import type { BaseLanguageModelInput } from "@langchain/core/language_models/base";
import { convertToOpenAITool } from "@langchain/core/utils/function_calling";
import { toJsonSchema } from "@langchain/core/utils/json_schema";
import { StructuredOutputParser } from "@langchain/core/output_parsers";
import type { UsageMetadata } from "@langchain/core/messages";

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

export type FetchLike = (input: string, init?: RequestInit) => Promise<Response>;

export type OpenAIToolDefinition = {
  type: "function";
  function: { name: string; description?: string; parameters?: Record<string, unknown> };
};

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

export interface ChatIdemcoreInput extends BaseChatModelParams {
  /** Model identifier. Defaults to qwen3-30b-a3b-fp8. */
  model?: IdemcoreModelId;
  /** API key. Defaults to IDEMCORE_API_KEY. */
  apiKey?: string;
  /** API base URL. Defaults to IDEMCORE_BASE_URL or https://api.idemcore.net/v1. */
  baseUrl?: string;
  /** Accepted for compatibility; requests are always sent with temperature 0. */
  temperature?: number;
  maxTokens?: number;
  /** Extra headers sent with every request. */
  defaultHeaders?: Record<string, string>;
  /** Custom fetch implementation (useful for tests). Defaults to global fetch. */
  fetch?: FetchLike;
  /** Request timeout in milliseconds. */
  timeout?: number;
  /** Ledger that records receipts. A new ledger is created when omitted. */
  receiptLedger?: ReceiptLedger;
  /** Default tools bound to the model. */
  tools?: OpenAIToolDefinition[];
  tool_choice?: ChatIdemcoreCallOptions["tool_choice"];
}

export interface ChatIdemcoreCallOptions extends BaseChatModelCallOptions {
  tools?: BindToolsInput[];
  /** Accepted for compatibility; requests are always sent with temperature 0. */
  temperature?: number;
  maxTokens?: number;
}

type OpenAIMessage = Record<string, unknown>;

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function contentToText(content: unknown): string {
  if (typeof content === "string") return content;
  if (Array.isArray(content)) {
    return content
      .map((part) => {
        if (typeof part === "string") return part;
        if (isRecord(part) && typeof part.text === "string") return part.text;
        return "";
      })
      .join("");
  }
  return "";
}

function parseArgs(raw: unknown): { args: Record<string, unknown>; ok: boolean } {
  if (isRecord(raw)) return { args: raw, ok: true };
  if (typeof raw !== "string") return { args: {}, ok: false };
  if (!raw.trim()) return { args: {}, ok: true };
  try {
    const parsed = JSON.parse(raw) as unknown;
    return isRecord(parsed) ? { args: parsed, ok: true } : { args: {}, ok: false };
  } catch {
    return { args: {}, ok: false };
  }
}

/** Convert LangChain messages to OpenAI-compatible chat messages. */
export function convertMessagesToOpenAI(messages: BaseMessage[]): OpenAIMessage[] {
  const out: OpenAIMessage[] = [];
  for (const m of messages) {
    const type = m.getType();
    if (type === "system") {
      out.push({ role: "system", content: contentToText(m.content) });
    } else if (type === "human") {
      out.push({ role: "user", content: contentToText(m.content) });
    } else if (type === "ai") {
      const ai = m as AIMessage;
      const text = contentToText(m.content);
      const msg: OpenAIMessage = { role: "assistant", content: text || null };
      const calls = ai.tool_calls ?? [];
      if (calls.length > 0) {
        msg.tool_calls = calls.map((tc) => ({
          id: tc.id ?? "",
          type: "function",
          function: { name: tc.name, arguments: JSON.stringify(tc.args ?? {}) },
        }));
      } else if (msg.content === null) {
        msg.content = "";
      }
      out.push(msg);
    } else if (type === "tool") {
      const tm = m as ToolMessage;
      out.push({ role: "tool", tool_call_id: tm.tool_call_id, content: contentToText(m.content) });
    } else {
      out.push({ role: "user", content: contentToText(m.content) });
    }
  }
  return out;
}

function normalizeTools(tools: BindToolsInput[] | undefined): OpenAIToolDefinition[] | undefined {
  if (!tools || tools.length === 0) return undefined;
  return tools.map((t) => {
    if (isRecord(t) && t.type === "function" && isRecord(t.function)) {
      return t as unknown as OpenAIToolDefinition;
    }
    return convertToOpenAITool(t as never) as unknown as OpenAIToolDefinition;
  });
}

function normalizeToolChoice(choice: unknown): unknown {
  if (choice === undefined) return undefined;
  if (choice === "any" || choice === "required") {
    return typeof choice === "string" && choice === "any" ? "required" : choice;
  }
  if (typeof choice === "string" && choice !== "auto" && choice !== "none") {
    return { type: "function", function: { name: choice } };
  }
  return choice;
}

function usageFrom(usage: unknown): UsageMetadata | undefined {
  if (!isRecord(usage)) return undefined;
  const input = typeof usage.prompt_tokens === "number" ? usage.prompt_tokens : 0;
  const output = typeof usage.completion_tokens === "number" ? usage.completion_tokens : 0;
  const total = typeof usage.total_tokens === "number" ? usage.total_tokens : input + output;
  return { input_tokens: input, output_tokens: output, total_tokens: total };
}

/** Parse a JSON object from model text, tolerating Markdown code fences. */
export function parseJsonText(text: string): unknown {
  let t = text.trim();
  const fence = /^\x60\x60\x60(?:json)?\s*([\s\S]*?)\x60\x60\x60$/i.exec(t);
  if (fence && fence[1] !== undefined) t = fence[1].trim();
  try {
    return JSON.parse(t);
  } catch {
    const start = t.indexOf("{");
    const end = t.lastIndexOf("}");
    if (start >= 0 && end > start) return JSON.parse(t.slice(start, end + 1));
    throw new Error("Model output is not valid JSON.");
  }
}

/**
 * LangChain.js chat model for Idemcore hosted models.
 *
 * Calls the OpenAI-compatible /v1/chat/completions endpoint and always sends
 * temperature 0. Signed receipts returned by the API are attached to
 * AIMessage.response_metadata.idemcore_receipt and recorded in a ReceiptLedger.
 */
export class ChatIdemcore extends BaseChatModel<ChatIdemcoreCallOptions, AIMessageChunk> {
  model: IdemcoreModelId;
  apiKey: string | undefined;
  baseUrl: string;
  /** Always 0: Idemcore requests are sent with temperature 0. */
  readonly temperature = 0;
  maxTokens: number | undefined;
  defaultHeaders: Record<string, string>;
  timeout: number | undefined;
  tools: OpenAIToolDefinition[] | undefined;
  tool_choice: ChatIdemcoreCallOptions["tool_choice"];
  readonly receiptLedger: ReceiptLedger;
  private readonly fetchImpl: FetchLike;

  constructor(fields: ChatIdemcoreInput = {}) {
    super(fields);
    this.model = fields.model ?? DEFAULT_IDEMCORE_MODEL;
    this.apiKey = fields.apiKey ?? process.env.IDEMCORE_API_KEY;
    this.baseUrl = (fields.baseUrl ?? process.env.IDEMCORE_BASE_URL ?? DEFAULT_IDEMCORE_BASE_URL).replace(
      /\/+$/,
      "",
    );
    this.maxTokens = fields.maxTokens;
    this.defaultHeaders = fields.defaultHeaders ?? {};
    this.timeout = fields.timeout;
    this.tools = fields.tools;
    this.tool_choice = fields.tool_choice;
    this.receiptLedger = fields.receiptLedger ?? new ReceiptLedger();
    this.fetchImpl = fields.fetch ?? ((input, init) => fetch(input, init));
  }

  _llmType(): string {
    return "idemcore";
  }

  static lc_name(): string {
    return "ChatIdemcore";
  }

  lc_namespace = ["idemcore", "chat_models"];

  /** @internal */
  _combineLLMOutput() {
    return {};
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
      throw new IdemcoreAPIError(
        "Missing Idemcore API key. Pass apiKey to ChatIdemcore or set IDEMCORE_API_KEY.",
      );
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
    messages: BaseMessage[],
    options: this["ParsedCallOptions"],
    stream: boolean,
  ): Record<string, unknown> {
    const body: Record<string, unknown> = {
      model: this.model,
      messages: convertMessagesToOpenAI(messages),
      temperature: 0,
      stream,
    };
    const maxTokens = options.maxTokens ?? this.maxTokens;
    if (maxTokens !== undefined) body.max_tokens = maxTokens;
    if (options.stop && options.stop.length > 0) body.stop = options.stop;
    const tools = normalizeTools(options.tools) ?? this.tools;
    if (tools && tools.length > 0) {
      body.tools = tools;
      const choice = normalizeToolChoice(options.tool_choice ?? this.tool_choice);
      if (choice !== undefined) body.tool_choice = choice;
    }
    if (stream) body.stream_options = { include_usage: true };
    return body;
  }

  private async post(
    body: Record<string, unknown>,
    options: this["ParsedCallOptions"],
    stream: boolean,
  ): Promise<Response> {
    const headers = this.headers(stream);
    const signals: AbortSignal[] = [];
    if (options.signal) signals.push(options.signal);
    if (this.timeout !== undefined) signals.push(AbortSignal.timeout(this.timeout));
    const init: RequestInit = { method: "POST", headers, body: JSON.stringify(body) };
    if (signals.length === 1) init.signal = signals[0];
    else if (signals.length > 1) init.signal = AbortSignal.any(signals);

    let res: Response;
    try {
      res = await this.fetchImpl(this.endpoint(), init);
    } catch (err) {
      throw new IdemcoreAPIError(
        "Idemcore request failed: " + (err instanceof Error ? err.message : String(err)),
      );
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

  async _generate(
    messages: BaseMessage[],
    options: this["ParsedCallOptions"],
    runManager?: CallbackManagerForLLMRun,
  ): Promise<ChatResult> {
    void runManager;
    const body = this.buildRequestBody(messages, options, false);
    const res = await this.post(body, options, false);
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
    const finishReason = typeof choice.finish_reason === "string" ? choice.finish_reason : undefined;

    const toolCalls: NonNullable<AIMessage["tool_calls"]> = [];
    const invalidToolCalls: NonNullable<AIMessage["invalid_tool_calls"]> = [];
    if (Array.isArray(message.tool_calls)) {
      for (const tc of message.tool_calls) {
        if (!isRecord(tc)) continue;
        const fn = isRecord(tc.function) ? tc.function : {};
        const name = typeof fn.name === "string" ? fn.name : "";
        const rawArgs = typeof fn.arguments === "string" ? fn.arguments : JSON.stringify(fn.arguments ?? {});
        const id = typeof tc.id === "string" ? tc.id : undefined;
        const parsed = parseArgs(fn.arguments);
        if (parsed.ok && name) {
          toolCalls.push({ id, name, args: parsed.args, type: "tool_call" });
        } else {
          invalidToolCalls.push({
            id,
            name,
            args: rawArgs,
            error: "Invalid tool call arguments.",
            type: "invalid_tool_call",
          });
        }
      }
    }

    const { receipt, receiptSha256 } = extractReceipt(data, res.headers);
    const responseId = typeof data.id === "string" ? data.id : null;
    const model = typeof data.model === "string" ? data.model : String(this.model);
    this.recordReceipt(receipt, receiptSha256, responseId, model);

    const usage = usageFrom(data.usage);
    const responseMetadata: Record<string, unknown> = { model_name: model };
    if (finishReason !== undefined) responseMetadata.finish_reason = finishReason;
    if (responseId !== null) responseMetadata.id = responseId;
    const meta: IdemcoreReceiptMetadata | undefined = receipt ? { receipt, receiptSha256 } : undefined;
    if (meta) responseMetadata.idemcore_receipt = meta;

    const aiMessage = new AIMessage({
      content: text,
      tool_calls: toolCalls,
      invalid_tool_calls: invalidToolCalls,
      usage_metadata: usage,
      response_metadata: responseMetadata,
      id: responseId ?? undefined,
    });

    return {
      generations: [
        { text, message: aiMessage, generationInfo: finishReason ? { finish_reason: finishReason } : {} },
      ],
      llmOutput: {
        model_name: model,
        ...(usage ? { tokenUsage: usage } : {}),
        ...(meta ? { idemcore_receipt: meta } : {}),
      },
    };
  }

  async *_streamResponseChunks(
    messages: BaseMessage[],
    options: this["ParsedCallOptions"],
    runManager?: CallbackManagerForLLMRun,
  ): AsyncGenerator<ChatGenerationChunk> {
    const body = this.buildRequestBody(messages, options, true);
    const res = await this.post(body, options, true);
    if (!res.body) throw new IdemcoreAPIError("Idemcore API returned an empty stream.", res.status);

    const headerReceipt = extractReceipt(null, res.headers);
    let receipt = headerReceipt.receipt;
    let receiptSha256 = headerReceipt.receiptSha256;
    let responseId: string | null = null;
    let model: string = String(this.model);
    let finishReason: string | undefined;
    let usage: UsageMetadata | undefined;

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let streamDone = false;
    const pendingChunks: ChatGenerationChunk[] = [];

    const handleEvent = (payload: string): void => {
      if (payload === "[DONE]") return;
      let chunk: unknown;
      try {
        chunk = JSON.parse(payload);
      } catch {
        return;
      }
      if (!isRecord(chunk)) return;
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
      const toolCallChunks: NonNullable<AIMessageChunk["tool_call_chunks"]> = [];
      if (Array.isArray(delta.tool_calls)) {
        for (const tc of delta.tool_calls) {
          if (!isRecord(tc)) continue;
          const fn = isRecord(tc.function) ? tc.function : {};
          toolCallChunks.push({
            id: typeof tc.id === "string" ? tc.id : undefined,
            name: typeof fn.name === "string" ? fn.name : undefined,
            args: typeof fn.arguments === "string" ? fn.arguments : undefined,
            index: typeof tc.index === "number" ? tc.index : 0,
            type: "tool_call_chunk",
          });
        }
      }
      if (!text && toolCallChunks.length === 0) return;
      const message = new AIMessageChunk({ content: text, tool_call_chunks: toolCallChunks });
      pendingChunks.push(new ChatGenerationChunk({ text, message }));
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
        while (pendingChunks.length > 0) {
          const c = pendingChunks.shift() as ChatGenerationChunk;
          if (c.text) await runManager?.handleLLMNewToken(c.text);
          yield c;
        }
      }
    } finally {
      reader.releaseLock();
    }

    if (receipt) this.recordReceipt(receipt, receiptSha256, responseId, model);
    const responseMetadata: Record<string, unknown> = { model_name: model };
    if (finishReason !== undefined) responseMetadata.finish_reason = finishReason;
    if (responseId !== null) responseMetadata.id = responseId;
    const meta: IdemcoreReceiptMetadata | undefined = receipt ? { receipt, receiptSha256 } : undefined;
    if (meta) responseMetadata.idemcore_receipt = meta;

    const finalMessage = new AIMessageChunk({
      content: "",
      usage_metadata: usage,
      response_metadata: responseMetadata,
      id: responseId ?? undefined,
    });
    yield new ChatGenerationChunk({
      text: "",
      message: finalMessage,
      generationInfo: finishReason ? { finish_reason: finishReason } : {},
    });
  }

  // ----------------------------------------------------------------- tools
  override bindTools(
    tools: BindToolsInput[],
    kwargs?: Partial<ChatIdemcoreCallOptions>,
  ): Runnable<BaseLanguageModelInput, AIMessageChunk, ChatIdemcoreCallOptions> {
    return new RunnableBinding({
      bound: this,
      kwargs: { ...(kwargs ?? {}), tools: normalizeTools(tools) ?? [] },
      config: {},
    }) as unknown as Runnable<BaseLanguageModelInput, AIMessageChunk, ChatIdemcoreCallOptions>;
  }

  override withStructuredOutput<RunOutput extends Record<string, any> = Record<string, any>>(
    outputSchema: any,
    config?: any,
  ): Runnable<any, any, any> {
    void (0 as unknown as RunOutput);
    const includeRaw = config?.includeRaw === true;
    const method: string = config?.method ?? "functionCalling";

    const isZodLike =
      isRecord(outputSchema) &&
      (typeof (outputSchema as { parse?: unknown }).parse === "function" ||
        typeof (outputSchema as Record<string, unknown>)["~standard"] === "object" ||
        "_def" in outputSchema);

    let jsonSchema: Record<string, unknown>;
    let name: string;
    let zodParser: StructuredOutputParser<any> | null = null;

    if (!isZodLike && isRecord(outputSchema)) {
      jsonSchema = { ...(outputSchema as Record<string, unknown>) };
      name =
        config?.name ??
        (typeof jsonSchema.title === "string"
          ? jsonSchema.title
          : typeof jsonSchema.name === "string"
            ? jsonSchema.name
            : "extract");
      delete jsonSchema.title;
      if (typeof jsonSchema.name === "string" && isRecord(jsonSchema.parameters)) {
        // OpenAI-style { name, parameters } wrapper
      }
    } else {
      jsonSchema = toJsonSchema(outputSchema) as Record<string, unknown>;
      name = config?.name ?? "extract";
      try {
        zodParser = StructuredOutputParser.fromZodSchema(outputSchema);
      } catch {
        zodParser = null;
      }
    }
    if (typeof jsonSchema.$schema === "string") delete jsonSchema.$schema;

    const parseText = async (text: string): Promise<unknown> => {
      if (zodParser) return zodParser.parse(text);
      return parseJsonText(text);
    };

    let llm: Runnable<any, AIMessageChunk, any>;
    if (method === "jsonMode") {
      llm = this as unknown as Runnable<any, AIMessageChunk, any>;
    } else {
      llm = this.bindTools(
        [
          {
            type: "function",
            function: { name, description: "Record the structured output.", parameters: jsonSchema },
          },
        ],
        { tool_choice: name },
      ) as unknown as Runnable<any, AIMessageChunk, any>;
    }

    const parseStep = async (message: AIMessage | AIMessageChunk): Promise<unknown> => {
      let parsed: unknown;
      const call = method === "jsonMode" ? undefined : message.tool_calls?.[0];
      if (call) {
        parsed = call.args;
        if (zodParser) {
          try {
            parsed = await zodParser.parse(JSON.stringify(call.args));
          } catch {
            parsed = call.args;
          }
        }
      } else {
        parsed = await parseText(contentToText(message.content));
      }
      return includeRaw ? { raw: message, parsed } : parsed;
    };

    return llm.pipe(parseStep as never) as Runnable<any, any, any>;
  }
}
