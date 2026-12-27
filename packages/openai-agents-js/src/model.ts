import {
  Usage,
  type AgentInputItem,
  type AgentOutputItem,
  type Model,
  type ModelRequest,
  type ModelResponse,
  type StreamEvent,
} from "@openai/agents-core";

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

export interface IdemcoreModelOptions {
  /** Model identifier. Defaults to qwen3-30b-a3b-fp8. An "idemcore/" prefix is stripped. */
  model?: IdemcoreModelId;
  /** API key. Defaults to IDEMCORE_API_KEY. */
  apiKey?: string;
  /** API base URL. Defaults to IDEMCORE_BASE_URL or https://api.idemcore.net/v1. */
  baseUrl?: string;
  /** Accepted for compatibility; requests are always sent with temperature 0. */
  temperature?: number;
  /** Extra headers sent with every request. */
  defaultHeaders?: Record<string, string>;
  /** Custom fetch implementation (useful for tests). Defaults to global fetch. */
  fetch?: FetchLike;
  /** Request timeout in milliseconds. */
  timeout?: number;
  /** Ledger that records receipts. A new ledger is created when omitted. */
  receiptLedger?: ReceiptLedger;
}

type Json = Record<string, unknown>;

export function isRecord(value: unknown): value is Json {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/** Strip an optional "idemcore/" provider prefix from a model name. */
export function normalizeModelName(name: string): string {
  return name.startsWith("idemcore/") ? name.slice("idemcore/".length) : name;
}

function textOfParts(content: unknown): string {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";
  return content
    .map((part) => {
      if (typeof part === "string") return part;
      if (!isRecord(part)) return "";
      if (typeof part.text === "string") return part.text;
      if (typeof part.refusal === "string") return part.refusal;
      return "";
    })
    .join("");
}

function userContentToOpenAI(content: unknown): unknown {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";
  const parts: unknown[] = [];
  for (const part of content) {
    if (!isRecord(part)) continue;
    if (part.type === "input_text" && typeof part.text === "string") {
      parts.push({ type: "text", text: part.text });
    } else if (part.type === "input_image" && typeof part.image === "string") {
      const image: Json = { url: part.image };
      if (typeof part.detail === "string") image.detail = part.detail;
      parts.push({ type: "image_url", image_url: image });
    }
  }
  if (parts.length > 0 && parts.every((p) => isRecord(p) && p.type === "text")) {
    return parts.map((p) => (p as Json).text as string).join("");
  }
  return parts;
}

function toolOutputToText(output: unknown): string {
  if (typeof output === "string") return output;
  if (isRecord(output)) {
    if (typeof output.text === "string") return output.text;
    return JSON.stringify(output);
  }
  if (Array.isArray(output)) {
    const texts = output.map((p) => (isRecord(p) && typeof p.text === "string" ? p.text : null));
    if (texts.every((t) => t !== null)) return texts.join("");
    return JSON.stringify(output);
  }
  return output === undefined || output === null ? "" : String(output);
}

/** Convert an Agents SDK model input (string or input items) to OpenAI chat messages. */
export function convertInputToMessages(input: string | AgentInputItem[], systemInstructions?: string): Json[] {
  const messages: Json[] = [];
  if (systemInstructions) messages.push({ role: "system", content: systemInstructions });
  if (typeof input === "string") {
    messages.push({ role: "user", content: input });
    return messages;
  }
  for (const raw of input) {
    const item = raw as unknown as Json;
    if (!isRecord(item)) continue;
    if (item.type === "function_call") {
      const call = {
        id: typeof item.callId === "string" ? item.callId : "",
        type: "function",
        function: {
          name: typeof item.name === "string" ? item.name : "",
          arguments: typeof item.arguments === "string" ? item.arguments : JSON.stringify(item.arguments ?? {}),
        },
      };
      const last = messages[messages.length - 1];
      if (last && last.role === "assistant" && Array.isArray(last.tool_calls)) {
        (last.tool_calls as unknown[]).push(call);
      } else {
        messages.push({ role: "assistant", content: null, tool_calls: [call] });
      }
      continue;
    }
    if (item.type === "function_call_result") {
      messages.push({
        role: "tool",
        tool_call_id: typeof item.callId === "string" ? item.callId : "",
        content: toolOutputToText(item.output),
      });
      continue;
    }
    if (item.role === "user") {
      messages.push({ role: "user", content: userContentToOpenAI(item.content) });
    } else if (item.role === "system") {
      messages.push({ role: "system", content: textOfParts(item.content) });
    } else if (item.role === "assistant") {
      const text = textOfParts(item.content);
      const last = messages[messages.length - 1];
      if (last && last.role === "assistant" && Array.isArray(last.tool_calls) && last.content === null && text) {
        last.content = text;
      } else {
        messages.push({ role: "assistant", content: text });
      }
    }
    // Other item types (reasoning, hosted tool calls, ...) have no chat-completions equivalent and are skipped.
  }
  return messages;
}

function toOpenAITools(request: ModelRequest): Json[] {
  const out: Json[] = [];
  for (const tool of request.tools ?? []) {
    if (tool.type !== "function") continue;
    const fn: Json = { name: tool.name, parameters: tool.parameters ?? { type: "object", properties: {} } };
    if (tool.description) fn.description = tool.description;
    if (typeof tool.strict === "boolean") fn.strict = tool.strict;
    out.push({ type: "function", function: fn });
  }
  for (const handoff of request.handoffs ?? []) {
    const fn: Json = {
      name: handoff.toolName,
      parameters: handoff.inputJsonSchema ?? { type: "object", properties: {} },
    };
    if (handoff.toolDescription) fn.description = handoff.toolDescription;
    if (typeof handoff.strictJsonSchema === "boolean") fn.strict = handoff.strictJsonSchema;
    out.push({ type: "function", function: fn });
  }
  return out;
}

function num(value: unknown): number {
  return typeof value === "number" && Number.isFinite(value) ? value : 0;
}

interface ParsedResponse {
  responseId: string;
  model: string;
  output: AgentOutputItem[];
  usage: { inputTokens: number; outputTokens: number; totalTokens: number };
  rawUsage: Json | undefined;
  finishReason: string | undefined;
  meta: IdemcoreReceiptMetadata | undefined;
  receipt: IdemcoreReceipt | null;
  receiptSha256: string | null;
}

function buildOutput(
  content: string,
  refusal: string | undefined,
  toolCalls: { id: string; name: string; arguments: string }[],
  responseId: string,
  meta: IdemcoreReceiptMetadata | undefined,
): AgentOutputItem[] {
  const output: AgentOutputItem[] = [];
  const providerData = meta ? { idemcore_receipt: meta } : undefined;
  if (content || refusal || toolCalls.length === 0) {
    const parts: Json[] = [];
    if (content || !refusal) parts.push({ type: "output_text", text: content });
    if (refusal) parts.push({ type: "refusal", refusal });
    const message: Json = {
      type: "message",
      role: "assistant",
      status: "completed",
      content: parts,
    };
    if (responseId) message.id = responseId + "-msg";
    if (providerData) message.providerData = providerData;
    output.push(message as unknown as AgentOutputItem);
  }
  for (const call of toolCalls) {
    const item: Json = {
      type: "function_call",
      callId: call.id,
      name: call.name,
      arguments: call.arguments,
      status: "completed",
    };
    if (providerData) item.providerData = providerData;
    output.push(item as unknown as AgentOutputItem);
  }
  return output;
}

function usageOf(usage: unknown): { inputTokens: number; outputTokens: number; totalTokens: number } {
  const u = isRecord(usage) ? usage : {};
  const inputTokens = num(u.prompt_tokens ?? u.input_tokens);
  const outputTokens = num(u.completion_tokens ?? u.output_tokens);
  const total = typeof u.total_tokens === "number" ? u.total_tokens : inputTokens + outputTokens;
  return { inputTokens, outputTokens, totalTokens: total };
}

/**
 * OpenAI Agents SDK (`@openai/agents-core`) `Model` for Idemcore hosted models.
 *
 * Calls the OpenAI-compatible /v1/chat/completions endpoint and always sends temperature 0.
 * Signed receipts returned by the API are attached to `providerData.idemcore_receipt` on the
 * `ModelResponse`, on output items and on the `response_done` stream event, and recorded in a
 * {@link ReceiptLedger}.
 */
export class IdemcoreModel implements Model {
  readonly model: string;
  readonly apiKey: string | undefined;
  readonly baseUrl: string;
  /** Always 0: Idemcore requests are sent with temperature 0. */
  readonly temperature = 0;
  readonly defaultHeaders: Record<string, string>;
  readonly timeout: number | undefined;
  readonly receiptLedger: ReceiptLedger;
  private readonly fetchImpl: FetchLike;

  constructor(options: IdemcoreModelOptions = {}) {
    this.model = normalizeModelName(options.model ?? DEFAULT_IDEMCORE_MODEL);
    this.apiKey = options.apiKey ?? process.env.IDEMCORE_API_KEY;
    this.baseUrl = (options.baseUrl ?? process.env.IDEMCORE_BASE_URL ?? DEFAULT_IDEMCORE_BASE_URL).replace(/\/+$/, "");
    this.defaultHeaders = options.defaultHeaders ?? {};
    this.timeout = options.timeout;
    this.receiptLedger = options.receiptLedger ?? new ReceiptLedger();
    this.fetchImpl = options.fetch ?? ((input, init) => fetch(input, init));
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
      throw new IdemcoreAPIError("Missing Idemcore API key. Pass apiKey to IdemcoreModel or set IDEMCORE_API_KEY.");
    }
    return {
      "content-type": "application/json",
      accept: stream ? "text/event-stream" : "application/json",
      authorization: "Bearer " + this.apiKey,
      ...this.defaultHeaders,
    };
  }

  /** Build the request body. temperature is always 0, whatever the caller passed. */
  buildRequestBody(request: ModelRequest, stream: boolean): Json {
    const settings = request.modelSettings ?? {};
    const providerData = isRecord(settings.providerData) ? settings.providerData : {};
    const extraBody = isRecord(providerData.extraBody) ? providerData.extraBody : {};
    const body: Json = { ...extraBody };
    body.model = this.model;
    body.messages = convertInputToMessages(request.input, request.systemInstructions);
    body.stream = stream;
    if (settings.maxTokens !== undefined) body.max_tokens = settings.maxTokens;
    if (settings.topP !== undefined) body.top_p = settings.topP;
    if (settings.frequencyPenalty !== undefined) body.frequency_penalty = settings.frequencyPenalty;
    if (settings.presencePenalty !== undefined) body.presence_penalty = settings.presencePenalty;
    if (typeof providerData.seed === "number") body.seed = providerData.seed;
    if (providerData.stop !== undefined) body.stop = providerData.stop;

    const tools = toOpenAITools(request);
    if (tools.length > 0) {
      body.tools = tools;
      if (settings.toolChoice !== undefined) {
        const choice = settings.toolChoice;
        body.tool_choice =
          choice === "auto" || choice === "none" || choice === "required"
            ? choice
            : { type: "function", function: { name: choice } };
      }
      if (settings.parallelToolCalls !== undefined) body.parallel_tool_calls = settings.parallelToolCalls;
    }

    const outputType = request.outputType as unknown;
    if (isRecord(outputType) && outputType.type === "json_schema") {
      body.response_format = {
        type: "json_schema",
        json_schema: {
          name: typeof outputType.name === "string" ? outputType.name : "output",
          strict: outputType.strict !== false,
          schema: outputType.schema ?? { type: "object", properties: {} },
        },
      };
    }

    if (stream) body.stream_options = { include_usage: true };
    body.temperature = 0;
    return body;
  }

  private async post(request: ModelRequest, stream: boolean): Promise<Response> {
    const body = this.buildRequestBody(request, stream);
    const signals: AbortSignal[] = [];
    if (request.signal) signals.push(request.signal);
    if (this.timeout !== undefined) signals.push(AbortSignal.timeout(this.timeout));
    if (typeof request.modelSettings?.timeoutMs === "number") {
      signals.push(AbortSignal.timeout(request.modelSettings.timeoutMs));
    }
    const init: RequestInit = { method: "POST", headers: this.headers(stream), body: JSON.stringify(body) };
    if (signals.length === 1) init.signal = signals[0];
    else if (signals.length > 1) init.signal = AbortSignal.any(signals);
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

  private record(parsed: ParsedResponse): void {
    if (!parsed.receipt) return;
    this.receiptLedger.record(parsed.receipt, {
      receiptSha256: parsed.receiptSha256,
      responseId: parsed.responseId || null,
      model: parsed.model || null,
    });
  }

  private providerData(parsed: ParsedResponse): Json {
    const pd: Json = { model: parsed.model };
    if (parsed.finishReason !== undefined) pd.finish_reason = parsed.finishReason;
    if (parsed.meta) pd.idemcore_receipt = parsed.meta;
    return pd;
  }

  // ----------------------------------------------------------- getResponse
  async getResponse(request: ModelRequest): Promise<ModelResponse> {
    const res = await this.post(request, false);
    let data: unknown;
    try {
      data = await res.json();
    } catch {
      throw new IdemcoreAPIError("Idemcore API returned a body that is not valid JSON.", res.status);
    }
    if (!isRecord(data)) {
      throw new IdemcoreAPIError("Idemcore API returned an unexpected response shape.", res.status);
    }
    const parsed = this.parseCompletion(data, res.headers);
    this.record(parsed);
    const response: ModelResponse = {
      usage: new Usage({ requests: 1, ...parsed.usage }),
      output: parsed.output,
      responseId: parsed.responseId,
      providerData: this.providerData(parsed),
    };
    if (request.modelSettings?.preserveRawUsage === true && parsed.rawUsage) response.rawUsage = parsed.rawUsage;
    return response;
  }

  private parseCompletion(data: Json, headers: Headers): ParsedResponse {
    const choices = Array.isArray(data.choices) ? data.choices : [];
    const choice = isRecord(choices[0]) ? choices[0] : {};
    const message = isRecord(choice.message) ? choice.message : {};
    const { receipt, receiptSha256 } = extractReceipt(data, headers);
    const meta: IdemcoreReceiptMetadata | undefined = receipt ? { receipt, receiptSha256 } : undefined;
    const responseId = typeof data.id === "string" ? data.id : "";
    const toolCalls: { id: string; name: string; arguments: string }[] = [];
    if (Array.isArray(message.tool_calls)) {
      for (const tc of message.tool_calls) {
        if (!isRecord(tc)) continue;
        const fn = isRecord(tc.function) ? tc.function : {};
        toolCalls.push({
          id: typeof tc.id === "string" ? tc.id : "",
          name: typeof fn.name === "string" ? fn.name : "",
          arguments: typeof fn.arguments === "string" ? fn.arguments : JSON.stringify(fn.arguments ?? {}),
        });
      }
    }
    return {
      responseId,
      model: typeof data.model === "string" ? data.model : this.model,
      output: buildOutput(
        textOfParts(message.content),
        typeof message.refusal === "string" && message.refusal ? message.refusal : undefined,
        toolCalls,
        responseId,
        meta,
      ),
      usage: usageOf(data.usage),
      rawUsage: isRecord(data.usage) ? data.usage : undefined,
      finishReason: typeof choice.finish_reason === "string" ? choice.finish_reason : undefined,
      meta,
      receipt,
      receiptSha256,
    };
  }

  // ----------------------------------------------------- getStreamedResponse
  async *getStreamedResponse(request: ModelRequest): AsyncIterable<StreamEvent> {
    const res = await this.post(request, true);
    if (!res.body) throw new IdemcoreAPIError("Idemcore API returned an empty stream.", res.status);

    yield { type: "response_started" };

    const headerReceipt = extractReceipt(null, res.headers);
    let receipt = headerReceipt.receipt;
    let receiptSha256 = headerReceipt.receiptSha256;
    let responseId = "";
    let model = this.model;
    let finishReason: string | undefined;
    let usage: unknown;
    let content = "";
    let refusal = "";
    const toolCalls = new Map<number, { id: string; name: string; arguments: string }>();

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    const handle = function* (payload: string): Generator<StreamEvent> {
      if (payload === "[DONE]" || !payload.trim()) return;
      let chunk: unknown;
      try {
        chunk = JSON.parse(payload);
      } catch {
        return;
      }
      if (!isRecord(chunk)) return;
      if (isRecord(chunk.error)) {
        throw new IdemcoreAPIError(
          "Idemcore API stream error: " + (typeof chunk.error.message === "string" ? chunk.error.message : "unknown"),
        );
      }
      if (typeof chunk.id === "string" && chunk.id) responseId = chunk.id;
      if (typeof chunk.model === "string" && chunk.model) model = chunk.model;
      const found = extractReceipt(chunk, null);
      if (found.receipt) {
        receipt = found.receipt;
        receiptSha256 = found.receiptSha256;
      }
      if (isRecord(chunk.usage)) usage = chunk.usage;
      const choices = Array.isArray(chunk.choices) ? chunk.choices : [];
      const choice = isRecord(choices[0]) ? choices[0] : undefined;
      if (!choice) return;
      if (typeof choice.finish_reason === "string") finishReason = choice.finish_reason;
      const delta = isRecord(choice.delta) ? choice.delta : {};
      const text = textOfParts(delta.content);
      if (text) {
        content += text;
        yield { type: "output_text_delta", delta: text };
      }
      if (typeof delta.refusal === "string") refusal += delta.refusal;
      if (Array.isArray(delta.tool_calls)) {
        for (const tc of delta.tool_calls) {
          if (!isRecord(tc)) continue;
          const index = typeof tc.index === "number" ? tc.index : 0;
          const fn = isRecord(tc.function) ? tc.function : {};
          const current = toolCalls.get(index) ?? { id: "", name: "", arguments: "" };
          if (typeof tc.id === "string" && tc.id) current.id = tc.id;
          if (typeof fn.name === "string" && fn.name && !current.name) current.name = fn.name;
          if (typeof fn.arguments === "string") current.arguments += fn.arguments;
          toolCalls.set(index, current);
        }
      }
    };

    const drain = function* (flush: boolean): Generator<StreamEvent> {
      buffer = buffer.replace(/\r\n/g, "\n");
      let idx = buffer.indexOf("\n\n");
      while (idx !== -1) {
        const block = buffer.slice(0, idx);
        buffer = buffer.slice(idx + 2);
        const data = block
          .split("\n")
          .filter((l) => l.startsWith("data:"))
          .map((l) => l.slice(5).replace(/^ /, ""))
          .join("\n");
        if (data) yield* handle(data);
        idx = buffer.indexOf("\n\n");
      }
      if (flush && buffer.trim()) {
        const rest = buffer;
        buffer = "";
        const data = rest
          .split("\n")
          .filter((l) => l.startsWith("data:"))
          .map((l) => l.slice(5).replace(/^ /, ""))
          .join("\n");
        if (data) yield* handle(data);
        else if (rest.trim().startsWith("{")) yield* handle(rest.trim());
      }
    };

    try {
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        yield* drain(false);
      }
      buffer += decoder.decode();
      yield* drain(true);
    } finally {
      reader.releaseLock();
    }

    const meta: IdemcoreReceiptMetadata | undefined = receipt ? { receipt, receiptSha256 } : undefined;
    const calls = [...toolCalls.entries()].sort((a, b) => a[0] - b[0]).map(([, c]) => c);
    const parsed: ParsedResponse = {
      responseId,
      model,
      output: buildOutput(content, refusal || undefined, calls, responseId, meta),
      usage: usageOf(usage),
      rawUsage: isRecord(usage) ? usage : undefined,
      finishReason,
      meta,
      receipt,
      receiptSha256,
    };
    this.record(parsed);
    const providerData = this.providerData(parsed);
    const response: Json = {
      id: parsed.responseId,
      usage: { requests: 1, ...parsed.usage },
      output: parsed.output,
      providerData,
    };
    if (request.modelSettings?.preserveRawUsage === true && parsed.rawUsage) response.rawUsage = parsed.rawUsage;
    yield { type: "response_done", response, providerData } as unknown as StreamEvent;
  }
}
