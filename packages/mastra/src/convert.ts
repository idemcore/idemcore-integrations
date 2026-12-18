import type {
  LanguageModelV1CallOptions,
  LanguageModelV1CallWarning,
  LanguageModelV1FinishReason,
  LanguageModelV1FunctionTool,
  LanguageModelV1Prompt,
  LanguageModelV1ToolChoice,
} from "./types.js";

export type Json = Record<string, unknown>;

export function isRecord(value: unknown): value is Json {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

export interface WireToolCall {
  id: string;
  type: "function";
  function: { name: string; arguments: string };
}

export type WireMessage =
  | { role: "system"; content: string }
  | { role: "user"; content: string }
  | { role: "assistant"; content: string | null; tool_calls?: WireToolCall[] }
  | { role: "tool"; tool_call_id: string; content: string };

export interface WireTool {
  type: "function";
  function: { name: string; description?: string; parameters: unknown };
}

/** Raised when a prompt cannot be converted to chat messages. */
export class IdemcorePromptError extends Error {
  readonly prompt: unknown;
  constructor(message: string, prompt: unknown) {
    super(message);
    this.name = "IdemcorePromptError";
    this.prompt = prompt;
  }
}

/** Convert a `LanguageModelV1Prompt` into OpenAI-compatible chat messages. */
export function convertPrompt(prompt: LanguageModelV1Prompt): WireMessage[] {
  const messages: WireMessage[] = [];
  for (const message of prompt as Array<{
    role: string;
    content: unknown;
  }>) {
    if (message.role === "system") {
      messages.push({ role: "system", content: String(message.content ?? "") });
      continue;
    }
    if (message.role === "user") {
      const parts = Array.isArray(message.content) ? message.content : [];
      const text: string[] = [];
      if (typeof message.content === "string") text.push(message.content);
      for (const part of parts) {
        if (isRecord(part) && part.type === "text") {
          text.push(typeof part.text === "string" ? part.text : "");
        } else {
          const kind = isRecord(part) ? String(part.type) : typeof part;
          throw new IdemcorePromptError(
            "Unsupported user content part type '" +
              kind +
              "'. Idemcore chat accepts text parts.",
            prompt,
          );
        }
      }
      messages.push({ role: "user", content: text.join("") });
      continue;
    }
    if (message.role === "assistant") {
      const parts = Array.isArray(message.content) ? message.content : [];
      const text: string[] = [];
      if (typeof message.content === "string") text.push(message.content);
      const toolCalls: WireToolCall[] = [];
      for (const part of parts) {
        if (!isRecord(part)) continue;
        if (part.type === "text") {
          text.push(typeof part.text === "string" ? part.text : "");
        } else if (part.type === "tool-call") {
          toolCalls.push({
            id: String(part.toolCallId ?? ""),
            type: "function",
            function: {
              name: String(part.toolName ?? ""),
              arguments:
                typeof part.args === "string"
                  ? part.args
                  : JSON.stringify(part.args ?? {}),
            },
          });
        }
      }
      const joined = text.join("");
      if (toolCalls.length > 0) {
        messages.push({
          role: "assistant",
          content: joined.length > 0 ? joined : null,
          tool_calls: toolCalls,
        });
      } else {
        messages.push({ role: "assistant", content: joined });
      }
      continue;
    }
    if (message.role === "tool") {
      const parts = Array.isArray(message.content) ? message.content : [];
      for (const part of parts) {
        if (!isRecord(part)) continue;
        messages.push({
          role: "tool",
          tool_call_id: String(part.toolCallId ?? ""),
          content:
            typeof part.result === "string"
              ? part.result
              : JSON.stringify(part.result ?? null),
        });
      }
      continue;
    }
    throw new IdemcorePromptError(
      "Unsupported message role '" + String(message.role) + "'.",
      prompt,
    );
  }
  return messages;
}

function convertFunctionTool(tool: LanguageModelV1FunctionTool): WireTool {
  return {
    type: "function",
    function: {
      name: tool.name,
      ...(tool.description ? { description: tool.description } : {}),
      parameters: tool.parameters,
    },
  };
}

function convertToolChoice(
  choice: LanguageModelV1ToolChoice,
): string | { type: "function"; function: { name: string } } {
  switch (choice.type) {
    case "auto":
    case "none":
    case "required":
      return choice.type;
    case "tool":
      return { type: "function", function: { name: choice.toolName } };
  }
}

function jsonResponseFormat(fmt: {
  schema?: unknown;
  name?: string;
  description?: string;
}): Json {
  if (fmt.schema) {
    return {
      type: "json_schema",
      json_schema: {
        name: fmt.name ?? "response",
        ...(fmt.description ? { description: fmt.description } : {}),
        schema: fmt.schema,
      },
    };
  }
  return { type: "json_object" };
}

export interface PreparedRequest {
  body: Json;
  rawPrompt: WireMessage[];
  rawSettings: Json;
  warnings: LanguageModelV1CallWarning[];
}

/**
 * Build the chat completions request body from LanguageModelV1 call options.
 * `temperature` is always 0; a requested non-zero temperature produces a warning.
 */
export function prepareRequest(params: {
  modelId: string;
  options: LanguageModelV1CallOptions;
  stream: boolean;
  extraBody?: Json;
  defaults?: {
    maxTokens?: number;
    stopSequences?: string[];
    seed?: number;
  };
}): PreparedRequest {
  const { modelId, options, stream } = params;
  const warnings: LanguageModelV1CallWarning[] = [];
  const messages = convertPrompt(options.prompt);
  const rawSettings: Json = {};
  const body: Json = { ...(params.extraBody ?? {}) };
  body.model = modelId;
  body.messages = messages;

  const defaults = params.defaults ?? {};
  const maxTokens = options.maxTokens ?? defaults.maxTokens;
  if (maxTokens !== undefined) {
    body.max_tokens = maxTokens;
    rawSettings.max_tokens = maxTokens;
  }
  if (options.topP !== undefined) {
    body.top_p = options.topP;
    rawSettings.top_p = options.topP;
  }
  if (options.frequencyPenalty !== undefined) {
    body.frequency_penalty = options.frequencyPenalty;
    rawSettings.frequency_penalty = options.frequencyPenalty;
  }
  if (options.presencePenalty !== undefined) {
    body.presence_penalty = options.presencePenalty;
    rawSettings.presence_penalty = options.presencePenalty;
  }
  const stop = options.stopSequences ?? defaults.stopSequences;
  if (stop !== undefined && stop.length > 0) {
    body.stop = stop;
    rawSettings.stop = stop;
  }
  const seed = options.seed ?? defaults.seed;
  if (seed !== undefined) {
    body.seed = seed;
    rawSettings.seed = seed;
  }
  if (options.topK !== undefined) {
    warnings.push({
      type: "unsupported-setting",
      setting: "topK",
      details: "Idemcore chat completions does not use topK.",
    });
  }
  if (options.temperature !== undefined && options.temperature !== 0) {
    warnings.push({
      type: "unsupported-setting",
      setting: "temperature",
      details:
        "Idemcore requests are always sent with temperature 0; the requested value was ignored.",
    });
  }

  if (options.responseFormat?.type === "json") {
    body.response_format = jsonResponseFormat(options.responseFormat);
    rawSettings.response_format = body.response_format;
  }

  const mode = options.mode ?? { type: "regular" };
  if (mode.type === "regular") {
    if (mode.tools && mode.tools.length > 0) {
      const wire: WireTool[] = [];
      for (const tool of mode.tools) {
        if (tool.type === "function") wire.push(convertFunctionTool(tool));
        else
          warnings.push({
            type: "unsupported-tool",
            tool,
            details: "Provider-defined tools are not supported.",
          });
      }
      if (wire.length > 0) {
        body.tools = wire;
        rawSettings.tools = wire;
      }
    }
    if (mode.toolChoice) {
      body.tool_choice = convertToolChoice(mode.toolChoice);
      rawSettings.tool_choice = body.tool_choice;
    }
  } else if (mode.type === "object-json") {
    body.response_format = jsonResponseFormat(mode);
    rawSettings.response_format = body.response_format;
  } else if (mode.type === "object-tool") {
    const wireTool = convertFunctionTool(mode.tool);
    body.tools = [wireTool];
    body.tool_choice = {
      type: "function",
      function: { name: mode.tool.name },
    };
    rawSettings.tools = body.tools;
    rawSettings.tool_choice = body.tool_choice;
  }

  body.stream = stream;
  if (stream) {
    body.stream_options = { include_usage: true };
    rawSettings.stream = true;
  }
  body.temperature = 0;
  rawSettings.temperature = 0;

  return { body, rawPrompt: messages, rawSettings, warnings };
}

export function mapFinishReason(reason: unknown): LanguageModelV1FinishReason {
  switch (reason) {
    case "stop":
      return "stop";
    case "length":
      return "length";
    case "content_filter":
      return "content-filter";
    case "tool_calls":
    case "function_call":
      return "tool-calls";
    case "error":
      return "error";
    default:
      return "unknown";
  }
}

export function mapUsage(usage: unknown): {
  promptTokens: number;
  completionTokens: number;
} {
  if (!isRecord(usage)) {
    return { promptTokens: Number.NaN, completionTokens: Number.NaN };
  }
  return {
    promptTokens:
      typeof usage.prompt_tokens === "number"
        ? usage.prompt_tokens
        : Number.NaN,
    completionTokens:
      typeof usage.completion_tokens === "number"
        ? usage.completion_tokens
        : Number.NaN,
  };
}

/** Parse a Server-Sent Events byte stream into JSON objects; stops on `data: [DONE]`. */
export async function* parseSseJsonStream(
  body: ReadableStream<Uint8Array>,
): AsyncGenerator<Json, void, void> {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  const block = (text: string): Json | "DONE" | null => {
    const data: string[] = [];
    for (const line of text.split(/\r?\n/)) {
      if (line.startsWith(":") || line.length === 0) continue;
      if (line.startsWith("data:")) {
        const v = line.slice(5);
        data.push(v.startsWith(" ") ? v.slice(1) : v);
      }
    }
    if (data.length === 0) return null;
    const payload = data.join("\n").trim();
    if (!payload) return null;
    if (payload === "[DONE]") return "DONE";
    let parsed: unknown;
    try {
      parsed = JSON.parse(payload);
    } catch {
      throw new Error("Failed to parse SSE JSON chunk from Idemcore.");
    }
    if (!isRecord(parsed)) {
      throw new Error("Expected a JSON object in the Idemcore SSE chunk.");
    }
    return parsed;
  };

  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const parts = buffer.split(/\r?\n\r?\n/);
      buffer = parts.pop() ?? "";
      for (const part of parts) {
        const ev = block(part);
        if (ev === "DONE") return;
        if (ev) yield ev;
      }
    }
    buffer += decoder.decode();
    if (buffer.trim().length > 0) {
      const ev = block(buffer);
      if (ev && ev !== "DONE") yield ev;
    }
  } finally {
    reader.releaseLock();
  }
}
