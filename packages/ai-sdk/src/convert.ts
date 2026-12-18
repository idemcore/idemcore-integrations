import {
  InvalidPromptError,
  type LanguageModelV1CallOptions,
  type LanguageModelV1CallWarning,
  type LanguageModelV1FinishReason,
  type LanguageModelV1FunctionTool,
  type LanguageModelV1Prompt,
  type LanguageModelV1ToolChoice,
} from "@ai-sdk/provider";
import type { IdemcorePrivacy } from "./types.js";

export interface WireToolCall {
  id: string;
  type: "function";
  function: {
    name: string;
    arguments: string;
  };
}

export type WireMessage =
  | { role: "system"; content: string }
  | { role: "user"; content: string }
  | { role: "assistant"; content: string | null; tool_calls?: WireToolCall[] }
  | { role: "tool"; tool_call_id: string; content: string };

export interface WireTool {
  type: "function";
  function: {
    name: string;
    description?: string;
    parameters: unknown;
  };
}

export type WireToolChoice =
  | "auto"
  | "none"
  | "required"
  | { type: "function"; function: { name: string } };

export interface PreparedRequest {
  body: Record<string, unknown>;
  rawPrompt: WireMessage[];
  rawSettings: Record<string, unknown>;
  warnings: LanguageModelV1CallWarning[];
}

export function convertPrompt(prompt: LanguageModelV1Prompt): WireMessage[] {
  const messages: WireMessage[] = [];

  for (const message of prompt) {
    if (message.role === "system") {
      messages.push({ role: "system", content: message.content });
      continue;
    }

    if (message.role === "user") {
      const textParts: string[] = [];
      for (const part of message.content) {
        if (part.type === "text") {
          textParts.push(part.text);
        } else {
          throw new InvalidPromptError({
            prompt,
            message: `Unsupported user content part type '${part.type}'. Idemcore chat accepts text parts.`,
          });
        }
      }
      messages.push({ role: "user", content: textParts.join("") });
      continue;
    }

    if (message.role === "assistant") {
      const textParts: string[] = [];
      const toolCalls: WireToolCall[] = [];

      for (const part of message.content) {
        if (part.type === "text") {
          textParts.push(part.text);
        } else if (part.type === "tool-call") {
          toolCalls.push({
            id: part.toolCallId,
            type: "function",
            function: {
              name: part.toolName,
              arguments:
                typeof part.args === "string"
                  ? part.args
                  : JSON.stringify(part.args ?? {}),
            },
          });
        }
      }

      const text = textParts.join("");
      if (toolCalls.length > 0) {
        messages.push({
          role: "assistant",
          content: text.length > 0 ? text : null,
          tool_calls: toolCalls,
        });
      } else {
        messages.push({ role: "assistant", content: text });
      }
      continue;
    }

    if (message.role === "tool") {
      for (const part of message.content) {
        const content =
          typeof part.result === "string"
            ? part.result
            : JSON.stringify(part.result ?? null);
        messages.push({
          role: "tool",
          tool_call_id: part.toolCallId,
          content,
        });
      }
      continue;
    }

    throw new InvalidPromptError({
      prompt,
      message: `Unsupported message role '${String((message as { role?: unknown }).role)}'.`,
    });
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

function convertToolChoice(choice: LanguageModelV1ToolChoice): WireToolChoice {
  switch (choice.type) {
    case "auto":
      return "auto";
    case "none":
      return "none";
    case "required":
      return "required";
    case "tool":
      return {
        type: "function",
        function: { name: choice.toolName },
      };
  }
}

export function prepareRequest(params: {
  modelId: string;
  options: LanguageModelV1CallOptions;
  defaultPrivacy?: IdemcorePrivacy;
  stream: boolean;
}): PreparedRequest {
  const { modelId, options, defaultPrivacy, stream } = params;
  const warnings: LanguageModelV1CallWarning[] = [];
  const messages = convertPrompt(options.prompt);

  const rawSettings: Record<string, unknown> = {};
  const body: Record<string, unknown> = {
    model: modelId,
    messages,
  };

  if (options.maxTokens !== undefined) {
    body.max_tokens = options.maxTokens;
    rawSettings.max_tokens = options.maxTokens;
  }
  if (options.temperature !== undefined) {
    body.temperature = options.temperature;
    rawSettings.temperature = options.temperature;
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
  if (options.stopSequences !== undefined && options.stopSequences.length > 0) {
    body.stop = options.stopSequences;
    rawSettings.stop = options.stopSequences;
  }
  if (options.seed !== undefined) {
    body.seed = options.seed;
    rawSettings.seed = options.seed;
  }
  if (options.topK !== undefined) {
    warnings.push({
      type: "unsupported-setting",
      setting: "topK",
      details: "Idemcore chat completions does not use topK.",
    });
  }

  if (options.responseFormat?.type === "json") {
    if (options.responseFormat.schema) {
      body.response_format = {
        type: "json_schema",
        json_schema: {
          name: options.responseFormat.name ?? "response",
          ...(options.responseFormat.description
            ? { description: options.responseFormat.description }
            : {}),
          schema: options.responseFormat.schema,
        },
      };
    } else {
      body.response_format = { type: "json_object" };
    }
    rawSettings.response_format = body.response_format;
  }

  if (options.mode.type === "regular") {
    if (options.mode.tools && options.mode.tools.length > 0) {
      const wireTools: WireTool[] = [];
      for (const tool of options.mode.tools) {
        if (tool.type === "function") {
          wireTools.push(convertFunctionTool(tool));
        } else {
          warnings.push({
            type: "unsupported-tool",
            tool,
            details: "Provider-defined tools are not supported.",
          });
        }
      }
      if (wireTools.length > 0) {
        body.tools = wireTools;
        rawSettings.tools = wireTools;
      }
    }
    if (options.mode.toolChoice) {
      body.tool_choice = convertToolChoice(options.mode.toolChoice);
      rawSettings.tool_choice = body.tool_choice;
    }
  } else if (options.mode.type === "object-json") {
    body.response_format = options.mode.schema
      ? {
          type: "json_schema",
          json_schema: {
            name: options.mode.name ?? "response",
            ...(options.mode.description ? { description: options.mode.description } : {}),
            schema: options.mode.schema,
          },
        }
      : { type: "json_object" };
    rawSettings.response_format = body.response_format;
  } else if (options.mode.type === "object-tool") {
    const wireTool = convertFunctionTool(options.mode.tool);
    body.tools = [wireTool];
    body.tool_choice = {
      type: "function",
      function: { name: options.mode.tool.name },
    };
    rawSettings.tools = body.tools;
    rawSettings.tool_choice = body.tool_choice;
  }

  const metaPrivacy = options.providerMetadata?.idemcore?.privacy;
  const privacy =
    metaPrivacy === "hash_only" || metaPrivacy === "full"
      ? metaPrivacy
      : defaultPrivacy;

  if (privacy) {
    body.idemcore = { privacy };
    rawSettings.idemcore = { privacy };
  }

  if (stream) {
    body.stream = true;
    body.stream_options = { include_usage: true };
    rawSettings.stream = true;
  }

  return {
    body,
    rawPrompt: messages,
    rawSettings,
    warnings,
  };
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
  if (typeof usage !== "object" || usage === null) {
    return { promptTokens: Number.NaN, completionTokens: Number.NaN };
  }
  const record = usage as Record<string, unknown>;
  const promptTokens =
    typeof record.prompt_tokens === "number" ? record.prompt_tokens : Number.NaN;
  const completionTokens =
    typeof record.completion_tokens === "number" ? record.completion_tokens : Number.NaN;
  return { promptTokens, completionTokens };
}
