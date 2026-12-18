/**
 * Structural TypeScript definitions compatible with the Vercel AI SDK `LanguageModelV1`
 * contract used by Mastra agents and workflows. Declared locally so the package has no
 * runtime or peer dependency on `@ai-sdk/provider`.
 */

export type JSONValue =
  | null
  | string
  | number
  | boolean
  | JSONValue[]
  | { [key: string]: JSONValue };

export type JSONObject = { [key: string]: JSONValue };

export type LanguageModelV1FinishReason =
  | "stop"
  | "length"
  | "content-filter"
  | "tool-calls"
  | "error"
  | "other"
  | "unknown";

export interface LanguageModelV1FunctionTool {
  type: "function";
  name: string;
  description?: string;
  parameters: unknown;
}

export interface LanguageModelV1ProviderDefinedTool {
  type: "provider-defined";
  id: string;
  name: string;
  args: Record<string, unknown>;
}

export type LanguageModelV1Tool =
  | LanguageModelV1FunctionTool
  | LanguageModelV1ProviderDefinedTool;

export type LanguageModelV1ToolChoice =
  | { type: "auto" }
  | { type: "none" }
  | { type: "required" }
  | { type: "tool"; toolName: string };

export type LanguageModelV1CallMode =
  | {
      type: "regular";
      tools?: Array<LanguageModelV1Tool>;
      toolChoice?: LanguageModelV1ToolChoice;
    }
  | {
      type: "object-json";
      schema?: unknown;
      name?: string;
      description?: string;
    }
  | {
      type: "object-tool";
      tool: LanguageModelV1FunctionTool;
    };

export interface LanguageModelV1TextPart {
  type: "text";
  text: string;
  providerMetadata?: Record<string, unknown>;
}

export interface LanguageModelV1ImagePart {
  type: "image";
  image: unknown;
  mimeType?: string;
  providerMetadata?: Record<string, unknown>;
}

export interface LanguageModelV1FilePart {
  type: "file";
  data: unknown;
  filename?: string;
  mimeType: string;
  providerMetadata?: Record<string, unknown>;
}

export interface LanguageModelV1ToolCallPart {
  type: "tool-call";
  toolCallId: string;
  toolName: string;
  args: unknown;
  providerMetadata?: Record<string, unknown>;
}

export interface LanguageModelV1ToolResultPart {
  type: "tool-result";
  toolCallId: string;
  toolName: string;
  result: unknown;
  content?: Array<unknown>;
  isError?: boolean;
  providerMetadata?: Record<string, unknown>;
}

export type LanguageModelV1Prompt = Array<
  | { role: "system"; content: string; providerMetadata?: Record<string, unknown> }
  | {
      role: "user";
      content: Array<LanguageModelV1TextPart | LanguageModelV1ImagePart | LanguageModelV1FilePart>;
      providerMetadata?: Record<string, unknown>;
    }
  | {
      role: "assistant";
      content: Array<LanguageModelV1TextPart | LanguageModelV1FilePart | LanguageModelV1ToolCallPart>;
      providerMetadata?: Record<string, unknown>;
    }
  | {
      role: "tool";
      content: Array<LanguageModelV1ToolResultPart>;
      providerMetadata?: Record<string, unknown>;
    }
>;

export interface LanguageModelV1CallOptions {
  mode: LanguageModelV1CallMode;
  prompt: LanguageModelV1Prompt;
  maxTokens?: number;
  temperature?: number;
  stopSequences?: string[];
  topP?: number;
  topK?: number;
  presencePenalty?: number;
  frequencyPenalty?: number;
  responseFormat?:
    | { type: "text" }
    | { type: "json"; schema?: unknown; name?: string; description?: string };
  seed?: number;
  providerMetadata?: Record<string, Record<string, unknown>>;
  abortSignal?: AbortSignal;
  headers?: Record<string, string | undefined>;
  [key: string]: unknown;
}

export type LanguageModelV1CallWarning =
  | { type: "unsupported-setting"; setting: string; details?: string }
  | { type: "unsupported-tool"; tool: LanguageModelV1Tool; details?: string }
  | { type: "other"; message: string };

export interface LanguageModelV1FunctionToolCall {
  toolCallType: "function";
  toolCallId: string;
  toolName: string;
  args: string;
}

export type LanguageModelV1ProviderMetadata = Record<string, Record<string, JSONValue>>;

export interface LanguageModelV1LogProbs {
  // Placeholder for the optional logprobs field of the LanguageModelV1 contract.
  [key: string]: unknown;
}

export interface LanguageModelV1GenerateResult {
  text?: string;
  toolCalls?: Array<LanguageModelV1FunctionToolCall>;
  finishReason: LanguageModelV1FinishReason;
  usage: { promptTokens: number; completionTokens: number };
  rawCall: { rawPrompt: unknown; rawSettings: Record<string, unknown> };
  rawResponse?: { headers?: Record<string, string>; body?: unknown };
  request?: { body?: string };
  response?: { id?: string; timestamp?: Date; modelId?: string };
  warnings?: Array<LanguageModelV1CallWarning>;
  providerMetadata?: LanguageModelV1ProviderMetadata;
  logprobs?: unknown;
}

export type LanguageModelV1StreamPart =
  | { type: "text-delta"; textDelta: string }
  | {
      type: "tool-call-delta";
      toolCallType: "function";
      toolCallId: string;
      toolName: string;
      argsTextDelta: string;
    }
  | LanguageModelV1FunctionToolCall & { type: "tool-call" }
  | {
      type: "response-metadata";
      id?: string;
      timestamp?: Date;
      modelId?: string;
    }
  | {
      type: "finish";
      finishReason: LanguageModelV1FinishReason;
      usage: { promptTokens: number; completionTokens: number };
      providerMetadata?: LanguageModelV1ProviderMetadata;
      logprobs?: unknown;
    }
  | { type: "error"; error: unknown };

export interface LanguageModelV1StreamResult {
  stream: ReadableStream<LanguageModelV1StreamPart>;
  rawCall: { rawPrompt: unknown; rawSettings: Record<string, unknown> };
  rawResponse?: { headers?: Record<string, string> };
  request?: { body?: string };
  warnings?: Array<LanguageModelV1CallWarning>;
}

/** `LanguageModelV1` contract (structural). */
export interface LanguageModelV1 {
  readonly specificationVersion: "v1";
  readonly provider: string;
  readonly modelId: string;
  readonly defaultObjectGenerationMode:
    | "json"
    | "tool"
    | "grammar"
    | undefined;
  doGenerate(options: LanguageModelV1CallOptions): PromiseLike<LanguageModelV1GenerateResult>;
  doStream(options: LanguageModelV1CallOptions): PromiseLike<LanguageModelV1StreamResult>;
}
