import type {
  LanguageModelV4CallOptions,
  LanguageModelV4FinishReason,
  LanguageModelV4Prompt,
  LanguageModelV4ToolResultOutput,
  LanguageModelV4Usage,
  SharedV4Warning,
} from "@ai-sdk/provider";
import type { ChatOptions, Message } from "@idemcore/sdk";
import { IdemcoreProviderError } from "./errors.js";
import type { WireMessage, WireTool, WireToolCall, WireToolChoice } from "./tools.js";

export type PreparedCall = {
  messages: Message[];
  options: ChatOptions;
  warnings: SharedV4Warning[];
  /** Set when the call has to go through the tool-calling transport. */
  toolCall?: {
    messages: WireMessage[];
    tools?: WireTool[];
    toolChoice?: WireToolChoice;
  };
};

function textFromParts(
  parts: Array<{ type?: string; text?: string }>,
  role: string,
): string {
  const texts: string[] = [];
  for (const part of parts) {
    if (part.type === "text" && typeof part.text === "string") {
      texts.push(part.text);
      continue;
    }
    if (part.type === "file") {
      throw new IdemcoreProviderError(
        "Idemcore chat accepts text messages only; file or image parts are not supported.",
      );
    }
    if (part.type === "tool-call" || part.type === "tool-result") {
      // Sent separately as tool_calls / tool messages, see convertPromptWithTools.
      continue;
    }
    if (part.type === "reasoning") {
      // Reasoning parts are not sent to the text-only API.
      continue;
    }
    throw new IdemcoreProviderError(
      `Unsupported ${role} content part type: ${String(part.type)}.`,
    );
  }
  return texts.join("");
}

function toolResultText(output: LanguageModelV4ToolResultOutput): string {
  switch (output.type) {
    case "text":
    case "error-text":
      return output.value;
    case "json":
    case "error-json":
      return JSON.stringify(output.value);
    case "execution-denied":
      return JSON.stringify({ error: "execution denied", reason: output.reason ?? null });
    case "content": {
      const texts: string[] = [];
      for (const item of output.value) {
        if (item.type === "text") texts.push(item.text);
        else {
          throw new IdemcoreProviderError(
            "Idemcore chat accepts text tool results only; file or image results are not supported.",
          );
        }
      }
      return texts.join("");
    }
    default:
      throw new IdemcoreProviderError(
        `Unsupported tool result output type: ${String((output as { type?: string }).type)}.`,
      );
  }
}

/** True when the prompt carries tool calls or tool results. */
export function promptUsesTools(prompt: LanguageModelV4Prompt): boolean {
  return prompt.some(
    (m) =>
      m.role === "tool" ||
      (m.role === "assistant" &&
        m.content.some((p) => p.type === "tool-call" || p.type === "tool-result")),
  );
}

/** Convert a prompt to OpenAI-format messages, keeping tool calls and tool results. */
export function convertPromptWithTools(prompt: LanguageModelV4Prompt): WireMessage[] {
  const messages: WireMessage[] = [];
  for (const msg of prompt) {
    if (msg.role === "system") {
      messages.push({ role: "system", content: msg.content });
      continue;
    }
    if (msg.role === "user") {
      messages.push({ role: "user", content: textFromParts(msg.content, "user") });
      continue;
    }
    if (msg.role === "assistant") {
      const text = textFromParts(msg.content, "assistant");
      const calls: WireToolCall[] = [];
      const results: WireMessage[] = [];
      for (const part of msg.content) {
        if (part.type === "tool-call") {
          if (part.providerExecuted) continue;
          calls.push({
            id: part.toolCallId,
            type: "function",
            function: {
              name: part.toolName,
              arguments: typeof part.input === "string" ? part.input : JSON.stringify(part.input ?? {}),
            },
          });
        } else if (part.type === "tool-result") {
          results.push({ role: "tool", tool_call_id: part.toolCallId, content: toolResultText(part.output) });
        }
      }
      if (calls.length > 0) {
        messages.push({ role: "assistant", content: text || null, tool_calls: calls });
      } else {
        messages.push({ role: "assistant", content: text });
      }
      messages.push(...results);
      continue;
    }
    if (msg.role === "tool") {
      for (const part of msg.content) {
        if (part.type === "tool-result") {
          messages.push({ role: "tool", tool_call_id: part.toolCallId, content: toolResultText(part.output) });
        }
        // tool-approval-response parts are handled by the ai package and not sent.
      }
      continue;
    }
    throw new IdemcoreProviderError(
      `Unsupported message role: ${(msg as { role: string }).role}.`,
    );
  }
  if (messages.length < 1 || messages.length > 64) {
    throw new IdemcoreProviderError(
      "Idemcore chat requires between 1 and 64 messages.",
    );
  }
  return messages;
}

/** Text-only conversion for calls without tools (sent through @idemcore/sdk). */
export function convertPrompt(prompt: LanguageModelV4Prompt): Message[] {
  if (promptUsesTools(prompt)) {
    throw new IdemcoreProviderError(
      "This prompt has tool calls or tool results; it is sent with the tool-calling transport.",
    );
  }
  return convertPromptWithTools(prompt) as Message[];
}

export function mapFinishReason(raw: string | null | undefined): LanguageModelV4FinishReason {
  if (raw === "stop") return { unified: "stop", raw: raw };
  if (raw === "length") return { unified: "length", raw: raw };
  if (raw === "tool_calls") return { unified: "tool-calls", raw: raw };
  if (raw === "content_filter" || raw === "content-filter") {
    return { unified: "content-filter", raw: raw };
  }
  if (!raw) return { unified: "other", raw: undefined };
  return { unified: "other", raw };
}

export function mapUsage(
  usage: { prompt_tokens?: number; completion_tokens?: number; total_tokens?: number } | null,
): LanguageModelV4Usage {
  const input = usage?.prompt_tokens;
  const output = usage?.completion_tokens;
  return {
    inputTokens: {
      total: input,
      noCache: undefined,
      cacheRead: undefined,
      cacheWrite: undefined,
    },
    outputTokens: {
      total: output,
      text: output,
      reasoning: undefined,
    },
    raw: usage ? { ...usage } : undefined,
  };
}

export function prepareCall(
  call: LanguageModelV4CallOptions,
  defaults: { model: string; privacy?: "hash_only" | "full" },
): PreparedCall {
  const warnings: SharedV4Warning[] = [];

  if (call.temperature !== undefined && call.temperature !== 0) {
    throw new IdemcoreProviderError(
      "Idemcore uses greedy decoding: temperature is fixed at 0.",
    );
  }
  if (call.topP !== undefined && call.topP !== 1) {
    warnings.push({
      type: "unsupported",
      feature: "topP",
      details: "Idemcore decoding is greedy; topP is ignored.",
    });
  }
  if (call.topK !== undefined) {
    warnings.push({
      type: "unsupported",
      feature: "topK",
      details: "Idemcore decoding is greedy; topK is ignored.",
    });
  }
  if (call.presencePenalty) {
    warnings.push({
      type: "unsupported",
      feature: "presencePenalty",
      details: "Idemcore decoding is greedy; presencePenalty is ignored.",
    });
  }
  if (call.frequencyPenalty) {
    warnings.push({
      type: "unsupported",
      feature: "frequencyPenalty",
      details: "Idemcore decoding is greedy; frequencyPenalty is ignored.",
    });
  }
  if (call.seed !== undefined) {
    warnings.push({
      type: "unsupported",
      feature: "seed",
      details: "The public Idemcore SDK chat API does not accept a seed.",
    });
  }
  if (call.stopSequences && call.stopSequences.length > 0) {
    warnings.push({
      type: "unsupported",
      feature: "stopSequences",
      details:
        "Idemcore does not support stop sequences; they would not be reflected in the signed receipt.",
    });
  }
  if (call.responseFormat?.type === "json") {
    warnings.push({
      type: "unsupported",
      feature: "responseFormat",
      details: "Idemcore chat returns plain text; JSON responseFormat is ignored.",
    });
  }
  if (call.reasoning && call.reasoning !== "provider-default" && call.reasoning !== "none") {
    warnings.push({
      type: "unsupported",
      feature: "reasoning",
      details: "Idemcore chat does not expose a separate reasoning setting.",
    });
  }
  let tools: WireTool[] | undefined;
  for (const tool of call.tools ?? []) {
    if (tool.type !== "function") {
      warnings.push({
        type: "unsupported",
        feature: `provider-defined tool ${(tool as { name?: string }).name ?? ""}`.trim(),
        details: "Idemcore runs function tools only; provider-defined tools are ignored.",
      });
      continue;
    }
    (tools ??= []).push({
      type: "function",
      function: {
        name: tool.name,
        ...(tool.description ? { description: tool.description } : {}),
        parameters: tool.inputSchema,
        ...(tool.strict !== undefined ? { strict: tool.strict } : {}),
      },
    });
  }
  let toolChoice: WireToolChoice | undefined;
  if (call.toolChoice) {
    const tc = call.toolChoice;
    if (tc.type === "tool") {
      if (!tools?.some((t) => t.function.name === tc.toolName)) {
        throw new IdemcoreProviderError(`toolChoice names a tool that was not passed: ${tc.toolName}.`);
      }
      toolChoice = { type: "function", function: { name: tc.toolName } };
    } else if (tools) {
      toolChoice = tc.type;
    } else if (tc.type === "required") {
      throw new IdemcoreProviderError("toolChoice 'required' needs at least one function tool.");
    }
  }

  const provider = (call.providerOptions?.idemcore ?? {}) as {
    privacy?: "hash_only" | "full";
  };
  const privacy = provider.privacy ?? defaults.privacy;
  const options: ChatOptions = { model: defaults.model };
  if (call.maxOutputTokens !== undefined) {
    options.maxTokens = call.maxOutputTokens;
  }
  if (privacy !== undefined) {
    options.privacy = privacy;
  }
  if (call.temperature === 0) {
    options.temperature = 0;
  }
  if (call.abortSignal) {
    options.signal = call.abortSignal;
  }

  if (tools || promptUsesTools(call.prompt)) {
    return {
      messages: [],
      options,
      warnings,
      toolCall: {
        messages: convertPromptWithTools(call.prompt),
        ...(tools ? { tools } : {}),
        ...(toolChoice ? { toolChoice } : {}),
      },
    };
  }
  return { messages: convertPrompt(call.prompt), options, warnings };
}
