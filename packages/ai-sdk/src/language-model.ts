import {
  EmptyResponseBodyError,
  InvalidResponseDataError,
  LoadAPIKeyError,
  type LanguageModelV1,
  type LanguageModelV1CallOptions,
  type LanguageModelV1FunctionToolCall,
  type LanguageModelV1StreamPart,
} from "@ai-sdk/provider";
import { mapFinishReason, mapUsage, prepareRequest } from "./convert.js";
import { createApiCallError, headersToRecord } from "./errors.js";
import { buildProviderMetadata, extractReceiptFromPayload } from "./receipt.js";
import { parseSseJsonStream } from "./sse.js";
import type { IdemcoreModelId, IdemcoreProviderSettings } from "./types.js";

export const DEFAULT_IDEMCORE_BASE_URL = "https://api.idemcore.net/v1";

function resolveApiKey(explicit?: string): string {
  const key = explicit ?? process.env.IDEMCORE_API_KEY;
  if (!key || key.trim().length === 0) {
    throw new LoadAPIKeyError({
      message:
        "Idemcore API key is missing. Pass `apiKey` to `createIdemcore({ apiKey })` or set the `IDEMCORE_API_KEY` environment variable.",
    });
  }
  return key;
}

function buildCompletionsUrl(baseURL?: string): string {
  const trimmed = (baseURL ?? DEFAULT_IDEMCORE_BASE_URL).replace(/\/+$/, "");
  return `${trimmed}/chat/completions`;
}

function mergeHeaders(
  apiKey: string,
  providerHeaders?: Record<string, string>,
  callHeaders?: Record<string, string | undefined>,
): Record<string, string> {
  const merged: Record<string, string> = {
    "content-type": "application/json",
    authorization: `Bearer ${apiKey}`,
    ...(providerHeaders ?? {}),
  };
  if (callHeaders) {
    for (const [k, v] of Object.entries(callHeaders)) {
      if (v !== undefined) {
        merged[k] = v;
      }
    }
  }
  return merged;
}

interface RawChoiceMessage {
  content?: string | null;
  tool_calls?: Array<{
    id?: string;
    type?: string;
    function?: {
      name?: string;
      arguments?: string;
    };
  }>;
}

interface RawCompletionResponse {
  id?: string;
  model?: string;
  created?: number;
  choices?: Array<{
    message?: RawChoiceMessage;
    finish_reason?: string | null;
  }>;
  usage?: {
    prompt_tokens?: number;
    completion_tokens?: number;
  };
  [key: string]: unknown;
}

/**
 * Vercel AI SDK `LanguageModelV1` implementation backed by Idemcore's
 * OpenAI-compatible `/v1/chat/completions` endpoint.
 */
export class IdemcoreLanguageModel implements LanguageModelV1 {
  readonly specificationVersion = "v1" as const;
  readonly provider = "idemcore";
  readonly modelId: IdemcoreModelId;
  readonly defaultObjectGenerationMode = "json" as const;

  private readonly settings: IdemcoreProviderSettings;

  constructor(modelId: IdemcoreModelId, settings: IdemcoreProviderSettings = {}) {
    this.modelId = modelId;
    this.settings = settings;
  }

  async doGenerate(
    options: LanguageModelV1CallOptions,
  ): Promise<Awaited<ReturnType<LanguageModelV1["doGenerate"]>>> {
    const apiKey = resolveApiKey(this.settings.apiKey);
    const url = buildCompletionsUrl(this.settings.baseURL);
    const prepared = prepareRequest({
      modelId: this.modelId,
      options,
      defaultPrivacy: this.settings.privacy,
      stream: false,
    });
    const bodyString = JSON.stringify(prepared.body);
    const fetchFn = this.settings.fetch ?? globalThis.fetch;

    const response = await fetchFn(url, {
      method: "POST",
      headers: mergeHeaders(apiKey, this.settings.headers, options.headers),
      body: bodyString,
      signal: options.abortSignal,
    });

    if (!response.ok) {
      throw await createApiCallError({
        url,
        requestBodyValues: prepared.body,
        response,
      });
    }

    const responseHeaders = headersToRecord(response.headers);
    const rawText = await response.text();
    if (!rawText) {
      throw new EmptyResponseBodyError({
        message: "Idemcore returned an empty response body.",
      });
    }

    let parsed: RawCompletionResponse;
    try {
      parsed = JSON.parse(rawText) as RawCompletionResponse;
    } catch {
      throw new InvalidResponseDataError({
        data: rawText,
        message: "Idemcore returned non-JSON response data.",
      });
    }

    if (typeof parsed !== "object" || parsed === null || Array.isArray(parsed)) {
      throw new InvalidResponseDataError({
        data: parsed,
        message: "Expected JSON object from Idemcore chat completions.",
      });
    }

    const choice = parsed.choices?.[0];
    const message = choice?.message;
    const text = typeof message?.content === "string" ? message.content : undefined;

    const toolCalls: LanguageModelV1FunctionToolCall[] | undefined =
      Array.isArray(message?.tool_calls) && message.tool_calls.length > 0
        ? message.tool_calls.map((call, idx) => ({
            toolCallType: "function" as const,
            toolCallId: call.id ?? `call_${idx}`,
            toolName: call.function?.name ?? "",
            args: call.function?.arguments ?? "{}",
          }))
        : undefined;

    const providerMetadata = await buildProviderMetadata(parsed, responseHeaders);

    return {
      text,
      toolCalls,
      finishReason: mapFinishReason(choice?.finish_reason),
      usage: mapUsage(parsed.usage),
      rawCall: {
        rawPrompt: prepared.rawPrompt,
        rawSettings: prepared.rawSettings,
      },
      rawResponse: {
        headers: responseHeaders,
        body: parsed,
      },
      request: {
        body: bodyString,
      },
      response: {
        id: parsed.id,
        modelId: parsed.model ?? this.modelId,
        timestamp:
          typeof parsed.created === "number"
            ? new Date(parsed.created * 1000)
            : new Date(),
      },
      warnings: prepared.warnings,
      providerMetadata,
    };
  }

  async doStream(
    options: LanguageModelV1CallOptions,
  ): Promise<Awaited<ReturnType<LanguageModelV1["doStream"]>>> {
    const apiKey = resolveApiKey(this.settings.apiKey);
    const url = buildCompletionsUrl(this.settings.baseURL);
    const prepared = prepareRequest({
      modelId: this.modelId,
      options,
      defaultPrivacy: this.settings.privacy,
      stream: true,
    });
    const bodyString = JSON.stringify(prepared.body);
    const fetchFn = this.settings.fetch ?? globalThis.fetch;

    const response = await fetchFn(url, {
      method: "POST",
      headers: mergeHeaders(apiKey, this.settings.headers, options.headers),
      body: bodyString,
      signal: options.abortSignal,
    });

    if (!response.ok) {
      throw await createApiCallError({
        url,
        requestBodyValues: prepared.body,
        response,
      });
    }

    if (!response.body) {
      throw new EmptyResponseBodyError({
        message: "Idemcore returned an empty stream body.",
      });
    }

    const responseHeaders = headersToRecord(response.headers);
    const responseBody = response.body;
    const defaultModelId = this.modelId;

    const stream = new ReadableStream<LanguageModelV1StreamPart>({
      async start(controller) {
        let metadataSent = false;
        let finishReason = mapFinishReason(undefined);
        let usage = { promptTokens: Number.NaN, completionTokens: Number.NaN };
        let receiptCarrier: Record<string, unknown> = {};
        const toolCallAccumulator = new Map<
          number,
          { id: string; name: string; args: string }
        >();

        try {
          for await (const chunk of parseSseJsonStream(responseBody)) {
            if (!metadataSent && (typeof chunk.id === "string" || typeof chunk.model === "string")) {
              metadataSent = true;
              controller.enqueue({
                type: "response-metadata",
                id: typeof chunk.id === "string" ? chunk.id : undefined,
                modelId: typeof chunk.model === "string" ? chunk.model : defaultModelId,
                timestamp:
                  typeof chunk.created === "number"
                    ? new Date(chunk.created * 1000)
                    : undefined,
              });
            }

            if (chunk.usage !== undefined && chunk.usage !== null) {
              usage = mapUsage(chunk.usage);
            }

            if (
              extractReceiptFromPayload(chunk) !== null ||
              typeof chunk.receipt_sha256 === "string"
            ) {
              receiptCarrier = { ...receiptCarrier, ...chunk };
            } else {
              if (typeof chunk.id === "string" && !receiptCarrier.id) {
                receiptCarrier.id = chunk.id;
              }
              if (typeof chunk.model === "string" && !receiptCarrier.model) {
                receiptCarrier.model = chunk.model;
              }
            }

            const choices = Array.isArray(chunk.choices)
              ? (chunk.choices as Array<Record<string, unknown>>)
              : [];
            const choice = choices[0];
            if (!choice) continue;

            if (choice.finish_reason !== undefined && choice.finish_reason !== null) {
              finishReason = mapFinishReason(choice.finish_reason);
            }

            const delta =
              typeof choice.delta === "object" && choice.delta !== null
                ? (choice.delta as Record<string, unknown>)
                : null;

            if (!delta) continue;

            if (typeof delta.content === "string" && delta.content.length > 0) {
              controller.enqueue({
                type: "text-delta",
                textDelta: delta.content,
              });
            }

            if (Array.isArray(delta.tool_calls)) {
              for (const rawTc of delta.tool_calls as Array<Record<string, unknown>>) {
                const index =
                  typeof rawTc.index === "number" ? rawTc.index : toolCallAccumulator.size;
                const fn =
                  typeof rawTc.function === "object" && rawTc.function !== null
                    ? (rawTc.function as Record<string, unknown>)
                    : {};
                const namePart = typeof fn.name === "string" ? fn.name : "";
                const argsPart = typeof fn.arguments === "string" ? fn.arguments : "";

                let slot = toolCallAccumulator.get(index);
                if (!slot) {
                  slot = {
                    id: typeof rawTc.id === "string" ? rawTc.id : `call_${index}`,
                    name: namePart,
                    args: "",
                  };
                  toolCallAccumulator.set(index, slot);
                } else if (namePart) {
                  slot.name += namePart;
                }

                if (argsPart) {
                  slot.args += argsPart;
                  controller.enqueue({
                    type: "tool-call-delta",
                    toolCallType: "function",
                    toolCallId: slot.id,
                    toolName: slot.name,
                    argsTextDelta: argsPart,
                  });
                }
              }
            }
          }

          const sortedCalls = [...toolCallAccumulator.entries()]
            .sort((a, b) => a[0] - b[0])
            .map((entry) => entry[1]);

          for (const slot of sortedCalls) {
            controller.enqueue({
              type: "tool-call",
              toolCallType: "function",
              toolCallId: slot.id,
              toolName: slot.name,
              args: slot.args || "{}",
            });
          }

          const providerMetadata = await buildProviderMetadata(
            receiptCarrier,
            responseHeaders,
          );

          controller.enqueue({
            type: "finish",
            finishReason,
            usage,
            providerMetadata,
          });
          controller.close();
        } catch (error) {
          controller.enqueue({
            type: "error",
            error,
          });
          controller.close();
        }
      },
    });

    return {
      stream,
      rawCall: {
        rawPrompt: prepared.rawPrompt,
        rawSettings: prepared.rawSettings,
      },
      rawResponse: {
        headers: responseHeaders,
      },
      request: {
        body: bodyString,
      },
      warnings: prepared.warnings,
    };
  }
}
