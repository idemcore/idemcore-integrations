import type {
  LanguageModelV4,
  LanguageModelV4CallOptions,
  LanguageModelV4Content,
  LanguageModelV4GenerateResult,
  LanguageModelV4StreamPart,
  LanguageModelV4StreamResult,
} from "@ai-sdk/provider";
import { Idemcore, InvalidRequestError, type ChatResult, type ClientOptions } from "@idemcore/sdk";
import { prepareCall, type PreparedCall } from "./convert.js";
import { mapFinishReason, mapUsage } from "./convert.js";
import { IdemcoreProviderError } from "./errors.js";
import { providerMetadata, providerMetadataFromRaw } from "./receipt.js";
import { postChat, sseEvents, type WireToolCall } from "./tools.js";

export type IdemcoreLanguageModelConfig = ClientOptions & {
  /** Default receipt privacy for this model (`hash_only` or `full`). */
  privacy?: "hash_only" | "full";
  /** Injected client (tests). */
  client?: Idemcore;
};

export class IdemcoreLanguageModel implements LanguageModelV4 {
  readonly specificationVersion = "v4" as const;
  readonly provider = "idemcore";
  readonly modelId: string;
  readonly supportedUrls: Record<string, RegExp[]> = {};

  private readonly config: IdemcoreLanguageModelConfig;
  private clientInstance?: Idemcore;

  constructor(modelId: string, config: IdemcoreLanguageModelConfig = {}) {
    this.modelId = modelId;
    this.config = config;
    this.clientInstance = config.client;
  }

  private client(): Idemcore {
    if (!this.clientInstance) {
      this.clientInstance = new Idemcore({
        apiKey: this.config.apiKey,
        baseURL: this.config.baseURL,
        timeout: this.config.timeout,
        maxRetries: this.config.maxRetries,
        headers: this.config.headers,
        fetch: this.config.fetch,
      });
    }
    return this.clientInstance;
  }

  private toolBody(prepared: PreparedCall, stream: boolean): Record<string, unknown> {
    const tc = prepared.toolCall!;
    const o = prepared.options;
    if (o.maxTokens !== undefined && (typeof o.maxTokens !== "number" || !Number.isFinite(o.maxTokens) || Math.floor(o.maxTokens) !== o.maxTokens || o.maxTokens < 1 || o.maxTokens > 2048)) {
      throw new InvalidRequestError("maxTokens must be a whole number from 1 to 2048", { type: "invalid_request_error" });
    }
    const body: Record<string, unknown> = { model: this.modelId, messages: tc.messages };
    if (tc.tools) body.tools = tc.tools;
    if (tc.toolChoice) body.tool_choice = tc.toolChoice;
    if (o.maxTokens !== undefined) body.max_tokens = o.maxTokens;
    if (o.privacy) body.idemcore = { privacy: o.privacy };
    if (stream) {
      body.stream = true;
      body.stream_options = { include_usage: true };
    }
    return body;
  }

  private async generateWithTools(
    prepared: PreparedCall,
    signal?: AbortSignal,
  ): Promise<LanguageModelV4GenerateResult> {
    const res = await postChat(this.config, this.toolBody(prepared, false), signal);
    const d = (await res.json()) as Record<string, any>;
    const meta = providerMetadataFromRaw(d);
    if (!(meta.idemcore as { receiptId?: string }).receiptId) {
      throw new IdemcoreProviderError("Idemcore response did not include a receipt id.");
    }
    const choice = d.choices?.[0] ?? {};
    const message = choice.message ?? {};
    const content: LanguageModelV4Content[] = [];
    if (typeof message.content === "string" && message.content) {
      content.push({ type: "text", text: message.content });
    }
    for (const call of (message.tool_calls ?? []) as WireToolCall[]) {
      content.push({
        type: "tool-call",
        toolCallId: call.id,
        toolName: call.function?.name ?? "",
        input: call.function?.arguments || "{}",
      });
    }
    return {
      content,
      finishReason: mapFinishReason(choice.finish_reason),
      usage: mapUsage(d.usage ?? null),
      providerMetadata: meta,
      request: { body: this.toolBody(prepared, false) },
      response: { id: d.id || undefined, modelId: d.model || undefined, body: d },
      warnings: prepared.warnings,
    };
  }

  private async streamWithTools(
    prepared: PreparedCall,
    includeRaw: boolean,
    signal?: AbortSignal,
  ): Promise<LanguageModelV4StreamResult> {
    const body = this.toolBody(prepared, true);
    const res = await postChat(this.config, body, signal);
    const textId = "idemcore-text";
    const output = new ReadableStream<LanguageModelV4StreamPart>({
      async start(controller) {
        controller.enqueue({ type: "stream-start", warnings: prepared.warnings });
        let textOpen = false;
        let final: Record<string, any> | null = null;
        let usage: Record<string, any> | null = null;
        let meta: { id?: string; model?: string } = {};
        const calls = new Map<number, { id: string; name: string; args: string }>();
        try {
          for await (const ev of sseEvents(res)) {
            if (includeRaw) controller.enqueue({ type: "raw", rawValue: ev });
            const e = ev as Record<string, any>;
            if (e.usage) usage = e.usage;
            if (e.id && !meta.id) {
              meta = { id: e.id, model: e.model };
              controller.enqueue({ type: "response-metadata", id: e.id, modelId: e.model || undefined });
            }
            const c = e.choices?.[0];
            if (!c) continue;
            if (c.finish_reason) final = e;
            const delta = c.delta ?? {};
            if (typeof delta.content === "string" && delta.content) {
              if (!textOpen) {
                controller.enqueue({ type: "text-start", id: textId });
                textOpen = true;
              }
              controller.enqueue({ type: "text-delta", id: textId, delta: delta.content });
            }
            for (const tc of (delta.tool_calls ?? []) as Array<Record<string, any>>) {
              const index = Number(tc.index ?? calls.size);
              let slot = calls.get(index);
              if (!slot) {
                if (textOpen) {
                  controller.enqueue({ type: "text-end", id: textId });
                  textOpen = false;
                }
                slot = { id: tc.id ?? `call_${index}`, name: tc.function?.name ?? "", args: "" };
                calls.set(index, slot);
                controller.enqueue({ type: "tool-input-start", id: slot.id, toolName: slot.name });
              } else if (tc.function?.name) {
                slot.name += tc.function.name;
              }
              const argDelta = tc.function?.arguments ?? "";
              if (argDelta) {
                slot.args += argDelta;
                controller.enqueue({ type: "tool-input-delta", id: slot.id, delta: argDelta });
              }
            }
          }
          if (!final) {
            throw new IdemcoreProviderError("Idemcore stream ended without a signed receipt.", { type: "server_error" });
          }
          if (textOpen) controller.enqueue({ type: "text-end", id: textId });
          for (const slot of [...calls.entries()].sort((a, b) => a[0] - b[0]).map((x) => x[1])) {
            controller.enqueue({ type: "tool-input-end", id: slot.id });
            controller.enqueue({
              type: "tool-call",
              toolCallId: slot.id,
              toolName: slot.name,
              input: slot.args || "{}",
            });
          }
          const f = final as Record<string, any>;
          const merged = { ...meta, ...f, usage: f.usage ?? usage };
          controller.enqueue({
            type: "finish",
            finishReason: mapFinishReason(f.choices?.[0]?.finish_reason),
            usage: mapUsage(merged.usage ?? null),
            providerMetadata: providerMetadataFromRaw(merged),
          });
          controller.close();
        } catch (error) {
          controller.enqueue({ type: "error", error });
          controller.close();
        }
      },
    });
    return { stream: output, request: { body } };
  }

  async doGenerate(options: LanguageModelV4CallOptions): Promise<LanguageModelV4GenerateResult> {
    const prepared = prepareCall(options, {
      model: this.modelId,
      privacy: this.config.privacy,
    });
    if (prepared.toolCall) {
      return this.generateWithTools(prepared, options.abortSignal);
    }
    const result = await this.client().chat(prepared.messages, prepared.options);
    return toGenerateResult(result, prepared.warnings);
  }

  async doStream(options: LanguageModelV4CallOptions): Promise<LanguageModelV4StreamResult> {
    const prepared = prepareCall(options, {
      model: this.modelId,
      privacy: this.config.privacy,
    });
    const includeRaw = options.includeRawChunks === true;
    if (prepared.toolCall) {
      return this.streamWithTools(prepared, includeRaw, options.abortSignal);
    }
    const stream = this.client().chatStream(prepared.messages, prepared.options);
    const textId = "idemcore-text";

    const output = new ReadableStream<LanguageModelV4StreamPart>({
      async start(controller) {
        controller.enqueue({ type: "stream-start", warnings: prepared.warnings });
        let started = false;
        try {
          for await (const chunk of stream) {
            if (includeRaw) {
              controller.enqueue({ type: "raw", rawValue: chunk.raw });
            }
            if (!chunk.delta) {
              continue;
            }
            if (!started) {
              controller.enqueue({ type: "text-start", id: textId });
              started = true;
            }
            controller.enqueue({ type: "text-delta", id: textId, delta: chunk.delta });
          }
          const result = await stream.finalResult();
          if (started) {
            controller.enqueue({ type: "text-end", id: textId });
          } else {
            controller.enqueue({ type: "text-start", id: textId });
            controller.enqueue({ type: "text-end", id: textId });
          }
          controller.enqueue({
            type: "response-metadata",
            id: result.id || undefined,
            modelId: result.model || undefined,
          });
          controller.enqueue({
            type: "finish",
            finishReason: mapFinishReason(result.finishReason),
            usage: mapUsage(result.usage),
            providerMetadata: providerMetadata(result),
          });
          controller.close();
        } catch (error) {
          controller.enqueue({ type: "error", error });
          controller.close();
        }
      },
      cancel() {
        // The SDK stream is consumed in start(); abort is passed via ChatOptions.signal.
      },
    });

    return { stream: output };
  }
}

export function toGenerateResult(
  result: ChatResult,
  warnings: LanguageModelV4GenerateResult["warnings"] = [],
): LanguageModelV4GenerateResult {
  if (!result.receiptId) {
    throw new IdemcoreProviderError("Idemcore response did not include a receipt id.");
  }
  return {
    content: [{ type: "text", text: result.text }],
    finishReason: mapFinishReason(result.finishReason),
    usage: mapUsage(result.usage),
    providerMetadata: providerMetadata(result),
    response: {
      id: result.id || undefined,
      modelId: result.model || undefined,
    },
    warnings,
  };
}
