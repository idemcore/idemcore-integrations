/**
 * Mastra-compatible LanguageModelV1 backed by Idemcore chat completions.
 *
 * Every request is sent with temperature 0. Signed receipts returned by the API are attached to
 * `providerMetadata.idemcore.idemcore_receipt`, recorded in a {@link ReceiptLedger}, and
 * optionally appended to a JSONL log.
 */
import { appendFile, mkdir } from "node:fs/promises";
import { dirname } from "node:path";

import {
  convertPrompt,
  isRecord,
  mapFinishReason,
  mapUsage,
  parseSseJsonStream,
  prepareRequest,
  type Json,
  type WireMessage,
} from "./convert.js";
import {
  ReceiptLedger,
  extractReceipt,
  type IdemcoreReceipt,
  type IdemcoreReceiptMetadata,
  type ReceiptEntry,
} from "./receipt.js";
import type {
  LanguageModelV1,
  LanguageModelV1CallOptions,
  LanguageModelV1CallWarning,
  LanguageModelV1FinishReason,
  LanguageModelV1FunctionToolCall,
  LanguageModelV1GenerateResult,
  LanguageModelV1ProviderMetadata,
  LanguageModelV1StreamPart,
  LanguageModelV1StreamResult,
} from "./types.js";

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

/** Strip an optional "idemcore/" provider prefix from a model name. */
export function normalizeModelName(name: string): string {
  return name.startsWith("idemcore/") ? name.slice("idemcore/".length) : name;
}

/** Options shared by the provider factory and model factory. */
export interface IdemcoreMastraOptions {
  /** API key. Defaults to IDEMCORE_API_KEY. */
  apiKey?: string;
  /** API base URL. Defaults to IDEMCORE_BASE_URL or https://api.idemcore.net/v1. */
  baseUrl?: string;
  /** Extra headers sent with every request. */
  headers?: Record<string, string>;
  /** Custom fetch implementation (useful for tests). Defaults to global fetch. */
  fetch?: FetchLike;
  /** Optional JSONL file that receives one line per response with the signed receipt. */
  receiptLogPath?: string;
  /** Ledger that records receipts. A new ledger is created when omitted. */
  receiptLedger?: ReceiptLedger;
  /** Default `max_tokens` when a call does not set `maxTokens`. */
  maxTokens?: number;
  /** Default stop sequences when a call does not set `stopSequences`. */
  stopSequences?: string[];
  /** Default seed when a call does not set `seed`. */
  seed?: number;
  /** Extra fields merged into the request body. `temperature` and `stream` are always overridden. */
  extraBody?: Json;
  /** Accepted for compatibility; requests are always sent with temperature 0. */
  temperature?: number;
}

/** Per-model options passed to `provider(modelId, modelOptions)`. */
export interface IdemcoreMastraModelOptions {
  headers?: Record<string, string>;
  maxTokens?: number;
  stopSequences?: string[];
  seed?: number;
  extraBody?: Json;
  /** Accepted for compatibility; requests are always sent with temperature 0. */
  temperature?: number;
}

/** One line written to `receiptLogPath`. */
export interface ReceiptLogLine {
  recordedAt: string;
  provider: string;
  model: string;
  responseId: string | null;
  streamed: boolean;
  receipt: IdemcoreReceipt;
  receiptSha256: string | null;
}

/** `doGenerate` result with the receipt metadata also exposed directly. */
export interface IdemcoreGenerateResult extends LanguageModelV1GenerateResult {
  idemcore_receipt?: IdemcoreReceiptMetadata;
  receiptLogError?: string;
}

/** Raised when the Idemcore API returns a non-2xx status. */
export class IdemcoreApiError extends Error {
  readonly statusCode: number;
  readonly url: string;
  readonly responseBody: string;
  constructor(statusCode: number, url: string, responseBody: string) {
    super(
      "Idemcore API returned HTTP " +
        statusCode +
        (responseBody ? ": " + responseBody.slice(0, 500) : ""),
    );
    this.name = "IdemcoreApiError";
    this.statusCode = statusCode;
    this.url = url;
    this.responseBody = responseBody;
  }
}

export interface ResolvedSettings {
  apiKey: string | undefined;
  baseUrl: string;
  headers: Record<string, string>;
  fetch: FetchLike;
  receiptLogPath: string | undefined;
  ledger: ReceiptLedger;
  maxTokens: number | undefined;
  stopSequences: string[] | undefined;
  seed: number | undefined;
  extraBody: Json;
  logQueue: { current: Promise<void> };
}

function headersToRecord(headers: Headers): Record<string, string> {
  const out: Record<string, string> = {};
  headers.forEach((v, k) => {
    out[k.toLowerCase()] = v;
  });
  return out;
}

function textOfContent(content: unknown): string | undefined {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return undefined;
  return content
    .map((part) => {
      if (typeof part === "string") return part;
      if (isRecord(part) && typeof part.text === "string") return part.text;
      return "";
    })
    .join("");
}

function receiptMetadata(
  receipt: IdemcoreReceipt | null,
  receiptSha256: string | null,
): IdemcoreReceiptMetadata | undefined {
  return receipt ? { receipt, receiptSha256 } : undefined;
}

function providerMetadataFor(
  meta: IdemcoreReceiptMetadata | undefined,
): LanguageModelV1ProviderMetadata | undefined {
  if (!meta) return undefined;
  return {
    idemcore: {
      idemcore_receipt: {
        receipt: meta.receipt as never,
        receiptSha256: meta.receiptSha256,
      },
    },
  };
}

/**
 * Mastra-compatible `LanguageModelV1` for Idemcore hosted models.
 */
export class IdemcoreMastraLanguageModel implements LanguageModelV1 {
  readonly specificationVersion = "v1" as const;
  readonly provider = "idemcore";
  readonly modelId: string;
  readonly defaultObjectGenerationMode = "json" as const;
  /** Always 0: Idemcore requests are sent with temperature 0. */
  readonly temperature = 0;
  readonly supportsStructuredOutputs = true;

  private readonly settings: ResolvedSettings;

  constructor(
    modelId: IdemcoreModelId = DEFAULT_IDEMCORE_MODEL,
    settings: ResolvedSettings,
  ) {
    this.modelId = normalizeModelName(modelId || DEFAULT_IDEMCORE_MODEL);
    this.settings = settings;
  }

  get ledger(): ReceiptLedger {
    return this.settings.ledger;
  }

  get lastReceipt(): IdemcoreReceipt | null {
    return this.settings.ledger.lastReceipt;
  }

  get lastReceiptEntry(): ReceiptEntry | null {
    return this.settings.ledger.lastReceiptEntry;
  }

  get receipts(): IdemcoreReceipt[] {
    return this.settings.ledger.receipts;
  }

  get receiptEntries(): ReceiptEntry[] {
    return this.settings.ledger.receiptEntries;
  }

  clearReceipts(): void {
    this.settings.ledger.clearReceipts();
  }

  get receiptLogPath(): string | undefined {
    return this.settings.receiptLogPath;
  }

  /** URL of the chat completions endpoint. */
  get endpoint(): string {
    const base = this.settings.baseUrl;
    return base.endsWith("/chat/completions")
      ? base
      : base + "/chat/completions";
  }

  private buildRequest(
    options: LanguageModelV1CallOptions,
    stream: boolean,
  ): ReturnType<typeof prepareRequest> {
    return prepareRequest({
      modelId: this.modelId,
      options,
      stream,
      extraBody: this.settings.extraBody,
      defaults: {
        maxTokens: this.settings.maxTokens,
        stopSequences: this.settings.stopSequences,
        seed: this.settings.seed,
      },
    });
  }

  private async send(
    options: LanguageModelV1CallOptions,
    bodyString: string,
  ): Promise<Response> {
    const apiKey = this.settings.apiKey;
    if (!apiKey || !apiKey.trim()) {
      throw new Error(
        "Idemcore API key is missing. Pass apiKey in the provider options or set the IDEMCORE_API_KEY environment variable.",
      );
    }
    const headers: Record<string, string> = {
      "content-type": "application/json",
      authorization: "Bearer " + apiKey,
      ...this.settings.headers,
    };
    if (options.headers) {
      for (const [k, v] of Object.entries(options.headers)) {
        if (v !== undefined) headers[k] = v;
      }
    }
    const init: RequestInit = { method: "POST", headers, body: bodyString };
    if (options.abortSignal) init.signal = options.abortSignal;
    return this.settings.fetch(this.endpoint, init);
  }

  private async recordReceipt(
    payload: unknown,
    headers: Record<string, string> | null,
    info: { model: string; responseId: string | null; streamed: boolean },
  ): Promise<{ meta: IdemcoreReceiptMetadata | undefined; logError?: string }> {
    const { receipt, receiptSha256 } = extractReceipt(payload, headers);
    const meta = receiptMetadata(receipt, receiptSha256);
    if (!receipt || !meta) return { meta: undefined };
    this.settings.ledger.record(receipt, {
      receiptSha256: meta.receiptSha256,
      responseId: info.responseId,
      model: info.model,
    });
    const path = this.settings.receiptLogPath;
    if (path) {
      const line: ReceiptLogLine = {
        recordedAt: new Date().toISOString(),
        provider: this.provider,
        model: info.model,
        responseId: info.responseId,
        streamed: info.streamed,
        receipt,
        receiptSha256: meta.receiptSha256,
      };
      const text = JSON.stringify(line) + "\n";
      const q = this.settings.logQueue;
      const job = q.current.then(async () => {
        await mkdir(dirname(path), { recursive: true });
        await appendFile(path, text, "utf8");
      });
      q.current = job.catch(() => undefined);
      try {
        await job;
      } catch (err) {
        return {
          meta,
          logError: err instanceof Error ? err.message : String(err),
        };
      }
    }
    return { meta };
  }

  async doGenerate(
    options: LanguageModelV1CallOptions,
  ): Promise<IdemcoreGenerateResult> {
    const prepared = this.buildRequest(options, false);
    const bodyString = JSON.stringify(prepared.body);
    const response = await this.send(options, bodyString);
    if (!response.ok) {
      let text = "";
      try {
        text = await response.text();
      } catch {
        text = "";
      }
      throw new IdemcoreApiError(response.status, this.endpoint, text);
    }
    const responseHeaders = headersToRecord(response.headers);
    const rawText = await response.text();
    let parsed: unknown;
    try {
      parsed = JSON.parse(rawText);
    } catch {
      throw new Error("Idemcore returned non-JSON response data.");
    }
    if (!isRecord(parsed)) {
      throw new Error("Expected a JSON object from Idemcore chat completions.");
    }

    const choices = Array.isArray(parsed.choices) ? parsed.choices : [];
    const choice = isRecord(choices[0]) ? choices[0] : {};
    const message = isRecord(choice.message) ? choice.message : {};
    const text = textOfContent(message.content);

    const rawCalls = Array.isArray(message.tool_calls) ? message.tool_calls : [];
    const toolCalls: LanguageModelV1FunctionToolCall[] = rawCalls
      .filter(isRecord)
      .map((call, idx) => {
        const fn = isRecord(call.function) ? call.function : {};
        return {
          toolCallType: "function" as const,
          toolCallId: typeof call.id === "string" ? call.id : "call_" + idx,
          toolName: typeof fn.name === "string" ? fn.name : "",
          args:
            typeof fn.arguments === "string"
              ? fn.arguments
              : JSON.stringify(fn.arguments ?? {}),
        };
      });

    const responseId = typeof parsed.id === "string" ? parsed.id : null;
    const responseModel =
      typeof parsed.model === "string" ? parsed.model : this.modelId;
    const { meta, logError } = await this.recordReceipt(
      parsed,
      responseHeaders,
      { model: responseModel, responseId, streamed: false },
    );

    const result: IdemcoreGenerateResult = {
      text,
      toolCalls: toolCalls.length > 0 ? toolCalls : undefined,
      finishReason: mapFinishReason(choice.finish_reason),
      usage: mapUsage(parsed.usage),
      rawCall: {
        rawPrompt: prepared.rawPrompt,
        rawSettings: prepared.rawSettings,
      },
      rawResponse: { headers: responseHeaders, body: parsed },
      request: { body: bodyString },
      response: {
        id: responseId ?? undefined,
        modelId: responseModel,
        timestamp:
          typeof parsed.created === "number"
            ? new Date(parsed.created * 1000)
            : new Date(),
      },
      warnings: prepared.warnings,
      providerMetadata: providerMetadataFor(meta),
    };
    if (meta) result.idemcore_receipt = meta;
    if (logError) result.receiptLogError = logError;
    return result;
  }

  async doStream(
    options: LanguageModelV1CallOptions,
  ): Promise<LanguageModelV1StreamResult> {
    const prepared = this.buildRequest(options, true);
    const bodyString = JSON.stringify(prepared.body);
    const response = await this.send(options, bodyString);
    if (!response.ok) {
      let text = "";
      try {
        text = await response.text();
      } catch {
        text = "";
      }
      throw new IdemcoreApiError(response.status, this.endpoint, text);
    }
    if (!response.body) {
      throw new Error("Idemcore returned an empty stream body.");
    }
    const responseHeaders = headersToRecord(response.headers);
    const responseBody = response.body;
    const defaultModelId = this.modelId;
    const record = this.recordReceipt.bind(this);

    const stream = new ReadableStream<LanguageModelV1StreamPart>({
      async start(controller) {
        let metadataSent = false;
        let finishReason: LanguageModelV1FinishReason = mapFinishReason(undefined);
        let usage = { promptTokens: Number.NaN, completionTokens: Number.NaN };
        let receiptCarrier: Json = {};
        let responseId: string | null = null;
        let responseModel: string = defaultModelId;
        const toolSlots = new Map<
          number,
          { id: string; name: string; args: string }
        >();

        try {
          for await (const chunk of parseSseJsonStream(responseBody)) {
            if (typeof chunk.id === "string" && responseId === null)
              responseId = chunk.id;
            if (typeof chunk.model === "string") responseModel = chunk.model;
            if (
              !metadataSent &&
              (typeof chunk.id === "string" || typeof chunk.model === "string")
            ) {
              metadataSent = true;
              controller.enqueue({
                type: "response-metadata",
                id: typeof chunk.id === "string" ? chunk.id : undefined,
                modelId:
                  typeof chunk.model === "string"
                    ? chunk.model
                    : defaultModelId,
                timestamp:
                  typeof chunk.created === "number"
                    ? new Date(chunk.created * 1000)
                    : undefined,
              });
            }
            if (chunk.usage !== undefined && chunk.usage !== null) {
              usage = mapUsage(chunk.usage);
            }
            const found = extractReceipt(chunk, null).receipt;
            if (found) receiptCarrier = { ...receiptCarrier, ...chunk };

            const choices = Array.isArray(chunk.choices) ? chunk.choices : [];
            const choice = isRecord(choices[0]) ? choices[0] : null;
            if (!choice) continue;
            if (
              choice.finish_reason !== undefined &&
              choice.finish_reason !== null
            ) {
              finishReason = mapFinishReason(choice.finish_reason);
            }
            const delta = isRecord(choice.delta) ? choice.delta : null;
            if (!delta) continue;

            if (typeof delta.content === "string" && delta.content.length > 0) {
              controller.enqueue({ type: "text-delta", textDelta: delta.content });
            }

            if (Array.isArray(delta.tool_calls)) {
              for (const raw of delta.tool_calls) {
                if (!isRecord(raw)) continue;
                const index =
                  typeof raw.index === "number" ? raw.index : toolSlots.size;
                const fn = isRecord(raw.function) ? raw.function : {};
                const namePart = typeof fn.name === "string" ? fn.name : "";
                const argsPart =
                  typeof fn.arguments === "string" ? fn.arguments : "";
                let slot = toolSlots.get(index);
                if (!slot) {
                  slot = {
                    id: typeof raw.id === "string" ? raw.id : "call_" + index,
                    name: namePart,
                    args: "",
                  };
                  toolSlots.set(index, slot);
                } else {
                  if (typeof raw.id === "string" && slot.id.startsWith("call_"))
                    slot.id = raw.id;
                  if (namePart) slot.name += namePart;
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

          const sorted = [...toolSlots.entries()]
            .sort((a, b) => a[0] - b[0])
            .map((e) => e[1]);
          for (const slot of sorted) {
            controller.enqueue({
              type: "tool-call",
              toolCallType: "function",
              toolCallId: slot.id,
              toolName: slot.name,
              args: slot.args || "{}",
            });
          }

          const { meta } = await record(receiptCarrier, responseHeaders, {
            model: responseModel,
            responseId,
            streamed: true,
          });
          controller.enqueue({
            type: "finish",
            finishReason,
            usage,
            providerMetadata: providerMetadataFor(meta),
          });
          controller.close();
        } catch (error) {
          controller.enqueue({ type: "error", error });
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
      rawResponse: { headers: responseHeaders },
      request: { body: bodyString },
      warnings: prepared.warnings,
    };
  }
}

export type { WireMessage, LanguageModelV1CallWarning };
export { convertPrompt };
