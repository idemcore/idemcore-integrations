import { ReceiptLedger, type IdemcoreReceipt, type ReceiptEntry } from "./receipt.js";
import {
  DEFAULT_IDEMCORE_BASE_URL,
  DEFAULT_IDEMCORE_MODEL,
  IdemcoreMastraLanguageModel,
  normalizeModelName,
  type IdemcoreMastraModelOptions,
  type IdemcoreMastraOptions,
  type IdemcoreModelId,
  type ResolvedSettings,
} from "./model.js";
import { isRecord } from "./convert.js";

/** Callable Mastra-compatible provider returned by {@link createIdemcoreMastraProvider}. */
export interface IdemcoreMastraProvider {
  (modelId?: IdemcoreModelId, modelOptions?: IdemcoreMastraModelOptions): IdemcoreMastraLanguageModel;
  languageModel(
    modelId?: IdemcoreModelId,
    modelOptions?: IdemcoreMastraModelOptions,
  ): IdemcoreMastraLanguageModel;
  chat(
    modelId?: IdemcoreModelId,
    modelOptions?: IdemcoreMastraModelOptions,
  ): IdemcoreMastraLanguageModel;
  readonly specificationVersion: "v1";
  readonly ledger: ReceiptLedger;
  readonly lastReceipt: IdemcoreReceipt | null;
  readonly lastReceiptEntry: ReceiptEntry | null;
  readonly receipts: IdemcoreReceipt[];
  readonly receiptEntries: ReceiptEntry[];
  clearReceipts(): void;
}

function resolveSettings(
  options: IdemcoreMastraOptions,
  ledger: ReceiptLedger,
  logQueue: { current: Promise<void> },
  modelOptions: IdemcoreMastraModelOptions = {},
): ResolvedSettings {
  return {
    apiKey: options.apiKey ?? process.env.IDEMCORE_API_KEY,
    baseUrl: (
      options.baseUrl ??
      process.env.IDEMCORE_BASE_URL ??
      DEFAULT_IDEMCORE_BASE_URL
    ).replace(/\/+$/, ""),
    headers: { ...(options.headers ?? {}), ...(modelOptions.headers ?? {}) },
    fetch: options.fetch ?? ((input, init) => fetch(input, init)),
    receiptLogPath: options.receiptLogPath,
    ledger,
    maxTokens: modelOptions.maxTokens ?? options.maxTokens,
    stopSequences: modelOptions.stopSequences ?? options.stopSequences,
    seed: modelOptions.seed ?? options.seed,
    extraBody: {
      ...(isRecord(options.extraBody) ? options.extraBody : {}),
      ...(isRecord(modelOptions.extraBody) ? modelOptions.extraBody : {}),
    },
    logQueue,
  };
}

/**
 * Create a Mastra-compatible Idemcore provider.
 *
 * ```ts
 * const idemcore = createIdemcoreMastraProvider();
 * const agent = new Agent({ name: "assistant", instructions: "Be brief.", model: idemcore("qwen3-30b-a3b-fp8") });
 * ```
 *
 * Models created by one provider share its {@link ReceiptLedger}.
 */
export function createIdemcoreMastraProvider(
  options: IdemcoreMastraOptions = {},
): IdemcoreMastraProvider {
  const ledger = options.receiptLedger ?? new ReceiptLedger();
  const logQueue = { current: Promise.resolve() };
  const create = (
    modelId?: IdemcoreModelId,
    modelOptions?: IdemcoreMastraModelOptions,
  ): IdemcoreMastraLanguageModel =>
    new IdemcoreMastraLanguageModel(
      modelId ?? DEFAULT_IDEMCORE_MODEL,
      resolveSettings(options, ledger, logQueue, modelOptions),
    );

  const provider = Object.assign(
    function idemcoreProvider(
      modelId?: IdemcoreModelId,
      modelOptions?: IdemcoreMastraModelOptions,
    ): IdemcoreMastraLanguageModel {
      return create(modelId, modelOptions);
    },
    {
      languageModel: create,
      chat: create,
      specificationVersion: "v1" as const,
      clearReceipts: () => ledger.clearReceipts(),
    },
    {},
  );
  Object.defineProperties(provider, {
    ledger: { get: () => ledger, enumerable: true },
    lastReceipt: { get: () => ledger.lastReceipt, enumerable: true },
    lastReceiptEntry: { get: () => ledger.lastReceiptEntry, enumerable: true },
    receipts: { get: () => ledger.receipts, enumerable: true },
    receiptEntries: { get: () => ledger.receiptEntries, enumerable: true },
  });
  return provider as unknown as IdemcoreMastraProvider;
}

/**
 * Convenience factory returning a Mastra-compatible Idemcore model.
 *
 * ```ts
 * const agent = new Agent({ name: "assistant", instructions: "Be brief.", model: idemcoreModel("qwen3-30b-a3b-fp8") });
 * ```
 */
export function idemcoreModel(
  modelId: IdemcoreModelId = DEFAULT_IDEMCORE_MODEL,
  options: IdemcoreMastraOptions & IdemcoreMastraModelOptions = {},
): IdemcoreMastraLanguageModel {
  const ledger = options.receiptLedger ?? new ReceiptLedger();
  return new IdemcoreMastraLanguageModel(
    modelId,
    resolveSettings(options, ledger, { current: Promise.resolve() }, options),
  );
}

export { normalizeModelName };
