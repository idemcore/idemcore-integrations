import { NoSuchModelError, type ProviderV1 } from "@ai-sdk/provider";
import { IdemcoreLanguageModel } from "./language-model.js";
import type { IdemcoreModelId, IdemcoreProviderSettings } from "./types.js";

/**
 * Callable Idemcore provider implementing Vercel AI SDK `ProviderV1`.
 */
export interface IdemcoreProvider extends ProviderV1 {
  (modelId: IdemcoreModelId): IdemcoreLanguageModel;
  languageModel(modelId: IdemcoreModelId): IdemcoreLanguageModel;
  chat(modelId: IdemcoreModelId): IdemcoreLanguageModel;
  textEmbeddingModel(modelId: string): never;
  imageModel(modelId: string): never;
}

function unsupportedModel(
  modelType: "textEmbeddingModel" | "imageModel",
  modelId: string,
): never {
  throw new NoSuchModelError({
    modelId,
    modelType,
    message: `Idemcore does not provide ${modelType} '${modelId}'.`,
  });
}

/**
 * Create an Idemcore provider instance for the Vercel AI SDK (`LanguageModelV1`).
 */
export function createIdemcore(
  settings: IdemcoreProviderSettings = {},
): IdemcoreProvider {
  const createModel = (modelId: IdemcoreModelId): IdemcoreLanguageModel =>
    new IdemcoreLanguageModel(modelId, settings);

  const provider = Object.assign(
    function idemcoreProvider(modelId: IdemcoreModelId): IdemcoreLanguageModel {
      return createModel(modelId);
    },
    {
      languageModel: createModel,
      chat: createModel,
      textEmbeddingModel: (modelId: string) =>
        unsupportedModel("textEmbeddingModel", modelId),
      imageModel: (modelId: string) => unsupportedModel("imageModel", modelId),
    },
  );

  return provider;
}

/**
 * Default Idemcore provider instance. Reads `IDEMCORE_API_KEY` from the environment.
 */
export const idemcore: IdemcoreProvider = createIdemcore();
