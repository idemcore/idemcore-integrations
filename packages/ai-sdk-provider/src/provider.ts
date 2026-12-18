import { NoSuchModelError, type ProviderV4 } from "@ai-sdk/provider";
import type { Idemcore } from "@idemcore/sdk";
import type { ClientOptions } from "@idemcore/sdk";
import { IdemcoreLanguageModel } from "./language-model.js";

export type IdemcoreProviderSettings = ClientOptions & {
  /** Default receipt privacy (`hash_only` or `full`). */
  privacy?: "hash_only" | "full";
  /** Injected client (tests). */
  client?: Idemcore;
};

export type IdemcoreProvider = ProviderV4 & {
  (modelId: string): IdemcoreLanguageModel;
  chat(modelId: string): IdemcoreLanguageModel;
};

function unsupported(modelType: "embeddingModel" | "imageModel", modelId: string): never {
  throw new NoSuchModelError({
    modelId,
    modelType,
    message: `Idemcore does not offer ${modelType} '${modelId}'.`,
  });
}

export function createIdemcore(options: IdemcoreProviderSettings = {}): IdemcoreProvider {
  const languageModel = (modelId: string) => new IdemcoreLanguageModel(modelId, options);

  const provider = Object.assign(
    function idemcore(modelId: string) {
      return languageModel(modelId);
    },
    {
      specificationVersion: "v4" as const,
      languageModel,
      chat: languageModel,
      embeddingModel: (modelId: string) => unsupported("embeddingModel", modelId),
      imageModel: (modelId: string) => unsupported("imageModel", modelId),
    },
  );

  return provider;
}

/** Default provider that reads IDEMCORE_API_KEY from the environment. */
export const idemcore = createIdemcore();
