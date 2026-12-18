export { createIdemcore, idemcore, type IdemcoreProvider } from "./provider.js";
export {
  DEFAULT_IDEMCORE_BASE_URL,
  IdemcoreLanguageModel,
} from "./language-model.js";
export {
  buildProviderMetadata,
  computeReceiptSha256,
  extractReceiptFromPayload,
  verifyReceipt,
  type VerifyReceiptInput,
} from "./receipt.js";
export {
  IDEMCORE_MODELS,
  type IdemcoreKnownModelId,
  type IdemcoreModelId,
  type IdemcorePrivacy,
  type IdemcoreProviderSettings,
  type IdemcoreReceiptMetadata,
} from "./types.js";
export type { VerificationResult, VerifyOptions, Receipt } from "@idemcore/sdk";
