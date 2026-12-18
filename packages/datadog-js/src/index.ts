/**
 * @idemcore/datadog: Datadog LLM Observability integration for Idemcore inference with signed receipts.
 */
export {
  IdemcoreDatadogClient,
  createIdemcoreDatadogClient,
  IdemcoreError,
  IdemcoreConfigError,
  IdemcoreAPIError,
  IdemcoreReceiptError,
  DEFAULT_BASE_URL,
  DEFAULT_MODEL,
  DEFAULT_MAX_RETRIES,
  REQUIRED_TEMPERATURE,
  IDEMCORE_MODELS,
} from "./client.js";
export type {
  ChatMessage,
  ChatMessages,
  ChatOptions,
  FetchLike,
  DatadogChatResult,
  IdemcoreModel,
  IdemcoreDatadogClientOptions,
} from "./client.js";
export {
  recordReceiptInDatadog,
  emitSpanRecord,
  buildSpanRecord,
  receiptMetadata,
  sanitizeMetadata,
  receiptSecrets,
  payloadReceipt,
  redactedReceipt,
  canonicalPayloadPath,
  REDACTED,
  KEY_RECEIPT_PRESENT,
  KEY_RECEIPT_SHA256,
  KEY_RECEIPT_VERIFIED,
  KEY_RECEIPT_KEY_ID,
  KEY_RECEIPT_ID,
  KEY_RECEIPT_ID_ALIAS,
  KEY_RECEIPT_REASON,
  KEY_CHAIN_DIGEST,
  KEY_MODEL,
  KEY_VERIFIED,
  SCORE_RECEIPT_VERIFIED,
  RECEIPT_METADATA_KEYS,
  PAYLOAD_DIR,
} from "./recording.js";
export type {
  RecordReceiptOptions,
  BuildSpanRecordOptions,
  DatadogSpanRecord,
  EmitOptions,
  SanitizeOptions,
} from "./recording.js";
export {
  FallbackDatadogLLMObs,
  FallbackLLMSpan,
  NoOpDatadogLLMObs,
  classifyTarget,
  MODEL_PROVIDER,
  DEFAULT_SPAN_NAME,
} from "./datadog.js";
export type {
  LLMTraceOptions,
  LLMAnnotation,
  LLMEvaluation,
  DatadogTargetKind,
} from "./datadog.js";
export {
  ReceiptLedger,
  readReceiptLog,
  verifyReceipt,
  canonicalReceiptBytes,
  computeReceiptSha256,
  extractReceipt,
} from "./receipts.js";
export type {
  IdemcoreReceipt,
  IdemcoreReceiptMetadata,
  ReceiptEntry,
  ReceiptLedgerOptions,
  ReceiptLogLine,
  ReceiptVerificationResult,
  VerifyReceiptOptions,
} from "./receipts.js";

export { createIdemcoreDatadogClient as default } from "./client.js";

export const VERSION = "0.1.0";
