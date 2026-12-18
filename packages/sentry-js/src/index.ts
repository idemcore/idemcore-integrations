/**
 * @idemcore/sentry: Sentry AI monitoring integration for Idemcore hosted models with signed receipt verification.
 */
export {
  IdemcoreSentryClient,
  createIdemcoreSentryClient,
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
  SentryChatResult,
  IdemcoreModel,
  IdemcoreSentryClientOptions,
} from "./client.js";
export {
  recordReceiptInSentry,
  emitSpanRecord,
  applyToSpan,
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
  KEY_INPUT,
  KEY_OUTPUT,
  KEY_ERROR_TYPE,
  GEN_AI_SYSTEM_KEY,
  GEN_AI_OPERATION_KEY,
  GEN_AI_REQUEST_MODEL_KEY,
  GEN_AI_RESPONSE_MODEL_KEY,
  GEN_AI_USAGE_INPUT_KEY,
  GEN_AI_USAGE_OUTPUT_KEY,
  GEN_AI_USAGE_TOTAL_KEY,
  STATUS_OK,
  STATUS_DATA_LOSS,
  STATUS_INTERNAL_ERROR,
} from "./recording.js";
export type {
  RecordReceiptOptions,
  BuildSpanRecordOptions,
  SentrySpanRecord,
  EmitOptions,
  SanitizeOptions,
} from "./recording.js";
export {
  FallbackSentryHub,
  FallbackSentrySpan,
  NoOpSentryHub,
  classifyTarget,
  GEN_AI_SYSTEM,
  SPAN_OP,
  BREADCRUMB_CATEGORY,
  CONTEXT_NAME,
} from "./sentry.js";
export type {
  SentrySpanOptions,
  SentryBreadcrumb,
  SentryTargetKind,
} from "./sentry.js";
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

export { createIdemcoreSentryClient as default } from "./client.js";

export const VERSION = "0.1.0";
