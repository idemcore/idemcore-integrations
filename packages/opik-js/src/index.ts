export {
  IdemcoreOpikClient,
  createIdemcoreOpikClient,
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
  IdemcoreModel,
  IdemcoreOpikClientOptions,
  OpikChatResult,
} from "./client.js";
export {
  recordReceiptInOpik,
  receiptMetadata,
  sanitizeMetadata,
  receiptSecrets,
  artifactReceipt,
  redactedReceipt,
  canonicalArtifactPath,
  classifyTarget,
  IdemcoreReceiptRecordError,
  REDACTED,
  KEY_RECEIPT_PRESENT,
  KEY_RECEIPT_SHA256,
  KEY_RECEIPT_VERIFIED,
  KEY_RECEIPT_KEY_ID,
  KEY_RECEIPT_REASON,
  SCORE_RECEIPT_VERIFIED,
  RECEIPT_METADATA_KEYS,
  DEFAULT_TRACE_NAME,
  DEFAULT_SPAN_NAME,
  DEFAULT_SPAN_TYPE,
  ATTACHMENT_CONTENT_TYPE,
} from "./recording.js";
export type { RecordReceiptOptions, OpikRecordResult, OpikTargetKind, SanitizeOptions } from "./recording.js";
export { FallbackOpikClient, FallbackOpikTrace, FallbackOpikSpan, safeCall, isCallable } from "./opik.js";
export type { FallbackFeedback, OpikAttachment, KVMap } from "./opik.js";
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

export { createIdemcoreOpikClient as default } from "./client.js";
