export {
  IdemcoreBraintrustClient,
  createIdemcoreBraintrustClient,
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
  IdemcoreBraintrustClientOptions,
  BraintrustChatResult,
} from "./client.js";
export {
  recordReceiptInBraintrust,
  receiptMetadata,
  sanitizeMetadata,
  receiptSecrets,
  artifactReceipt,
  redactedReceipt,
  canonicalArtifactPath,
  IdemcoreReceiptRecordError,
  REDACTED,
  KEY_RECEIPT_PRESENT,
  KEY_RECEIPT_SHA256,
  KEY_RECEIPT_VERIFIED,
  KEY_RECEIPT_KEY_ID,
  KEY_RECEIPT_REASON,
  SCORE_RECEIPT_VERIFIED,
  RECEIPT_METADATA_KEYS,
  RECEIPT_ATTACHMENT_KEY,
  DEFAULT_SPAN_NAME,
} from "./recording.js";
export type { RecordReceiptOptions, BraintrustRecordResult, SanitizeOptions } from "./recording.js";
export {
  FallbackBraintrustLogger,
  FallbackBraintrustClient,
  FallbackSpan,
  FallbackAttachment,
  safeCall,
  isCallable,
  mergeEvent,
  plain,
} from "./braintrust.js";
export type { BraintrustFields, BraintrustLoggerLike, BraintrustSpanLike } from "./braintrust.js";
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

export { createIdemcoreBraintrustClient as default } from "./client.js";
