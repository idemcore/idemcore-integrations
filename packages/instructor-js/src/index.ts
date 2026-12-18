export {
  IdemcoreInstructor,
  createIdemcoreInstructor,
  IdemcoreError,
  IdemcoreConfigError,
  IdemcoreAPIError,
  IdemcoreValidationError,
  DEFAULT_BASE_URL,
  DEFAULT_MODEL,
  DEFAULT_MAX_RETRIES,
  REQUIRED_TEMPERATURE,
  IDEMCORE_MODELS,
} from "./client.js";
export type {
  AttemptError,
  ChatMessage,
  CreateOptions,
  FetchLike,
  IdemcoreInstructorOptions,
  IdemcoreModel,
  InstructorResult,
} from "./client.js";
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
export {
  compileSchema,
  extractJson,
  validateJsonSchema,
} from "./schema.js";
export type {
  CompiledSchema,
  JsonSchema,
  ResponseSchema,
  SchemaKind,
  ValidationIssue,
  ValidationOutcome,
  ZodLikeSchema,
} from "./schema.js";

export { createIdemcoreInstructor as default } from "./client.js";
