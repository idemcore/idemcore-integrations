import type { JSONObject, JSONValue } from "@ai-sdk/provider";

/** Live Idemcore model identifiers. */
export const IDEMCORE_MODELS = [
  "qwen3-vl-30b-a3b-fp8",
  "qwen3-coder-30b-a3b-fp8",
  "qwen3-30b-a3b-fp8",
] as const;

export type IdemcoreKnownModelId = (typeof IDEMCORE_MODELS)[number];

/** Idemcore chat model identifier (known live models plus custom strings). */
export type IdemcoreModelId = IdemcoreKnownModelId | (string & {});

/** Receipt privacy mode accepted by Idemcore chat completions. */
export type IdemcorePrivacy = "hash_only" | "full";

/** Configuration for `createIdemcore`. */
export interface IdemcoreProviderSettings {
  /**
   * Idemcore API key. Falls back to `process.env.IDEMCORE_API_KEY` when omitted.
   */
  apiKey?: string;
  /**
   * Base URL for Idemcore's OpenAI-compatible API.
   * Defaults to `https://api.idemcore.net/v1`.
   */
  baseURL?: string;
  /**
   * Extra HTTP headers sent on every request.
   */
  headers?: Record<string, string>;
  /**
   * Default receipt privacy mode (`hash_only` or `full`).
   */
  privacy?: IdemcorePrivacy;
  /**
   * Custom fetch implementation (useful for proxies or unit tests).
   */
  fetch?: typeof globalThis.fetch;
}

/** Provider metadata attached under `providerMetadata.idemcore`. */
export interface IdemcoreReceiptMetadata {
  receipt: JSONObject | null;
  receipt_sha256: string | null;
  receiptId?: string;
  salt?: string | null;
  privacy?: string;
  model?: string;
  id?: string;
  [key: string]: JSONValue | undefined;
}
