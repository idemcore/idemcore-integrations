import type { ChatResult } from "@idemcore/sdk";
import type { JSONObject, SharedV4ProviderMetadata } from "@ai-sdk/provider";

export type IdemcoreReceiptMetadata = {
  receiptId: string;
  receipt: JSONObject;
  salt: string | null;
  privacy: string;
  model: string;
  finishReason: string | null;
  id: string;
  /**
   * Requests sent with tools: the exact prompt the model saw (your messages
   * rendered together with the tool definitions). Pass it as `messages` to
   * `verifyReceipt` to check prompt_hash.
   */
  promptMessages?: JSONObject[];
  /** Requests sent with tools: the output token ids the receipt commits to. */
  outputTokenIds?: number[];
};

export function receiptMetadata(result: ChatResult): IdemcoreReceiptMetadata {
  return {
    receiptId: result.receiptId,
    receipt: (result.receipt ?? {}) as JSONObject,
    salt: result.salt,
    privacy: result.privacy,
    model: result.model,
    finishReason: result.finishReason,
    id: result.id,
  };
}

/** Receipt metadata from a raw chat.completion (or final chunk) sent with tools. */
export function receiptMetadataFromRaw(d: Record<string, any>): IdemcoreReceiptMetadata {
  const idem = (d.idemcore ?? {}) as Record<string, any>;
  const receipt = (d.idemcore_receipt ?? idem.receipt ?? {}) as JSONObject;
  const disc = (idem.disclosure ?? {}) as Record<string, any>;
  const meta: IdemcoreReceiptMetadata = {
    receiptId: String((receipt as Record<string, unknown>).receipt_id ?? ""),
    receipt,
    salt: d.idemcore_salt ?? disc.salt ?? null,
    privacy: String((receipt as Record<string, unknown>).privacy ?? ""),
    model: d.model ?? "",
    finishReason: d.choices?.[0]?.finish_reason ?? null,
    id: d.id ?? "",
  };
  if (Array.isArray(idem.prompt_messages)) meta.promptMessages = idem.prompt_messages;
  if (Array.isArray(disc.output_token_ids)) meta.outputTokenIds = disc.output_token_ids;
  return meta;
}

export function providerMetadata(result: ChatResult): SharedV4ProviderMetadata {
  return {
    idemcore: receiptMetadata(result) as unknown as JSONObject,
  };
}

export function providerMetadataFromRaw(d: Record<string, any>): SharedV4ProviderMetadata {
  return {
    idemcore: receiptMetadataFromRaw(d) as unknown as JSONObject,
  };
}
