/**
 * Promptfoo custom assertion helpers that check the signed Idemcore receipt of a test case offline
 * (Ed25519 signature + canonical SHA-256) using Node's built-in \`node:crypto\`.
 */
import type { KeyObject } from "node:crypto";

import {
  verifyReceipt,
  type IdemcoreReceipt,
  type ReceiptVerificationResult,
} from "./receipt.js";
import type { PromptfooProviderResponse } from "./provider.js";

/** Promptfoo \`GradingResult\`. */
export interface PromptfooGradingResult {
  pass: boolean;
  score: number;
  reason: string;
  namedScores?: Record<string, number>;
  tokensUsed?: PromptfooProviderResponse["tokenUsage"];
  componentResults?: PromptfooGradingResult[];
  assertion?: unknown;
  metadata?: Record<string, unknown>;
}

/** Subset of Promptfoo \`AssertionValueFunctionContext\` passed to JavaScript assertions. */
export interface PromptfooAssertionContext {
  prompt?: string;
  vars?: Record<string, unknown>;
  test?: unknown;
  logProbs?: number[];
  provider?: unknown;
  providerResponse?: PromptfooProviderResponse;
  metadata?: Record<string, unknown>;
  [key: string]: unknown;
}

export interface ReceiptAssertionOptions {
  /** Ed25519 public key to verify against. Defaults to the public key embedded in the receipt. */
  publicKey?: string | Uint8Array | KeyObject;
  /** When false, a response without a receipt passes. Defaults to true. */
  requireReceipt?: boolean;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function metaOf(value: unknown): Record<string, unknown> | null {
  if (!isRecord(value)) return null;
  const m = value.idemcore_receipt;
  if (isRecord(m) && isRecord(m.receipt)) return m;
  return null;
}

/** Find the receipt metadata (\`{ receipt, receiptSha256 }\`) or a raw receipt for this test case. */
export function findReceiptForAssertion(
  output: unknown,
  context?: PromptfooAssertionContext,
): unknown {
  const candidates: unknown[] = [
    context?.providerResponse,
    isRecord(context?.providerResponse)
      ? context?.providerResponse.metadata
      : undefined,
    context?.metadata,
    context,
  ];
  for (const c of candidates) {
    const m = metaOf(c);
    if (m) return m;
  }
  if (typeof output === "string" && output.trim().startsWith("{")) {
    try {
      const parsed = JSON.parse(output) as unknown;
      const m =
        metaOf(parsed) ?? (isRecord(parsed) ? metaOf(parsed.metadata) : null);
      if (m) return m;
    } catch {
      // not JSON
    }
  } else {
    const m =
      metaOf(output) ?? (isRecord(output) ? metaOf(output.metadata) : null);
    if (m) return m;
  }
  for (const c of candidates) {
    if (isRecord(c) && isRecord(c.idemcore_receipt))
      return c.idemcore_receipt as IdemcoreReceipt;
  }
  return null;
}

function result(
  pass: boolean,
  reason: string,
  check?: ReceiptVerificationResult,
): PromptfooGradingResult {
  const out: PromptfooGradingResult = { pass, score: pass ? 1 : 0, reason };
  if (check) {
    out.metadata = {
      receiptSha256: check.receiptSha256,
      keyId: check.keyId,
      signatureVerified: check.signatureVerified,
      hashVerified: check.hashVerified,
      verificationReason: check.reason,
    };
  }
  return out;
}

/**
 * Create a Promptfoo JavaScript assertion function with custom options.
 *
 * \`\`\`yaml
 * assert:
 *   - type: javascript
 *     value: file://node_modules/@idemcore/promptfoo/dist/index.js:assertValidReceipt
 * \`\`\`
 */
export function createReceiptAssertion(
  options: ReceiptAssertionOptions = {},
): (
  output: unknown,
  context?: PromptfooAssertionContext,
) => PromptfooGradingResult {
  return (output, context) => {
    const found = findReceiptForAssertion(output, context);
    if (!found) {
      if (options.requireReceipt === false)
        return result(
          true,
          "No Idemcore receipt on this response (not required).",
        );
      return result(false, "No Idemcore receipt found on this response.");
    }
    const verifyOptions: { publicKey?: string | Uint8Array | KeyObject } = {};
    if (options.publicKey !== undefined)
      verifyOptions.publicKey = options.publicKey;
    const check = verifyReceipt(found, verifyOptions);
    if (check.valid) {
      return result(
        true,
        "Idemcore receipt verified (Ed25519 signature and canonical SHA-256).",
        check,
      );
    }
    return result(
      false,
      "Idemcore receipt verification failed: " + check.reason + ".",
      check,
    );
  };
}

/**
 * Promptfoo JavaScript assertion: passes when the test case carries a valid signed Idemcore receipt.
 * Returns a Promptfoo \`GradingResult\`.
 */
export function assertValidReceipt(
  output: unknown,
  context?: PromptfooAssertionContext,
): PromptfooGradingResult {
  return createReceiptAssertion()(output, context);
}
