import type { ChatOptions, ChatResult, Message, StreamChunk } from "@idemcore/sdk";
import type { LanguageModelV4Prompt } from "@ai-sdk/provider";

export const RECEIPT = {
  receipt_version: "r2",
  receipt_id: "rcpt_0123456789abcdef01234567",
  issued_at: "2026-11-13T00:00:00Z",
  tenant_id: "t_test",
  model_id: "demo-model",
  weights_hash: "a".repeat(64),
  engine_version: "demo",
  engine_build: "demo",
  privacy: "hash_only",
  prompt_hash: "b".repeat(64),
  params_hash: "c".repeat(64),
  variant: 0,
  decoding: "greedy",
  prompt_tokens: 8,
  output_tokens: 3,
  output_token_hash: "d".repeat(64),
  chain_digest: "e".repeat(64),
  chain_check: "0123456789abcdef",
  log_ref: "log_demo",
  key_id: "ed25519:2fab59995ac55e4f",
  signature: "sig",
};

export function makeResult(text = "red green blue", overrides: Partial<ChatResult> = {}): ChatResult {
  return {
    text,
    receiptId: RECEIPT.receipt_id,
    receipt: { ...RECEIPT },
    id: "chatcmpl_test",
    model: "demo-model",
    finishReason: "stop",
    usage: { prompt_tokens: 8, completion_tokens: 3, total_tokens: 11 },
    privacy: "hash_only",
    salt: "c2FsdA",
    outputTokenIds: null,
    messages: [{ role: "user", content: "Name the three primary colours." }],
    rateLimit: {},
    raw: {},
    ...overrides,
  };
}

export function userPrompt(text: string): LanguageModelV4Prompt {
  return [{ role: "user", content: [{ type: "text", text }] }];
}

export class FakeStream {
  result: ChatResult;
  private parts: string[];

  constructor(text: string, result: ChatResult) {
    this.parts = [...text];
    this.result = result;
  }

  async *[Symbol.asyncIterator](): AsyncIterator<StreamChunk> {
    for (let i = 0; i < this.parts.length; i++) {
      yield {
        delta: this.parts[i]!,
        finishReason: i === this.parts.length - 1 ? "stop" : null,
        raw: { n: i },
      };
    }
  }

  async finalResult(): Promise<ChatResult> {
    return this.result;
  }
}

export class FakeClient {
  result: ChatResult;
  lastMessages?: string | Message[];
  lastOptions?: ChatOptions;
  streamText?: string;

  constructor(result: ChatResult, streamText?: string) {
    this.result = result;
    this.streamText = streamText;
  }

  async chat(messages: string | Message[], opts?: ChatOptions): Promise<ChatResult> {
    this.lastMessages = messages;
    this.lastOptions = opts;
    return this.result;
  }

  chatStream(messages: string | Message[], opts?: ChatOptions): FakeStream {
    this.lastMessages = messages;
    this.lastOptions = opts;
    return new FakeStream(this.streamText ?? this.result.text, this.result);
  }
}
