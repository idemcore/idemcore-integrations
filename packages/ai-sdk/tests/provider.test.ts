import { describe, expect, it, vi } from "vitest";
import {
  APICallError,
  EmptyResponseBodyError,
  InvalidPromptError,
  InvalidResponseDataError,
  LoadAPIKeyError,
  NoSuchModelError,
  type LanguageModelV1CallOptions,
  type LanguageModelV1StreamPart,
} from "@ai-sdk/provider";
import {
  createIdemcore,
  DEFAULT_IDEMCORE_BASE_URL,
  IDEMCORE_MODELS,
  idemcore,
  computeReceiptSha256,
} from "../src/index.js";

function makeCallOptions(
  overrides: Partial<LanguageModelV1CallOptions> = {},
): LanguageModelV1CallOptions {
  return {
    inputFormat: "messages",
    mode: { type: "regular" },
    prompt: [{ role: "user", content: [{ type: "text", text: "Hello Idemcore" }] }],
    ...overrides,
  };
}

function makeSseStream(chunks: string[]): ReadableStream<Uint8Array> {
  const encoder = new TextEncoder();
  return new ReadableStream<Uint8Array>({
    start(controller) {
      for (const chunk of chunks) {
        controller.enqueue(encoder.encode(chunk));
      }
      controller.close();
    },
  });
}

async function collectStream(
  stream: ReadableStream<LanguageModelV1StreamPart>,
): Promise<LanguageModelV1StreamPart[]> {
  const parts: LanguageModelV1StreamPart[] = [];
  const reader = stream.getReader();
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
  }
  return parts;
}

describe("createIdemcore & provider interface", () => {
  it("supports all live Idemcore model IDs via callable provider and .chat()", () => {
    expect(IDEMCORE_MODELS).toEqual([
      "qwen3-vl-30b-a3b-fp8",
      "qwen3-coder-30b-a3b-fp8",
      "qwen3-30b-a3b-fp8",
    ]);

    const provider = createIdemcore({ apiKey: "ic_test_key" });
    for (const id of IDEMCORE_MODELS) {
      const modelDirect = provider(id);
      const modelChat = provider.chat(id);
      const modelLang = provider.languageModel(id);
      expect(modelDirect.specificationVersion).toBe("v1");
      expect(modelDirect.provider).toBe("idemcore");
      expect(modelDirect.modelId).toBe(id);
      expect(modelChat.modelId).toBe(id);
      expect(modelLang.modelId).toBe(id);
    }

    expect(idemcore("qwen3-vl-30b-a3b-fp8").modelId).toBe("qwen3-vl-30b-a3b-fp8");
    expect(idemcore("qwen3-coder-30b-a3b-fp8").modelId).toBe("qwen3-coder-30b-a3b-fp8");
    expect(idemcore("qwen3-30b-a3b-fp8").modelId).toBe("qwen3-30b-a3b-fp8");
  });

  it("throws NoSuchModelError for unsupported embedding and image models", () => {
    const provider = createIdemcore({ apiKey: "ic_test_key" });
    expect(() => provider.textEmbeddingModel("embed-1")).toThrow(NoSuchModelError);
    expect(() => provider.imageModel("img-1")).toThrow(NoSuchModelError);
  });

  it("throws LoadAPIKeyError when no apiKey or env var is provided", async () => {
    const prev = process.env.IDEMCORE_API_KEY;
    delete process.env.IDEMCORE_API_KEY;
    try {
      const provider = createIdemcore();
      await expect(provider("qwen3-vl-30b-a3b-fp8").doGenerate(makeCallOptions())).rejects.toThrow(
        LoadAPIKeyError,
      );
    } finally {
      if (prev !== undefined) process.env.IDEMCORE_API_KEY = prev;
    }
  });
});

describe("doGenerate", () => {
  it("calls /v1/chat/completions, parses text, usage, finishReason, and receipt metadata", async () => {
    const sampleReceipt = {
      receipt_version: "r2",
      receipt_id: "rcpt_gen_01",
      model_id: "qwen3-30b-a3b-fp8",
      privacy: "hash_only",
    };

    const mockFetch = vi.fn<typeof globalThis.fetch>().mockResolvedValue(
      new Response(
        JSON.stringify({
          id: "chatcmpl_123",
          model: "qwen3-30b-a3b-fp8",
          created: 1766016000,
          choices: [
            {
              index: 0,
              message: { role: "assistant", content: "Deterministic reply." },
              finish_reason: "stop",
            },
          ],
          usage: { prompt_tokens: 14, completion_tokens: 7 },
          idemcore_receipt: sampleReceipt,
        }),
        {
          status: 200,
          headers: { "content-type": "application/json" },
        },
      ),
    );

    const provider = createIdemcore({
      apiKey: "ic_test_key",
      baseURL: "https://api.idemcore.net/v1/",
      headers: { "x-custom-client": "vitest" },
      privacy: "hash_only",
      fetch: mockFetch,
    });

    const result = await provider("qwen3-30b-a3b-fp8").doGenerate(
      makeCallOptions({
        maxTokens: 128,
        temperature: 0,
        topK: 40,
        headers: { "x-call-id": "req-1" },
      }),
    );

    expect(mockFetch).toHaveBeenCalledTimes(1);
    const [calledUrl, init] = mockFetch.mock.calls[0]!;
    expect(calledUrl).toBe(`${DEFAULT_IDEMCORE_BASE_URL}/chat/completions`);
    expect(init?.method).toBe("POST");

    const reqHeaders = init?.headers as Record<string, string>;
    expect(reqHeaders.authorization).toBe("Bearer ic_test_key");
    expect(reqHeaders["x-custom-client"]).toBe("vitest");
    expect(reqHeaders["x-call-id"]).toBe("req-1");

    const reqBody = JSON.parse(String(init?.body)) as Record<string, unknown>;
    expect(reqBody.model).toBe("qwen3-30b-a3b-fp8");
    expect(reqBody.max_tokens).toBe(128);
    expect(reqBody.temperature).toBe(0);
    expect(reqBody.idemcore).toEqual({ privacy: "hash_only" });

    expect(result.text).toBe("Deterministic reply.");
    expect(result.finishReason).toBe("stop");
    expect(result.usage).toEqual({ promptTokens: 14, completionTokens: 7 });
    expect(result.response?.id).toBe("chatcmpl_123");
    expect(result.response?.modelId).toBe("qwen3-30b-a3b-fp8");
    expect(result.warnings).toEqual([
      {
        type: "unsupported-setting",
        setting: "topK",
        details: "Idemcore chat completions does not use topK.",
      },
    ]);

    expect(result.providerMetadata?.idemcore?.receipt).toEqual(sampleReceipt);
    expect(result.providerMetadata?.idemcore?.receipt_sha256).toBe(
      await computeReceiptSha256(sampleReceipt),
    );
  });

  it("handles tool calls and multi-turn tool messages", async () => {
    const mockFetch = vi.fn<typeof globalThis.fetch>().mockResolvedValue(
      new Response(
        JSON.stringify({
          id: "chatcmpl_tool",
          model: "qwen3-vl-30b-a3b-fp8",
          choices: [
            {
              index: 0,
              message: {
                role: "assistant",
                content: null,
                tool_calls: [
                  {
                    id: "call_1",
                    type: "function",
                    function: {
                      name: "get_status",
                      arguments: '{"service":"api"}',
                    },
                  },
                ],
              },
              finish_reason: "tool_calls",
            },
          ],
          usage: { prompt_tokens: 20, completion_tokens: 9 },
          idemcore: { receipt: { receipt_id: "rcpt_tool_1", privacy: "full" } },
        }),
        { status: 200, headers: { "content-type": "application/json" } },
      ),
    );

    const provider = createIdemcore({ apiKey: "ic_test", fetch: mockFetch });
    const result = await provider("qwen3-vl-30b-a3b-fp8").doGenerate(
      makeCallOptions({
        prompt: [
          { role: "system", content: "You are concise." },
          { role: "user", content: [{ type: "text", text: "Check status" }] },
          {
            role: "assistant",
            content: [
              {
                type: "tool-call",
                toolCallId: "call_prev",
                toolName: "ping",
                args: { host: "example.com" },
              },
            ],
          },
          {
            role: "tool",
            content: [
              {
                type: "tool-result",
                toolCallId: "call_prev",
                toolName: "ping",
                result: { ok: true },
              },
            ],
          },
        ],
        mode: {
          type: "regular",
          tools: [
            {
              type: "function",
              name: "get_status",
              description: "Fetch service status",
              parameters: {
                type: "object",
                properties: { service: { type: "string" } },
                required: ["service"],
              },
            },
          ],
          toolChoice: { type: "auto" },
        },
      }),
    );

    expect(result.finishReason).toBe("tool-calls");
    expect(result.toolCalls).toEqual([
      {
        toolCallType: "function",
        toolCallId: "call_1",
        toolName: "get_status",
        args: '{"service":"api"}',
      },
    ]);
    expect(result.providerMetadata?.idemcore?.receipt).toEqual({
      receipt_id: "rcpt_tool_1",
      privacy: "full",
    });
  });

  it("throws InvalidPromptError for unsupported image/file parts", async () => {
    const provider = createIdemcore({
      apiKey: "ic_test",
      fetch: vi.fn<typeof globalThis.fetch>(),
    });

    await expect(
      provider("qwen3-vl-30b-a3b-fp8").doGenerate(
        makeCallOptions({
          prompt: [
            {
              role: "user",
              content: [{ type: "image", image: new URL("https://example.com/a.png") }],
            },
          ],
        }),
      ),
    ).rejects.toThrow(InvalidPromptError);
  });

  it("maps HTTP error statuses to APICallError with retryability", async () => {
    const cases = [
      { status: 400, body: { error: { message: "Bad parameter" } }, retryable: false },
      { status: 401, body: { error: { message: "Invalid API key" } }, retryable: false },
      { status: 429, body: { error: { message: "Rate limit exceeded" } }, retryable: true },
      { status: 503, body: { error: "Service warming up" }, retryable: true },
    ];

    for (const c of cases) {
      const mockFetch = vi.fn<typeof globalThis.fetch>().mockResolvedValue(
        new Response(JSON.stringify(c.body), {
          status: c.status,
          headers: { "content-type": "application/json" },
        }),
      );
      const provider = createIdemcore({ apiKey: "ic_test", fetch: mockFetch });

      try {
        await provider("qwen3-vl-30b-a3b-fp8").doGenerate(makeCallOptions());
        expect.unreachable("Expected APICallError");
      } catch (err) {
        expect(APICallError.isInstance(err)).toBe(true);
        const apiErr = err as APICallError;
        expect(apiErr.statusCode).toBe(c.status);
        expect(apiErr.isRetryable).toBe(c.retryable);
      }
    }
  });

  it("throws EmptyResponseBodyError and InvalidResponseDataError on malformed responses", async () => {
    const emptyFetch = vi
      .fn<typeof globalThis.fetch>()
      .mockResolvedValue(new Response("", { status: 200 }));
    const providerEmpty = createIdemcore({ apiKey: "ic_test", fetch: emptyFetch });
    await expect(
      providerEmpty("qwen3-vl-30b-a3b-fp8").doGenerate(makeCallOptions()),
    ).rejects.toThrow(EmptyResponseBodyError);

    const badJsonFetch = vi
      .fn<typeof globalThis.fetch>()
      .mockResolvedValue(new Response("not-json", { status: 200 }));
    const providerBad = createIdemcore({ apiKey: "ic_test", fetch: badJsonFetch });
    await expect(
      providerBad("qwen3-vl-30b-a3b-fp8").doGenerate(makeCallOptions()),
    ).rejects.toThrow(InvalidResponseDataError);
  });
});

describe("doStream", () => {
  it("streams text deltas, captures final receipt metadata and usage", async () => {
    const streamReceipt = {
      receipt_version: "r2",
      receipt_id: "rcpt_stream_01",
      model_id: "qwen3-coder-30b-a3b-fp8",
      privacy: "hash_only",
    };

    const sseBody = makeSseStream([
      ": keep-alive\n\n",
      `data: ${JSON.stringify({
        id: "chatcmpl_stream_1",
        model: "qwen3-coder-30b-a3b-fp8",
        created: 1766016000,
        choices: [{ index: 0, delta: { role: "assistant", content: "Hello " }, finish_reason: null }],
      })}\n\n`,
      `data: ${JSON.stringify({
        id: "chatcmpl_stream_1",
        model: "qwen3-coder-30b-a3b-fp8",
        choices: [{ index: 0, delta: { content: "world" }, finish_reason: null }],
      })}\r\n\r\n`,
      `data: ${JSON.stringify({
        id: "chatcmpl_stream_1",
        model: "qwen3-coder-30b-a3b-fp8",
        choices: [{ index: 0, delta: {}, finish_reason: "stop" }],
        usage: { prompt_tokens: 10, completion_tokens: 2 },
        idemcore_receipt: streamReceipt,
      })}\n\n`,
      "data: [DONE]\n\n",
    ]);

    const mockFetch = vi.fn<typeof globalThis.fetch>().mockResolvedValue(
      new Response(sseBody, {
        status: 200,
        headers: { "content-type": "text/event-stream" },
      }),
    );

    const provider = createIdemcore({ apiKey: "ic_test", fetch: mockFetch });
    const { stream } = await provider("qwen3-coder-30b-a3b-fp8").doStream(makeCallOptions());

    const reqBody = JSON.parse(String(mockFetch.mock.calls[0]?.[1]?.body)) as Record<
      string,
      unknown
    >;
    expect(reqBody.stream).toBe(true);
    expect(reqBody.stream_options).toEqual({ include_usage: true });

    const parts = await collectStream(stream);
    expect(parts[0]).toMatchObject({
      type: "response-metadata",
      id: "chatcmpl_stream_1",
      modelId: "qwen3-coder-30b-a3b-fp8",
    });
    expect(parts.filter((p) => p.type === "text-delta")).toEqual([
      { type: "text-delta", textDelta: "Hello " },
      { type: "text-delta", textDelta: "world" },
    ]);

    const finish = parts.find((p) => p.type === "finish");
    expect(finish).toBeDefined();
    if (finish?.type === "finish") {
      expect(finish.finishReason).toBe("stop");
      expect(finish.usage).toEqual({ promptTokens: 10, completionTokens: 2 });
      expect(finish.providerMetadata?.idemcore?.receipt).toEqual(streamReceipt);
      expect(finish.providerMetadata?.idemcore?.receipt_sha256).toBe(
        await computeReceiptSha256(streamReceipt),
      );
    }
  });

  it("streams incremental tool calls and emits final tool-call part", async () => {
    const sseBody = makeSseStream([
      `data: ${JSON.stringify({
        id: "chatcmpl_tc",
        model: "qwen3-vl-30b-a3b-fp8",
        choices: [
          {
            index: 0,
            delta: {
              tool_calls: [
                {
                  index: 0,
                  id: "call_stream_1",
                  type: "function",
                  function: { name: "lookup", arguments: '{"id":' },
                },
              ],
            },
            finish_reason: null,
          },
        ],
      })}\n\n`,
      `data: ${JSON.stringify({
        id: "chatcmpl_tc",
        model: "qwen3-vl-30b-a3b-fp8",
        choices: [
          {
            index: 0,
            delta: {
              tool_calls: [{ index: 0, function: { arguments: "42}" } }],
            },
            finish_reason: "tool_calls",
          },
        ],
        usage: { prompt_tokens: 8, completion_tokens: 5 },
      })}\n\n`,
      "data: [DONE]\n\n",
    ]);

    const mockFetch = vi.fn<typeof globalThis.fetch>().mockResolvedValue(
      new Response(sseBody, {
        status: 200,
        headers: { "content-type": "text/event-stream" },
      }),
    );

    const provider = createIdemcore({ apiKey: "ic_test", fetch: mockFetch });
    const { stream } = await provider("qwen3-vl-30b-a3b-fp8").doStream(makeCallOptions());
    const parts = await collectStream(stream);

    expect(parts.filter((p) => p.type === "tool-call-delta")).toEqual([
      {
        type: "tool-call-delta",
        toolCallType: "function",
        toolCallId: "call_stream_1",
        toolName: "lookup",
        argsTextDelta: '{"id":',
      },
      {
        type: "tool-call-delta",
        toolCallType: "function",
        toolCallId: "call_stream_1",
        toolName: "lookup",
        argsTextDelta: "42}",
      },
    ]);
    expect(parts.find((p) => p.type === "tool-call")).toEqual({
      type: "tool-call",
      toolCallType: "function",
      toolCallId: "call_stream_1",
      toolName: "lookup",
      args: '{"id":42}',
    });
  });

  it("emits an error stream part on invalid SSE JSON", async () => {
    const sseBody = makeSseStream(["data: {broken-json\n\n"]);
    const mockFetch = vi.fn<typeof globalThis.fetch>().mockResolvedValue(
      new Response(sseBody, { status: 200 }),
    );
    const provider = createIdemcore({ apiKey: "ic_test", fetch: mockFetch });
    const { stream } = await provider("qwen3-vl-30b-a3b-fp8").doStream(makeCallOptions());
    const parts = await collectStream(stream);

    expect(parts).toHaveLength(1);
    expect(parts[0]?.type).toBe("error");
    if (parts[0]?.type === "error") {
      expect(InvalidResponseDataError.isInstance(parts[0].error)).toBe(true);
    }
  });

  it("throws APICallError when streaming endpoint returns non-2xx", async () => {
    const mockFetch = vi.fn<typeof globalThis.fetch>().mockResolvedValue(
      new Response(JSON.stringify({ error: { message: "Unauthorized" } }), {
        status: 401,
        headers: { "content-type": "application/json" },
      }),
    );
    const provider = createIdemcore({ apiKey: "ic_bad", fetch: mockFetch });
    await expect(provider("qwen3-vl-30b-a3b-fp8").doStream(makeCallOptions())).rejects.toThrow(
      APICallError,
    );
  });
});
