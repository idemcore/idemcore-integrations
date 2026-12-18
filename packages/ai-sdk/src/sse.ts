import { InvalidResponseDataError } from "@ai-sdk/provider";

/**
 * Parse a Server-Sent Events (SSE) byte stream into parsed JSON payloads.
 * Stops cleanly on `data: [DONE]` or stream EOF.
 */
export async function* parseSseJsonStream(
  body: ReadableStream<Uint8Array>,
): AsyncGenerator<Record<string, unknown>, void, void> {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  const processEventBlock = (block: string): Record<string, unknown> | "DONE" | null => {
    const lines = block.split(/\r?\n/);
    const dataLines: string[] = [];
    for (const line of lines) {
      if (line.startsWith(":") || line.length === 0) continue;
      if (line.startsWith("data:")) {
        const value = line.slice(5);
        dataLines.push(value.startsWith(" ") ? value.slice(1) : value);
      }
    }
    if (dataLines.length === 0) return null;
    const payload = dataLines.join("\n").trim();
    if (!payload) return null;
    if (payload === "[DONE]") return "DONE";

    let parsed: unknown;
    try {
      parsed = JSON.parse(payload);
    } catch {
      throw new InvalidResponseDataError({
        data: payload,
        message: "Failed to parse SSE JSON chunk from Idemcore.",
      });
    }

    if (typeof parsed !== "object" || parsed === null || Array.isArray(parsed)) {
      throw new InvalidResponseDataError({
        data: parsed,
        message: "Expected JSON object in Idemcore SSE chunk.",
      });
    }
    return parsed as Record<string, unknown>;
  };

  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      const parts = buffer.split(/\r?\n\r?\n/);
      buffer = parts.pop() ?? "";

      for (const block of parts) {
        const event = processEventBlock(block);
        if (event === "DONE") return;
        if (event) yield event;
      }
    }

    buffer += decoder.decode();
    if (buffer.trim().length > 0) {
      const event = processEventBlock(buffer);
      if (event && event !== "DONE") yield event;
    }
  } finally {
    reader.releaseLock();
  }
}
