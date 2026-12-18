function parseMessages(value) {
  if (Array.isArray(value)) return value;
  if (typeof value === "string") {
    const s = value.trim();
    if (!s) return [];
    if (s.startsWith("[")) return JSON.parse(s);
    return [{ role: "user", content: s }];
  }
  throw new Error("messages must be a string or an array of {role, content}");
}

function parseReceipt(value) {
  if (value && typeof value === "object") return value.receipt || value;
  if (typeof value === "string") {
    const s = value.trim();
    const parsed = JSON.parse(s);
    return parsed.receipt || parsed;
  }
  throw new Error("receipt must be JSON");
}

/**
 * Operation runner used by the n8n node and by unit tests.
 * `sdk` may be injected; otherwise the published @idemcore/sdk is used.
 */
async function runOperation(input, deps = {}) {
  const operation = input.operation || "chat";
  if (operation === "chat") {
    const Client = deps.Idemcore || require("@idemcore/sdk").Idemcore;
    const client = new Client({
      apiKey: input.credentials?.apiKey,
      baseURL: input.credentials?.baseUrl || "https://api.idemcore.net",
      fetch: deps.fetch,
    });
    const messages = parseMessages(input.messages);
    const result = await client.chat(messages, {
      model: input.model || undefined,
      maxTokens: input.maxTokens || undefined,
      privacy: input.privacy || "hash_only",
    });
    return {
      text: result.text,
      receipt_id: result.receiptId,
      receipt: result.receipt,
      model: result.model,
      finish_reason: result.finishReason,
      usage: result.usage,
      privacy: result.privacy,
    };
  }
  if (operation === "verify") {
    const verify = deps.verifyReceipt || require("@idemcore/sdk").verifyReceipt;
    const receipt = parseReceipt(input.receipt);
    const verification = await verify(receipt, {
      keys: input.keys,
      logText: input.logText,
    });
    return {
      ok: verification.ok,
      receipt_id: receipt.receipt_id,
      model: receipt.model_id,
      key_id: receipt.key_id,
      issued_at: receipt.issued_at,
      errors: verification.errors || [],
      verification,
    };
  }
  throw new Error(`unknown operation: ${operation}`);
}

class IdemcoreNode {
  constructor() {
    this.description = {
      displayName: "Idemcore",
      name: "idemcore",
      icon: "file:idemcore.svg",
      group: ["transform"],
      version: 1,
      subtitle: '={{$parameter["operation"]}}',
      description: "Chat with a signed, independently checkable receipt, or check a receipt offline",
      defaults: { name: "Idemcore" },
      inputs: ["main"],
      outputs: ["main"],
      credentials: [
        {
          name: "idemcoreApi",
          required: true,
          displayOptions: { show: { operation: ["chat"] } },
        },
      ],
      properties: [
        {
          displayName: "Operation",
          name: "operation",
          type: "options",
          noDataExpression: true,
          options: [
            { name: "Chat", value: "chat", action: "Chat and return a signed receipt", description: "Call Idemcore chat and output the answer plus its signed receipt" },
            { name: "Verify Receipt", value: "verify", action: "Check a receipt offline", description: "Check a signed receipt with the public SDK (no API key, no model)" },
          ],
          default: "chat",
        },
        {
          displayName: "Messages",
          name: "messages",
          type: "json",
          default: '[{"role":"user","content":""}]',
          displayOptions: { show: { operation: ["chat"] } },
          description: "Chat messages (system/user/assistant), or a single user string",
        },
        {
          displayName: "Model",
          name: "model",
          type: "string",
          default: "",
          displayOptions: { show: { operation: ["chat"] } },
        },
        {
          displayName: "Max Tokens",
          name: "maxTokens",
          type: "number",
          default: 512,
          typeOptions: { minValue: 1, maxValue: 2048 },
          displayOptions: { show: { operation: ["chat"] } },
        },
        {
          displayName: "Privacy",
          name: "privacy",
          type: "options",
          options: [
            { name: "Hash Only (default)", value: "hash_only" },
            { name: "Full (store plaintext on the server)", value: "full" },
          ],
          default: "hash_only",
          displayOptions: { show: { operation: ["chat"] } },
        },
        {
          displayName: "Receipt",
          name: "receipt",
          type: "json",
          default: "{}",
          displayOptions: { show: { operation: ["verify"] } },
          description: "Signed receipt JSON, or a wrapper { receipt, log_text }",
        },
        {
          displayName: "Public Token Log",
          name: "logText",
          type: "string",
          typeOptions: { rows: 5 },
          default: "",
          displayOptions: { show: { operation: ["verify"] } },
        },
      ],
    };
  }

  async execute() {
    const items = this.getInputData();
    const out = [];
    for (let i = 0; i < items.length; i++) {
      const operation = this.getNodeParameter("operation", i);
      if (operation === "chat") {
        const credentials = await this.getCredentials("idemcoreApi");
        out.push({
          json: await runOperation({
            operation,
            messages: this.getNodeParameter("messages", i),
            model: this.getNodeParameter("model", i),
            maxTokens: this.getNodeParameter("maxTokens", i),
            privacy: this.getNodeParameter("privacy", i),
            credentials,
          }),
        });
      } else {
        const receipt = this.getNodeParameter("receipt", i);
        const logText = this.getNodeParameter("logText", i) || undefined;
        out.push({ json: await runOperation({ operation: "verify", receipt, logText }) });
      }
    }
    return [out];
  }
}

module.exports = { Idemcore: IdemcoreNode, runOperation };
