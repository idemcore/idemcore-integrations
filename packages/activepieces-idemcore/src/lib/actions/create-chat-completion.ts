import { createAction, Property } from '@activepieces/pieces-framework';
import { HttpMethod } from '@activepieces/pieces-common';
import { idemcoreAuth } from '../auth';
import { idemcoreRequest, parseJson } from '../common/common';

export const createChatCompletion = createAction({
  auth: idemcoreAuth,
  name: 'create_chat_completion',
  displayName: 'Create Chat Completion',
  description: 'Get an AI answer together with a signed receipt that records which model and settings produced it.',
  props: {
    model: Property.Dropdown({
      auth: idemcoreAuth,
      displayName: 'Model',
      description: 'The model that writes the answer.',
      required: true,
      refreshers: [],
      options: async ({ auth }) => {
        if (!auth) return { disabled: true, placeholder: 'Connect your Idemcore account first', options: [] };
        try {
          const apiKey = (auth as any).secret_text ?? (auth as any);
          const res = await idemcoreRequest<{ data: { id: string }[] }>({ apiKey, method: HttpMethod.GET, path: '/v1/models' });
          return { disabled: false, options: (res.data ?? []).map((m) => ({ label: m.id, value: m.id })) };
        } catch {
          return { disabled: true, placeholder: 'Could not load models. Check your API key.', options: [] };
        }
      },
    }),
    prompt: Property.LongText({
      displayName: 'Prompt',
      description: 'The user message.',
      required: true,
    }),
    systemPrompt: Property.LongText({
      displayName: 'System Prompt',
      required: false,
    }),
    maxTokens: Property.Number({
      displayName: 'Max Tokens',
      description: 'Maximum number of tokens in the answer (1 to 2048).',
      required: false,
      defaultValue: 512,
    }),
    privacy: Property.StaticDropdown({
      displayName: 'Privacy',
      description: 'Hash only (default) keeps only salted hashes of the prompt and answer in the receipt. Full stores them with the receipt.',
      required: false,
      defaultValue: 'hash_only',
      options: {
        options: [
          { label: 'Hash only', value: 'hash_only' },
          { label: 'Full', value: 'full' },
        ],
      },
    }),
    tools: Property.Json({
      displayName: 'Tools (optional)',
      description: 'OpenAI-style array of function tools the model may call, e.g. `[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}]`.',
      required: false,
    }),
  },
  async run({ auth, propsValue }) {
    const apiKey = (auth as any).secret_text ?? (auth as any);
    const messages: { role: string; content: string }[] = [];
    if (propsValue.systemPrompt) messages.push({ role: 'system', content: propsValue.systemPrompt });
    messages.push({ role: 'user', content: propsValue.prompt });
    const body: Record<string, unknown> = {
      messages,
      max_tokens: propsValue.maxTokens ?? 512,
      idemcore: { privacy: propsValue.privacy || 'hash_only' },
    };
    if (propsValue.model) body['model'] = propsValue.model;
    const tools = parseJson(propsValue.tools, 'Tools');
    if (Array.isArray(tools) && tools.length) body['tools'] = tools;
    const d = await idemcoreRequest<any>({ apiKey, method: HttpMethod.POST, path: '/v1/chat/completions', body });
    const choice = d?.choices?.[0] ?? {};
    const receipt = d?.idemcore_receipt ?? d?.idemcore?.receipt ?? null;
    return {
      text: choice?.message?.content ?? '',
      tool_calls: choice?.message?.tool_calls ?? null,
      receipt_id: receipt?.receipt_id ?? null,
      receipt,
      salt: d?.idemcore_salt ?? d?.idemcore?.disclosure?.salt ?? null,
      model: d?.model ?? null,
      usage: d?.usage ?? null,
      finish_reason: choice?.finish_reason ?? null,
    };
  },
});
