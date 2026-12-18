import { httpClient, HttpMethod } from '@activepieces/pieces-common';

export const BASE_URL = 'https://api.idemcore.net';

export async function idemcoreRequest<T = any>(opts: {
  apiKey?: string;
  method: HttpMethod;
  path: string;
  body?: unknown;
}): Promise<T> {
  const headers: Record<string, string> = { 'Content-Type': 'application/json' };
  if (opts.apiKey) headers['Authorization'] = `Bearer ${opts.apiKey}`;
  const res = await httpClient.sendRequest<T>({
    method: opts.method,
    url: `${BASE_URL}${opts.path}`,
    headers,
    body: opts.body as any,
  });
  return res.body;
}

export function parseJson(value: unknown, label: string): any {
  if (typeof value !== 'string') return value;
  const s = value.trim();
  if (!s) return undefined;
  try {
    return JSON.parse(s);
  } catch {
    throw new Error(`${label} is not valid JSON`);
  }
}
