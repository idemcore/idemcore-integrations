import { createAction, Property } from '@activepieces/pieces-framework';
import { idemcoreAuth } from '../auth';
import { parseJson } from '../common/common';

export const verifyReceiptAction = createAction({
  auth: idemcoreAuth,
  requireAuth: false,
  name: 'verify_receipt',
  displayName: 'Verify Receipt',
  description: 'Check that an Idemcore receipt is genuine and unchanged. Runs inside the flow, needs no API key and is free.',
  props: {
    receipt: Property.Json({
      displayName: 'Receipt',
      description: 'The signed receipt JSON, or an object with a `receipt` field (for example the output of Create Chat Completion or Get Public Share).',
      required: true,
    }),
    outputText: Property.LongText({
      displayName: 'Answer Text',
      description: 'Optional displayed answer text to check against the receipt. Hash-only receipts also need the salt.',
      required: false,
    }),
    salt: Property.ShortText({
      displayName: 'Salt',
      description: 'Disclosure salt returned with a hash-only answer.',
      required: false,
    }),
    logText: Property.LongText({
      displayName: 'Public Token Log',
      description: 'Optional public token log, to also check the token chain.',
      required: false,
    }),
    keys: Property.Json({
      displayName: 'Trusted Keys (JWKS)',
      description: 'Optional JWK or JWKS of trusted signing keys. Default: the bundled Idemcore production public key (live set at https://api.idemcore.net/v1/keys).',
      required: false,
    }),
  },
  async run({ propsValue }) {
    const raw = parseJson(propsValue.receipt, 'Receipt');
    if (!raw || typeof raw !== 'object') throw new Error('Receipt must be a JSON object');
    const receipt = raw.receipt ?? raw.idemcore_receipt ?? raw;
    const logText = propsValue.logText || (typeof raw.log_text === 'string' ? raw.log_text : undefined);
    // The public Idemcore SDK is ESM-only; load it from this CommonJS piece with a dynamic import.
    const { verifyReceipt } = await import('@idemcore/sdk');
    const result: any = await verifyReceipt(receipt, {
      keys: propsValue.keys ? parseJson(propsValue.keys, 'Trusted Keys') : undefined,
      logText: logText || undefined,
      outputText: propsValue.outputText || undefined,
      salt: propsValue.salt || undefined,
    });
    const errors = Object.values(result.levels).flatMap((l: any) => l.errors ?? []);
    return {
      ok: result.ok,
      verdict: result.ok ? 'VERIFIED' : 'FAILED',
      receipt_id: receipt?.receipt_id ?? null,
      model: receipt?.model_id ?? null,
      issued_at: receipt?.issued_at ?? null,
      errors,
      levels: result.levels,
    };
  },
});
