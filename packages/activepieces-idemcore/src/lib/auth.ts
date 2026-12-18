import { PieceAuth } from '@activepieces/pieces-framework';
import { HttpMethod } from '@activepieces/pieces-common';
import { idemcoreRequest } from './common/common';

export const idemcoreAuth = PieceAuth.SecretText({
  displayName: 'API Key',
  description: `Sign in at https://idemcore.net, open the API keys page and create a key.

Only **Create Chat Completion** uses the key. **Verify Receipt** and **Get Public Share** work without one.`,
  required: true,
  validate: async ({ auth }) => {
    try {
      await idemcoreRequest({ apiKey: auth, method: HttpMethod.GET, path: '/v1/models' });
      return { valid: true };
    } catch {
      return { valid: false, error: 'Invalid API key, or api.idemcore.net could not be reached.' };
    }
  },
});
