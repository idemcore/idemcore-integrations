import { createPiece } from '@activepieces/pieces-framework';
import { PieceCategory } from '@activepieces/shared';
import { createCustomApiCallAction } from '@activepieces/pieces-common';
import { idemcoreAuth } from './lib/auth';
import { BASE_URL } from './lib/common/common';
import { createChatCompletion } from './lib/actions/create-chat-completion';
import { verifyReceiptAction } from './lib/actions/verify-receipt';
import { getPublicShare } from './lib/actions/get-public-share';

export const idemcore = createPiece({
  displayName: 'Idemcore',
  description: 'AI answers with a signed receipt for every response, and free checks that a receipt is genuine and unchanged.',
  auth: idemcoreAuth,
  minimumSupportedRelease: '0.36.1',
  logoUrl: 'https://idemcore.net/icon-512.png',
  categories: [PieceCategory.ARTIFICIAL_INTELLIGENCE],
  authors: ['idemcore'],
  actions: [
    createChatCompletion,
    verifyReceiptAction,
    getPublicShare,
    createCustomApiCallAction({
      auth: idemcoreAuth,
      baseUrl: () => `${BASE_URL}/v1`,
      authMapping: async (auth) => ({
        Authorization: `Bearer ${(auth as any).secret_text ?? auth}`,
      }),
    }),
  ],
  triggers: [],
});
