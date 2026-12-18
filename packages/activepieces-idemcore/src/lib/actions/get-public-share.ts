import { createAction, Property } from '@activepieces/pieces-framework';
import { HttpMethod } from '@activepieces/pieces-common';
import { idemcoreAuth } from '../auth';
import { idemcoreRequest } from '../common/common';

export const getPublicShare = createAction({
  auth: idemcoreAuth,
  requireAuth: false,
  name: 'get_public_share',
  displayName: 'Get Public Share',
  description: 'Retrieve a receipt that its owner chose to share publicly, with its public token log. Needs no API key.',
  props: {
    shareId: Property.ShortText({
      displayName: 'Public Share ID',
      description: 'Starts with `rshare_`.',
      required: true,
    }),
  },
  async run({ propsValue }) {
    const id = propsValue.shareId.trim();
    return idemcoreRequest({ method: HttpMethod.GET, path: `/v1/public/receipts/${encodeURIComponent(id)}` });
  },
});
