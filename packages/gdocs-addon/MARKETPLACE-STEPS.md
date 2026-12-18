# Google Workspace Marketplace — remaining steps (all in the browser, signed in as the script owner)

State checked 20 Nov 2026 ~19:00 (UTC+7):
- Apps Script project and listing deployment recorded in the private run notes (not in this repository).
- Cloud project: the add-on project linked to the script (id and number kept in the private run notes).
- Scopes: documents.currentonly, script.external_request, script.locale (no restricted scopes, so no security assessment).
- Listing copy and images: listing/ (listing-text.md, icon-32.png, icon-128.png, card-banner.png, screenshot-01-overview.png).

1. Link script to the Cloud project
   https://script.google.com/home (open the add-on project) > Project Settings
   Google Cloud Platform (GCP) Project > Change project > the add-on project number (skip if it already shows it).
2. Google Auth Platform (OAuth consent)
   Branding: https://console.cloud.google.com/auth/branding?project=<add-on project id>
     App name "Idemcore Receipt Stamp", support email the published Idemcore support address, logo icon-128.png,
     home https://idemcore.net, privacy https://idemcore.net/privacy, terms https://idemcore.net/terms, authorized domain idemcore.net.
   Data access: https://console.cloud.google.com/auth/scopes?project=<add-on project id>  (add the 3 scopes above)
   Audience: https://console.cloud.google.com/auth/audience?project=<add-on project id>  User type External > Publish app (In production).
   If Google asks to verify idemcore.net ownership: Search Console gives a TXT value; the agent can add it on Cloudflare.
3. Enable the Marketplace SDK
   https://console.cloud.google.com/apis/library/appsmarket-component.googleapis.com?project=<add-on project id>
4. App Configuration
   https://console.cloud.google.com/apis/api/appsmarket-component.googleapis.com/googleapps_sdk?project=<add-on project id>
   Visibility Public; Installation: Individual + Admin install; App integration: Google Workspace add-on > Deploy using Apps Script deployment ID (above);
   OAuth scopes: the 3 above; developer name MATEIAM COMPANY LIMITED, developer website https://idemcore.net, developer email dev@idemcore.net.
5. Store Listing
   https://console.cloud.google.com/apis/api/appsmarket-component.googleapis.com/googleapps_sdk_publish?project=<add-on project id>
   Copy from listing/listing-text.md; category Productivity; pricing Free; support/help/terms/privacy URLs from listing-text.md.
   Trader status: Trader. Business name MATEIAM COMPANY LIMITED, address Ho Chi Minh City (Address 1 and City), email dev@idemcore.net, phone: Don.
6. Submit for review (Publish). Google reviews the listing (usually days to a few weeks); the decision email goes to the developer account.
