=== Idemcore Receipt Stamp ===
Contributors: idemcore
Tags: ai, receipt, verification, badge, content
Requires at least: 6.4
Tested up to: 7.2
Stable tag: 0.1.0
Requires PHP: 7.4
License: GPLv2 or later
License URI: https://www.gnu.org/licenses/gpl-2.0.html

Stamp AI content in a post or page with a verifiable receipt id and a verification badge.

== Description ==

Idemcore Receipt Stamp lets you mark AI-assisted content with a signed receipt id so readers can check it themselves.

Add the badge with the `[idemcore_receipt]` shortcode or the Idemcore Receipt Badge block. The badge shows:

* The receipt id
* The model name (optional)
* The issue time (optional)
* A **Verify receipt** link

When you provide a public share id (`rshare_` followed by 32 hexadecimal digits), the verify link points to:

`https://api.idemcore.net/v1/public/receipts/rshare_…`

The plugin does not ship an API key and does not run a model. Checking the signature happens when the reader opens the public share link, or uses the Idemcore browser extension or the open verifier.

== Installation ==

1. Upload the `idemcore-receipt-stamp` folder to the `/wp-content/plugins/` directory, or install the zip from Plugins → Add New → Upload Plugin.
2. Activate Idemcore Receipt Stamp through the Plugins screen.
3. In a post or page, insert the Idemcore Receipt Badge block, or add the shortcode: `[idemcore_receipt id="rcpt_…" share="rshare_…" model="…" issued="…"]`

== Frequently Asked Questions ==

= Does this plugin need an API key? =

No. The plugin only displays the receipt id and a verify link that you provide.

= What does the share attribute do? =

If `share` is a public share id of the form `rshare_` plus 32 hexadecimal digits, the badge links to the public receipt page. You can also set `link` to a full URL instead.

= Does the plugin check the receipt itself? =

No. The reader checks the receipt by following the verify link, or by using the Idemcore browser extension or the open verifier.

== Changelog ==

= 0.1.0 =
* Initial release: shortcode and Gutenberg block for a receipt badge.

== Upgrade Notice ==

= 0.1.0 =
Initial release.
