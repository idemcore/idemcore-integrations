<?php
/**
 * Server-side render for the receipt badge block.
 *
 * @package Idemcore_Receipt_Stamp
 * @license GPL-2.0-or-later
 */

if ( ! defined( 'ABSPATH' ) ) {
	exit;
}

$idemcore_receipt_atts = array(
	'id'     => isset( $attributes['receiptId'] ) ? sanitize_text_field( (string) $attributes['receiptId'] ) : '',
	'share'  => isset( $attributes['shareId'] ) ? sanitize_text_field( (string) $attributes['shareId'] ) : '',
	'model'  => isset( $attributes['model'] ) ? sanitize_text_field( (string) $attributes['model'] ) : '',
	'issued' => isset( $attributes['issuedAt'] ) ? sanitize_text_field( (string) $attributes['issuedAt'] ) : '',
	'link'   => isset( $attributes['link'] ) ? esc_url_raw( (string) $attributes['link'] ) : '',
);

wp_enqueue_style( 'idemcore-receipt-stamp' );

echo wp_kses( idemcore_receipt_badge_html( $idemcore_receipt_atts ), idemcore_receipt_badge_allowed_html() );
