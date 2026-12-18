<?php
/**
 * Plugin Name:       Idemcore Receipt Stamp
 * Description:       Stamp AI content with a verifiable receipt id and a verification badge.
 * Version:           0.1.0
 * Requires at least: 6.4
 * Requires PHP:      7.4
 * Author:            Idemcore
 * Author URI:        https://idemcore.net
 * License:           GPL-2.0-or-later
 * License URI:       https://www.gnu.org/licenses/gpl-2.0.html
 * Text Domain:       idemcore-receipt-stamp
 *
 * @package Idemcore_Receipt_Stamp
 */

if ( ! defined( 'ABSPATH' ) ) {
	exit;
}

define( 'IDEMCORE_RECEIPT_STAMP_VERSION', '0.1.0' );
define( 'IDEMCORE_RECEIPT_STAMP_FILE', __FILE__ );

require_once __DIR__ . '/includes/stamp.php';

/**
 * Register the receipt badge block and the front-end stylesheet.
 */
function idemcore_receipt_stamp_register_block() {
	wp_register_style(
		'idemcore-receipt-stamp',
		plugins_url( 'assets/stamp.css', IDEMCORE_RECEIPT_STAMP_FILE ),
		array(),
		IDEMCORE_RECEIPT_STAMP_VERSION
	);

	register_block_type(
		__DIR__ . '/blocks/receipt-badge',
		array(
			'style_handles' => array( 'idemcore-receipt-stamp' ),
		)
	);
}
add_action( 'init', 'idemcore_receipt_stamp_register_block' );

/**
 * Render the [idemcore_receipt] shortcode.
 *
 * @param array|string $atts Shortcode attributes.
 * @return string
 */
function idemcore_receipt_shortcode( $atts ) {
	$atts = shortcode_atts(
		array(
			'id'     => '',
			'share'  => '',
			'model'  => '',
			'issued' => '',
			'link'   => '',
		),
		$atts,
		'idemcore_receipt'
	);

	$atts['id']     = sanitize_text_field( $atts['id'] );
	$atts['share']  = sanitize_text_field( $atts['share'] );
	$atts['model']  = sanitize_text_field( $atts['model'] );
	$atts['issued'] = sanitize_text_field( $atts['issued'] );
	$atts['link']   = esc_url_raw( $atts['link'] );

	wp_enqueue_style( 'idemcore-receipt-stamp' );

	return idemcore_receipt_badge_html( $atts );
}
add_shortcode( 'idemcore_receipt', 'idemcore_receipt_shortcode' );
