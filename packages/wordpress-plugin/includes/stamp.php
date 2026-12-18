<?php
/**
 * Receipt badge HTML helpers.
 *
 * @package Idemcore_Receipt_Stamp
 * @license GPL-2.0-or-later
 */

if ( ! defined( 'ABSPATH' ) ) {
	exit;
}

/**
 * Build a public share URL from a share id.
 *
 * @param string $share Share identifier (rshare_ plus 32 hexadecimal digits).
 * @return string Empty string when the share id is not valid.
 */
function idemcore_public_share_url( $share ) {
	$share = trim( (string) $share );
	if ( preg_match( '/^rshare_[0-9a-f]{32}$/i', $share ) ) {
		return 'https://api.idemcore.net/v1/public/receipts/' . strtolower( $share );
	}
	return '';
}

/**
 * Allowed HTML tags for the receipt badge.
 *
 * @return array
 */
function idemcore_receipt_badge_allowed_html() {
	return array(
		'aside'  => array(
			'class'           => true,
			'data-receipt-id' => true,
		),
		'strong' => array(),
		'span'   => array(
			'class' => true,
		),
		'a'      => array(
			'class'  => true,
			'href'   => true,
			'rel'    => true,
			'target' => true,
		),
	);
}

/**
 * Render the receipt badge markup. Every dynamic value is escaped.
 *
 * @param array $atts {
 *     @type string $id     Receipt id.
 *     @type string $share  Public share id.
 *     @type string $model  Model name.
 *     @type string $issued Issue timestamp.
 *     @type string $link   Optional verify URL (overrides share).
 * }
 * @return string
 */
function idemcore_receipt_badge_html( $atts ) {
	$id     = isset( $atts['id'] ) ? (string) $atts['id'] : '';
	$share  = isset( $atts['share'] ) ? (string) $atts['share'] : '';
	$model  = isset( $atts['model'] ) ? (string) $atts['model'] : '';
	$issued = isset( $atts['issued'] ) ? (string) $atts['issued'] : '';
	$link   = isset( $atts['link'] ) ? (string) $atts['link'] : '';

	if ( ! $link ) {
		$link = idemcore_public_share_url( $share );
	}

	$html  = '<aside class="idemcore-receipt-badge" data-receipt-id="' . esc_attr( $id ) . '">';
	$html .= '<strong>' . esc_html__( 'AI content with verifiable receipt', 'idemcore-receipt-stamp' ) . '</strong>';

	if ( $id ) {
		$html .= '<span class="idemcore-receipt-id">' . sprintf(
			/* translators: %s: receipt identifier */
			esc_html__( 'Receipt: %s', 'idemcore-receipt-stamp' ),
			esc_html( $id )
		) . '</span>';
	}

	if ( $model ) {
		$html .= '<span class="idemcore-receipt-model">' . sprintf(
			/* translators: %s: model name */
			esc_html__( 'Model: %s', 'idemcore-receipt-stamp' ),
			esc_html( $model )
		) . '</span>';
	}

	if ( $issued ) {
		$html .= '<span class="idemcore-receipt-issued">' . sprintf(
			/* translators: %s: issue timestamp */
			esc_html__( 'Issued: %s', 'idemcore-receipt-stamp' ),
			esc_html( $issued )
		) . '</span>';
	}

	if ( $link ) {
		$html .= '<a class="idemcore-receipt-verify" href="' . esc_url( $link ) . '" rel="noopener noreferrer">' . esc_html__( 'Verify receipt', 'idemcore-receipt-stamp' ) . '</a>';
	} else {
		$html .= '<span class="idemcore-receipt-verify">' . esc_html__( 'Verify with the Idemcore extension or the open verifier.', 'idemcore-receipt-stamp' ) . '</span>';
	}

	$html .= '</aside>';
	return $html;
}
