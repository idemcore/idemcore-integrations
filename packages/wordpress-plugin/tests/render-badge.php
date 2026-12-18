<?php
/**
 * Test harness for badge HTML (not shipped in the release zip).
 *
 * @package Idemcore_Receipt_Stamp
 */

function esc_html( $s ) {
	return htmlspecialchars( (string) $s, ENT_QUOTES, 'UTF-8' );
}
function esc_attr( $s ) {
	return htmlspecialchars( (string) $s, ENT_QUOTES, 'UTF-8' );
}
function esc_url( $s ) {
	return htmlspecialchars( (string) $s, ENT_QUOTES, 'UTF-8' );
}
function esc_html__( $s, $domain = '' ) {
	unset( $domain );
	return esc_html( $s );
}

define( 'ABSPATH', __DIR__ . '/' );
require __DIR__ . '/../includes/stamp.php';

$atts = json_decode( $argv[1] ?? '{}', true );
if ( ! is_array( $atts ) ) {
	$atts = array();
}
echo idemcore_receipt_badge_html( $atts );
