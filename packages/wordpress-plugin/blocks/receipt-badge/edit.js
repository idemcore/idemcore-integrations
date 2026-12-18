/**
 * Editor UI for the Idemcore Receipt Badge block.
 *
 * @package Idemcore_Receipt_Stamp
 * @license GPL-2.0-or-later
 */
(function () {
  var el = wp.element.createElement;
  var InspectorControls = wp.blockEditor.InspectorControls;
  var TextControl = wp.components.TextControl;
  var PanelBody = wp.components.PanelBody;
  var __ = wp.i18n.__;

  wp.blocks.registerBlockType("idemcore/receipt-badge", {
    edit: function (props) {
      var a = props.attributes;
      return el(
        "div",
        {},
        el(
          InspectorControls,
          {},
          el(
            PanelBody,
            { title: __("Receipt", "idemcore-receipt-stamp") },
            el(TextControl, {
              label: __("Receipt id", "idemcore-receipt-stamp"),
              value: a.receiptId,
              onChange: function (v) {
                props.setAttributes({ receiptId: v });
              },
            }),
            el(TextControl, {
              label: __("Public share id", "idemcore-receipt-stamp"),
              value: a.shareId,
              onChange: function (v) {
                props.setAttributes({ shareId: v });
              },
            }),
            el(TextControl, {
              label: __("Model", "idemcore-receipt-stamp"),
              value: a.model,
              onChange: function (v) {
                props.setAttributes({ model: v });
              },
            }),
            el(TextControl, {
              label: __("Issued at", "idemcore-receipt-stamp"),
              value: a.issuedAt,
              onChange: function (v) {
                props.setAttributes({ issuedAt: v });
              },
            }),
            el(TextControl, {
              label: __("Verify link", "idemcore-receipt-stamp"),
              value: a.link,
              onChange: function (v) {
                props.setAttributes({ link: v });
              },
            })
          )
        ),
        el(
          "aside",
          { className: "idemcore-receipt-badge" },
          el("strong", {}, __("AI content with verifiable receipt", "idemcore-receipt-stamp")),
          a.receiptId
            ? el(
                "div",
                {},
                __("Receipt:", "idemcore-receipt-stamp") + " " + a.receiptId
              )
            : null
        )
      );
    },
  });
})();
