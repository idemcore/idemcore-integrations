"""Span helpers that record GenAI semantic conventions and Idemcore receipts."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ._otel import get_current_span, make_status
from .receipts import (
    ReceiptVerificationResult,
    compute_receipt_sha256,
    verify_receipt,
)

GEN_AI_SYSTEM = "idemcore"

ATTR_GEN_AI_SYSTEM = "gen_ai.system"
ATTR_GEN_AI_OPERATION_NAME = "gen_ai.operation.name"
ATTR_GEN_AI_REQUEST_MODEL = "gen_ai.request.model"
ATTR_GEN_AI_REQUEST_TEMPERATURE = "gen_ai.request.temperature"
ATTR_GEN_AI_REQUEST_MAX_TOKENS = "gen_ai.request.max_tokens"
ATTR_GEN_AI_RESPONSE_ID = "gen_ai.response.id"
ATTR_GEN_AI_RESPONSE_MODEL = "gen_ai.response.model"
ATTR_GEN_AI_RESPONSE_FINISH_REASONS = "gen_ai.response.finish_reasons"
ATTR_GEN_AI_USAGE_INPUT_TOKENS = "gen_ai.usage.input_tokens"
ATTR_GEN_AI_USAGE_OUTPUT_TOKENS = "gen_ai.usage.output_tokens"
ATTR_SERVER_ADDRESS = "server.address"
ATTR_ERROR_TYPE = "error.type"

ATTR_RECEIPT_PRESENT = "idemcore.receipt.present"
ATTR_RECEIPT_SHA256 = "idemcore.receipt.sha256"
ATTR_RECEIPT_VERIFIED = "idemcore.receipt.verified"
ATTR_RECEIPT_KEY_ID = "idemcore.receipt.key_id"
ATTR_RECEIPT_REASON = "idemcore.receipt.reason"

EVENT_RECEIPT_VERIFICATION_FAILED = "idemcore.receipt.verification_failed"

GEN_AI_ATTRIBUTES: tuple[str, ...] = (
    ATTR_GEN_AI_SYSTEM,
    ATTR_GEN_AI_OPERATION_NAME,
    ATTR_GEN_AI_REQUEST_MODEL,
    ATTR_GEN_AI_REQUEST_TEMPERATURE,
    ATTR_GEN_AI_REQUEST_MAX_TOKENS,
    ATTR_GEN_AI_RESPONSE_ID,
    ATTR_GEN_AI_RESPONSE_MODEL,
    ATTR_GEN_AI_RESPONSE_FINISH_REASONS,
    ATTR_GEN_AI_USAGE_INPUT_TOKENS,
    ATTR_GEN_AI_USAGE_OUTPUT_TOKENS,
)
RECEIPT_ATTRIBUTES: tuple[str, ...] = (
    ATTR_RECEIPT_PRESENT,
    ATTR_RECEIPT_SHA256,
    ATTR_RECEIPT_VERIFIED,
    ATTR_RECEIPT_KEY_ID,
)


def _set(span: Any, key: str, value: Any) -> None:
    if value is None:
        return
    setter = getattr(span, "set_attribute", None)
    if callable(setter):
        setter(key, value)


def set_request_attributes(
    span: Any,
    *,
    model: str,
    temperature: float = 0.0,
    operation: str = "chat",
    max_tokens: int | None = None,
    server_address: str | None = None,
) -> None:
    """Record GenAI request attributes on ``span``."""
    if span is None:
        return
    _set(span, ATTR_GEN_AI_SYSTEM, GEN_AI_SYSTEM)
    _set(span, ATTR_GEN_AI_OPERATION_NAME, operation)
    _set(span, ATTR_GEN_AI_REQUEST_MODEL, model)
    _set(span, ATTR_GEN_AI_REQUEST_TEMPERATURE, float(temperature))
    _set(span, ATTR_GEN_AI_REQUEST_MAX_TOKENS, max_tokens)
    _set(span, ATTR_SERVER_ADDRESS, server_address)


def _as_int(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def set_response_attributes(span: Any, response: Mapping[str, Any] | None) -> None:
    """Record GenAI response attributes (id, model, finish reasons, token usage)."""
    if span is None or not isinstance(response, Mapping):
        return
    if response.get("id") is not None:
        _set(span, ATTR_GEN_AI_RESPONSE_ID, str(response["id"]))
    if response.get("model") is not None:
        _set(span, ATTR_GEN_AI_RESPONSE_MODEL, str(response["model"]))
    choices = response.get("choices")
    if isinstance(choices, list):
        reasons = [
            str(c["finish_reason"])
            for c in choices
            if isinstance(c, Mapping) and c.get("finish_reason") is not None
        ]
        if reasons:
            _set(span, ATTR_GEN_AI_RESPONSE_FINISH_REASONS, reasons)
    usage = response.get("usage")
    if isinstance(usage, Mapping):
        _set(span, ATTR_GEN_AI_USAGE_INPUT_TOKENS, _as_int(usage.get("prompt_tokens")))
        _set(span, ATTR_GEN_AI_USAGE_OUTPUT_TOKENS, _as_int(usage.get("completion_tokens")))


def set_error(span: Any, error_type: str, description: str | None = None) -> None:
    """Mark ``span`` as failed with ``error.type`` and an error status."""
    if span is None:
        return
    _set(span, ATTR_ERROR_TYPE, error_type)
    setter = getattr(span, "set_status", None)
    if callable(setter):
        setter(make_status("ERROR", description))


def record_receipt_on_span(
    span: Any = None,
    receipt: Mapping[str, Any] | None = None,
    *,
    receipt_sha256: str | None = None,
    public_key: Any = None,
    verify: bool = True,
    strict: bool = False,
    verification: ReceiptVerificationResult | None = None,
) -> ReceiptVerificationResult:
    """Record Idemcore receipt attributes on ``span`` and emit a failure event.

    Sets ``idemcore.receipt.present``, ``idemcore.receipt.sha256``,
    ``idemcore.receipt.verified`` and ``idemcore.receipt.key_id``. When
    verification is enabled and the receipt is missing, malformed, or tampered,
    the span gets an ``idemcore.receipt.verification_failed`` event; with
    ``strict=True`` the span status is also set to error.

    When ``span`` is ``None``, the current OpenTelemetry span is used.
    The receipt signature, public key, and any secret values are never written
    to the span.
    """
    if span is None:
        span = get_current_span()

    present = isinstance(receipt, Mapping) and bool(receipt)
    if verification is None:
        if verify:
            verification = verify_receipt(
                receipt if present else None,
                public_key=public_key,
                expected_sha256=receipt_sha256,
            )
        else:
            verification = ReceiptVerificationResult(
                valid=False,
                reason="not_verified",
                receipt_sha256=compute_receipt_sha256(receipt) if present else None,
                key_id=(
                    str(receipt.get("key_id") or receipt.get("kid"))
                    if present and (receipt.get("key_id") or receipt.get("kid")) is not None
                    else None
                ),
            )

    if span is not None:
        _set(span, ATTR_RECEIPT_PRESENT, bool(present))
        digest = verification.receipt_sha256
        if digest is None and present:
            digest = compute_receipt_sha256(receipt)  # type: ignore[arg-type]
        _set(span, ATTR_RECEIPT_SHA256, digest)
        if verify:
            _set(span, ATTR_RECEIPT_VERIFIED, bool(verification.valid))
        _set(span, ATTR_RECEIPT_KEY_ID, verification.key_id)

        if verify and not verification.valid:
            event_attrs: dict[str, Any] = {
                ATTR_RECEIPT_PRESENT: bool(present),
                ATTR_RECEIPT_REASON: verification.reason,
            }
            if digest is not None:
                event_attrs[ATTR_RECEIPT_SHA256] = digest
            if verification.key_id is not None:
                event_attrs[ATTR_RECEIPT_KEY_ID] = verification.key_id
            add_event = getattr(span, "add_event", None)
            if callable(add_event):
                add_event(EVENT_RECEIPT_VERIFICATION_FAILED, event_attrs)
            if strict:
                set_error(span, "receipt_verification_failed", verification.reason)

    return verification


__all__ = [
    "ATTR_ERROR_TYPE",
    "ATTR_GEN_AI_OPERATION_NAME",
    "ATTR_GEN_AI_REQUEST_MAX_TOKENS",
    "ATTR_GEN_AI_REQUEST_MODEL",
    "ATTR_GEN_AI_REQUEST_TEMPERATURE",
    "ATTR_GEN_AI_RESPONSE_FINISH_REASONS",
    "ATTR_GEN_AI_RESPONSE_ID",
    "ATTR_GEN_AI_RESPONSE_MODEL",
    "ATTR_GEN_AI_SYSTEM",
    "ATTR_GEN_AI_USAGE_INPUT_TOKENS",
    "ATTR_GEN_AI_USAGE_OUTPUT_TOKENS",
    "ATTR_RECEIPT_KEY_ID",
    "ATTR_RECEIPT_PRESENT",
    "ATTR_RECEIPT_REASON",
    "ATTR_RECEIPT_SHA256",
    "ATTR_RECEIPT_VERIFIED",
    "ATTR_SERVER_ADDRESS",
    "EVENT_RECEIPT_VERIFICATION_FAILED",
    "GEN_AI_ATTRIBUTES",
    "GEN_AI_SYSTEM",
    "RECEIPT_ATTRIBUTES",
    "record_receipt_on_span",
    "set_error",
    "set_request_attributes",
    "set_response_attributes",
]
