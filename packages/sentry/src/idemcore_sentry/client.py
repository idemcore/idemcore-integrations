"""Idemcore Sentry AI monitoring clients with signed receipt verification."""

from __future__ import annotations

import asyncio
import contextlib
import copy
import inspect
import json
import os
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Self

from ._http import (
    HttpResponse,
    TransportError,
    coerce_response,
    encode_json,
    urllib_transport,
)
from ._sentry import (
    BREADCRUMB_CATEGORY,
    CONTEXT_NAME,
    GEN_AI_SYSTEM,
    SPAN_OP,
    FallbackSentryHub,
    FallbackSentrySpan,
    NoOpSentryHub,
)
from .receipts import (
    ReceiptLedger,
    ReceiptVerificationResult,
    compute_receipt_sha256,
    extract_receipt,
    verify_receipt,
)
from .redaction import (
    KEY_RECEIPT_REASON,
    KEY_RECEIPT_SHA256,
    KEY_RECEIPT_VERIFIED,
    SCORE_RECEIPT_VERIFIED,
    canonical_payload_path,
    payload_receipt,
    receipt_metadata,
    sanitize_metadata,
    secrets_scrubber,
)

DEFAULT_BASE_URL = "https://api.idemcore.net/v1"
DEFAULT_MODEL = "qwen3-30b-a3b-fp8"
SUPPORTED_MODELS: tuple[str, ...] = (
    "qwen3-30b-a3b-fp8",
    "qwen3-coder-30b-a3b-fp8",
    "qwen3-vl-30b-a3b-fp8",
)
IDEMCORE_ENV_KEY = "IDEMCORE_API_KEY"
IDEMCORE_ENV_BASE_URL = "IDEMCORE_BASE_URL"
SENTRY_ENV_DSN = "SENTRY_DSN"
DETERMINISTIC_TEMPERATURE = 0.0
DEFAULT_TIMEOUT = 120.0
DEFAULT_MAX_RETRIES = 2
DEFAULT_SPAN_NAME = SPAN_OP
PACKAGE_VERSION = "0.1.0"
PRIVACY_REDACTED = "[redacted]"

KEY_RECEIPT_ID = "idemcore.receipt.id"
KEY_RECEIPT_ID_ALIAS = "receipt_id"
KEY_CHAIN_DIGEST = "chain_digest"
KEY_MODEL = "model"
KEY_VERIFIED = "verified"
KEY_PROVIDER = "model_provider"
KEY_INPUT = "idemcore.input"
KEY_OUTPUT = "idemcore.output"
KEY_ERROR_TYPE = "idemcore.error.type"
GEN_AI_SYSTEM_KEY = "gen_ai.system"
GEN_AI_OPERATION_KEY = "gen_ai.operation.name"
GEN_AI_REQUEST_MODEL_KEY = "gen_ai.request.model"
GEN_AI_RESPONSE_MODEL_KEY = "gen_ai.response.model"
GEN_AI_USAGE_INPUT_KEY = "gen_ai.usage.input_tokens"
GEN_AI_USAGE_OUTPUT_KEY = "gen_ai.usage.output_tokens"
GEN_AI_USAGE_TOTAL_KEY = "gen_ai.usage.total_tokens"
STATUS_OK = "ok"
STATUS_INTERNAL_ERROR = "internal_error"
STATUS_DATA_LOSS = "data_loss"

_RETRY_STATUS = frozenset({408, 409, 429, 500, 502, 503, 504})
_RESERVED_BODY_KEYS = frozenset({"temperature", "model", "messages", "stream"})
_RECEIPT_ID_FIELDS = ("receipt_id", "id")


class IdemcoreError(RuntimeError):
    """Base error raised by idemcore-sentry."""


class IdemcoreConfigError(IdemcoreError):
    """Raised when configuration such as the API key, model, or temperature is invalid."""


class IdemcoreAPIError(IdemcoreError):
    """Raised when the Idemcore API returns an error or an unusable response."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class IdemcoreReceiptError(IdemcoreError):
    """Raised in strict mode when a receipt is missing, malformed, or fails verification."""

    def __init__(self, message: str, verification: ReceiptVerificationResult | None = None) -> None:
        super().__init__(message)
        self.verification = verification


@dataclass
class ChatResult:
    """Result of one Idemcore chat completion with its receipt proof and span record."""

    content: str
    model: str
    response_id: str | None
    finish_reason: str | None
    usage: dict[str, Any] | None
    receipt: dict[str, Any] | None = field(repr=False)
    receipt_sha256: str | None
    verification: ReceiptVerificationResult
    status_code: int = 200
    messages: list[dict[str, Any]] = field(default_factory=list, repr=False)
    raw: dict[str, Any] = field(default_factory=dict, repr=False)
    span: dict[str, Any] = field(default_factory=dict, repr=False)

    @property
    def receipt_verified(self) -> bool:
        """True when the receipt passed offline Ed25519 verification."""
        return bool(self.verification.valid)

    @property
    def verified(self) -> bool:
        return bool(self.verification.valid)

    @property
    def key_id(self) -> str | None:
        return self.verification.key_id

    @property
    def metadata(self) -> dict[str, Any]:
        """Span metadata written for this completion (empty when no span was recorded)."""
        meta = self.span.get("metadata") if isinstance(self.span, Mapping) else None
        return copy.deepcopy(dict(meta)) if isinstance(meta, Mapping) else {}


def _content_to_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping) and item.get("type", "text") == "text":
                parts.append(str(item.get("text", "")))
        return "".join(parts)
    return str(content)


def _normalize_messages(
    messages: str | Mapping[str, Any] | Sequence[Any] | None,
    prompt: Any = None,
    system_prompt: str | None = None,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if system_prompt:
        out.append({"role": "system", "content": system_prompt})
    source: Any = messages if messages else prompt
    if source is None:
        raise IdemcoreConfigError("A prompt or messages argument is required.")
    if isinstance(source, str):
        out.append({"role": "user", "content": source})
        return out
    if isinstance(source, Mapping):
        out.append(
            {
                "role": str(source.get("role") or "user"),
                "content": _content_to_text(source.get("content")),
            }
        )
        return out
    for message in source:
        if isinstance(message, str):
            out.append({"role": "user", "content": message})
        elif isinstance(message, Mapping):
            out.append(
                {
                    "role": str(message.get("role") or "user"),
                    "content": _content_to_text(message.get("content")),
                }
            )
        else:
            raise IdemcoreConfigError(f"Unsupported message entry: {type(message).__name__}")
    if not out:
        raise IdemcoreConfigError("At least one message is required.")
    return out


def _output_choices(data: Mapping[str, Any], content: str) -> list[dict[str, Any]]:
    choices = data.get("choices")
    out: list[dict[str, Any]] = []
    if isinstance(choices, list):
        for choice in choices:
            if not isinstance(choice, Mapping):
                continue
            message = choice.get("message")
            role = "assistant"
            text = content
            if isinstance(message, Mapping):
                role = str(message.get("role") or "assistant")
                text = _content_to_text(message.get("content"))
            elif "text" in choice:
                text = _content_to_text(choice.get("text"))
            out.append({"role": role, "content": text})
    if not out:
        out.append({"role": "assistant", "content": content})
    return out


def _messages_as_input(messages: Any) -> Any:
    """Convert chat messages to the input format [{"role", "content"}]."""
    if isinstance(messages, list):
        return [
            {"role": str(m.get("role", "user")), "content": _content_to_text(m.get("content"))}
            if isinstance(m, Mapping)
            else {"role": "user", "content": str(m)}
            for m in messages
        ]
    return messages


def _receipt_field(receipt: Any, names: Sequence[str]) -> Any:
    if isinstance(receipt, Mapping):
        for name in names:
            value = receipt.get(name)
            if value is not None and not isinstance(value, (Mapping, list)):
                return value
    return None


def _usage_value(usage: Any, names: Sequence[str]) -> int | None:
    if isinstance(usage, Mapping):
        for name in names:
            value = usage.get(name)
            if isinstance(value, bool):
                continue
            if isinstance(value, int):
                return value
            if isinstance(value, float) and value.is_integer():
                return int(value)
    return None


def build_span_record(
    receipt: Mapping[str, Any] | None,
    verification: ReceiptVerificationResult,
    *,
    receipt_sha256: str | None = None,
    model: str | None = None,
    request_model: str | None = None,
    usage: Mapping[str, Any] | None = None,
    input_data: Any = None,
    output_data: Any = None,
    privacy_mode: bool = False,
    attach_receipt: bool = False,
    metadata: Mapping[str, Any] | None = None,
    tags: Mapping[str, Any] | None = None,
    secrets: Any = None,
    error_type: str | None = None,
) -> dict[str, Any]:
    """Build the redacted Sentry GenAI span record (data, tags, breadcrumb, context).

    Span data carries gen_ai.system ("idemcore"), gen_ai.operation.name ("chat"),
    gen_ai.request.model, gen_ai.response.model, gen_ai.usage.* token counts,
    idemcore.receipt.present, .sha256, .verified, .key_id, idemcore.receipt.id /
    receipt_id, chain_digest (when the receipt has one), model, verified, and
    idemcore.receipt.reason on failure. Tags mirror the receipt fields as
    strings. The breadcrumb uses category "gen_ai.idemcore" and the structured
    context is written as "idemcore_receipt". With privacy_mode=True the input
    and output content is replaced by "[redacted]" while receipt hashes,
    proofs, and the verification status stay.
    """
    scrub = secrets_scrubber(secrets)
    present = isinstance(receipt, Mapping) and bool(receipt)
    meta = receipt_metadata(receipt, verification, receipt_sha256=receipt_sha256)
    verified = bool(meta.get(KEY_RECEIPT_VERIFIED))
    extra: dict[str, Any] = dict(metadata) if metadata else {}
    cleaned_extra = sanitize_metadata(extra, drop_signature=True, scrub=scrub)
    span_meta: dict[str, Any] = dict(cleaned_extra) if isinstance(cleaned_extra, dict) else {}
    span_meta.update(meta)
    receipt_id = _receipt_field(receipt, _RECEIPT_ID_FIELDS)
    if present and receipt_id is not None:
        rid = sanitize_metadata(str(receipt_id), scrub=scrub)
        span_meta[KEY_RECEIPT_ID] = rid
        span_meta[KEY_RECEIPT_ID_ALIAS] = rid
    chain = _receipt_field(receipt, ("chain_digest",))
    if present and chain is not None:
        span_meta[KEY_CHAIN_DIGEST] = sanitize_metadata(str(chain), scrub=scrub)
    response_model = model if model is not None else _receipt_field(receipt, ("model",))
    span_meta[KEY_MODEL] = str(response_model) if response_model is not None else ""
    span_meta[KEY_VERIFIED] = verified
    span_meta[KEY_PROVIDER] = GEN_AI_SYSTEM
    score = 1.0 if verified else 0.0
    span_meta[SCORE_RECEIPT_VERIFIED] = score

    if attach_receipt and present:
        digest = meta.get(KEY_RECEIPT_SHA256) or compute_receipt_sha256(receipt)  # type: ignore[arg-type]
        path = canonical_payload_path(str(digest))
        if path is not None:
            span_meta[path] = payload_receipt(receipt)  # type: ignore[arg-type]

    cleaned_meta = sanitize_metadata(span_meta, drop_signature=True, scrub=scrub)
    cleaned_meta = cleaned_meta if isinstance(cleaned_meta, dict) else {}

    if privacy_mode:
        span_input: Any = PRIVACY_REDACTED if input_data is not None else None
        span_output: Any = PRIVACY_REDACTED if output_data is not None else None
    else:
        span_input = (
            sanitize_metadata(copy.deepcopy(input_data), scrub=scrub)
            if input_data is not None
            else None
        )
        span_output = (
            sanitize_metadata(copy.deepcopy(output_data), scrub=scrub)
            if output_data is not None
            else None
        )

    req_model = request_model if request_model is not None else cleaned_meta.get(KEY_MODEL, "")
    data: dict[str, Any] = {
        GEN_AI_SYSTEM_KEY: GEN_AI_SYSTEM,
        GEN_AI_OPERATION_KEY: "chat",
        GEN_AI_REQUEST_MODEL_KEY: str(req_model or ""),
        GEN_AI_RESPONSE_MODEL_KEY: str(cleaned_meta.get(KEY_MODEL, "") or ""),
    }
    usage_fields = (
        (GEN_AI_USAGE_INPUT_KEY, ("prompt_tokens", "input_tokens")),
        (GEN_AI_USAGE_OUTPUT_KEY, ("completion_tokens", "output_tokens")),
        (GEN_AI_USAGE_TOTAL_KEY, ("total_tokens",)),
    )
    for key, names in usage_fields:
        value = _usage_value(usage, names)
        if value is not None:
            data[key] = value
    data.update(cleaned_meta)
    if span_input is not None:
        data[KEY_INPUT] = (
            span_input
            if isinstance(span_input, str)
            else json.dumps(span_input, ensure_ascii=False, default=str)
        )
    if span_output is not None:
        data[KEY_OUTPUT] = (
            span_output
            if isinstance(span_output, str)
            else json.dumps(span_output, ensure_ascii=False, default=str)
        )
    if error_type:
        data[KEY_ERROR_TYPE] = str(error_type)

    span_tags: dict[str, str] = {}
    if tags:
        cleaned_tags = sanitize_metadata(dict(tags), drop_signature=True, scrub=scrub)
        if isinstance(cleaned_tags, dict):
            span_tags.update({k: _tag_value(v) for k, v in cleaned_tags.items()})
    span_tags[GEN_AI_SYSTEM_KEY] = GEN_AI_SYSTEM
    for key, value in cleaned_meta.items():
        if key.startswith("receipts/") or isinstance(value, (Mapping, list)):
            continue
        if key in (SCORE_RECEIPT_VERIFIED,):
            continue
        span_tags[f"idemcore.{key}" if key in (KEY_MODEL, KEY_VERIFIED) else key] = _tag_value(
            value
        )

    if error_type:
        status = STATUS_INTERNAL_ERROR
    elif verified:
        status = STATUS_OK
    else:
        status = STATUS_DATA_LOSS if present else STATUS_INTERNAL_ERROR

    if error_type:
        level = "error"
    elif verified:
        level = "info"
    else:
        level = "warning"
    crumb_data = {
        k: v
        for k, v in data.items()
        if k not in (KEY_INPUT, KEY_OUTPUT) and not isinstance(v, (Mapping, list))
    }
    breadcrumb = {
        "category": BREADCRUMB_CATEGORY,
        "type": "info" if level == "info" else "error",
        "level": level,
        "message": (
            f"Idemcore chat {cleaned_meta.get(KEY_MODEL, '')}: receipt "
            + ("verified" if verified else "not verified")
            + (f" ({error_type})" if error_type else "")
        ),
        "data": crumb_data,
    }

    context: dict[str, Any] = {}
    for key, value in cleaned_meta.items():
        context[key] = copy.deepcopy(value)
    for key in (
        GEN_AI_SYSTEM_KEY,
        GEN_AI_OPERATION_KEY,
        GEN_AI_REQUEST_MODEL_KEY,
        GEN_AI_RESPONSE_MODEL_KEY,
        GEN_AI_USAGE_INPUT_KEY,
        GEN_AI_USAGE_OUTPUT_KEY,
        GEN_AI_USAGE_TOTAL_KEY,
        KEY_ERROR_TYPE,
    ):
        if key in data:
            context[key] = data[key]
    context["status"] = status

    return {
        "op": SPAN_OP,
        "name": f"chat {cleaned_meta.get(KEY_MODEL, '')}".strip(),
        "model_name": cleaned_meta.get(KEY_MODEL, ""),
        "model_provider": GEN_AI_SYSTEM,
        "input_data": span_input,
        "output_data": span_output,
        "data": data,
        "metadata": cleaned_meta,
        "tags": span_tags,
        "status": status,
        "breadcrumb": breadcrumb,
        "context": context,
        "verified": verified,
        "privacy_mode": bool(privacy_mode),
        "error_type": error_type,
        "written": [],
    }


def _tag_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _is_hub(target: Any) -> bool:
    return (
        callable(getattr(target, "start_span", None))
        or callable(getattr(target, "add_breadcrumb", None))
        or callable(getattr(target, "set_context", None))
    )


def _is_span(target: Any) -> bool:
    return (
        callable(getattr(target, "set_data", None))
        or callable(getattr(target, "set_attribute", None))
        or callable(getattr(target, "set_status", None))
    )


def _safe_call(fn: Any, *args: Any, **kwargs: Any) -> Any:
    try:
        return fn(*args, **kwargs)
    except Exception:  # noqa: BLE001 - observability must not break inference
        return None


def _apply_to_span(span: Any, record: Mapping[str, Any]) -> bool:
    """Write the record to a Sentry-style span via set_data / set_tag / set_status."""
    if span is None or not _is_span(span):
        return False
    setter = getattr(span, "set_data", None)
    if not callable(setter):
        setter = getattr(span, "set_attribute", None)
    if callable(setter):
        for key, value in record["data"].items():
            if isinstance(value, (Mapping, list)) and key.startswith("receipts/"):
                _safe_call(setter, key, json.dumps(value, sort_keys=True, ensure_ascii=False))
            else:
                _safe_call(setter, key, copy.deepcopy(value))
    tagger = getattr(span, "set_tag", None)
    if callable(tagger):
        for key, value in record["tags"].items():
            _safe_call(tagger, key, value)
    status_setter = getattr(span, "set_status", None)
    if callable(status_setter):
        _safe_call(status_setter, record["status"])
    return True


def _write_breadcrumb(hub: Any, record: Mapping[str, Any]) -> bool:
    add = getattr(hub, "add_breadcrumb", None)
    if not callable(add):
        return False
    crumb = record["breadcrumb"]
    kwargs = {
        "category": crumb["category"],
        "message": crumb["message"],
        "level": crumb["level"],
        "data": copy.deepcopy(crumb["data"]),
    }
    try:
        add(**kwargs)
        return True
    except TypeError:
        pass
    except Exception:  # noqa: BLE001
        return False
    try:
        add(dict(crumb))
        return True
    except Exception:  # noqa: BLE001
        return False


def _write_context(hub: Any, record: Mapping[str, Any]) -> bool:
    setter = getattr(hub, "set_context", None)
    if not callable(setter):
        return False
    return _safe_call_flag(setter, CONTEXT_NAME, copy.deepcopy(record["context"]))


def _safe_call_flag(fn: Any, *args: Any, **kwargs: Any) -> bool:
    try:
        fn(*args, **kwargs)
        return True
    except Exception:  # noqa: BLE001
        return False


def _write_tags(hub: Any, record: Mapping[str, Any]) -> bool:
    setter = getattr(hub, "set_tag", None)
    if not callable(setter):
        return False
    ok = False
    for key, value in record["tags"].items():
        if key.startswith("idemcore."):
            ok = _safe_call_flag(setter, key, value) or ok
    return ok


def _capture(hub: Any, record: Mapping[str, Any], error: BaseException | None) -> str | None:
    if error is not None:
        fn = getattr(hub, "capture_exception", None)
        if callable(fn):
            _safe_call(fn, error)
            return "capture_exception"
    fn = getattr(hub, "capture_message", None)
    if callable(fn):
        reason = record["metadata"].get(KEY_RECEIPT_REASON, "unknown")
        level = "error" if error is not None else "warning"
        try:
            fn(f"Idemcore receipt not verified: {reason}", level=level)
        except TypeError:
            _safe_call(fn, f"Idemcore receipt not verified: {reason}")
        except Exception:  # noqa: BLE001
            return None
        return "capture_message"
    return None


def _open_span(hub: Any, record: Mapping[str, Any]) -> tuple[Any, Any]:
    starter = getattr(hub, "start_span", None)
    if not callable(starter):
        starter = getattr(hub, "start_transaction", None)
    if not callable(starter):
        return None, None
    attempts = (
        {"op": record["op"], "name": record["name"], "description": record["name"]},
        {"op": record["op"], "name": record["name"]},
        {"op": record["op"], "description": record["name"]},
    )
    cm = None
    for kwargs in attempts:
        try:
            cm = starter(**kwargs)
            break
        except TypeError:
            continue
        except Exception:  # noqa: BLE001
            return None, None
    if cm is None or not hasattr(cm, "__enter__"):
        return None, None
    try:
        return cm, cm.__enter__()
    except Exception:  # noqa: BLE001
        return None, None


def emit_span_record(
    target: Any,
    record: dict[str, Any],
    *,
    span: Any = None,
    error: BaseException | None = None,
    capture_errors: bool = False,
) -> dict[str, Any]:
    """Write a span record to a duck-typed Sentry target or a plain Sentry span.

    A hub-like target (the sentry_sdk module, a Scope / Hub, or a
    FallbackSentryHub) opens a GenAI span with start_span(op="gen_ai.chat"),
    receives span data, tags, and status, a breadcrumb (category
    "gen_ai.idemcore"), and the "idemcore_receipt" context. A plain span
    (set_data / set_tag / set_status) receives the record directly; when both
    a hub and a span are supplied, the span is annotated and the hub receives
    the breadcrumb and context. NoOpSentryHub and None write nothing.
    capture_exception / capture_message are called when capture_errors is set
    and the call failed or the receipt is not verified. Returns the record
    with "written" listing what was written.
    """
    written: list[str] = []
    if target is None and span is None:
        record["written"] = written
        return record
    if isinstance(target, NoOpSentryHub):
        record["written"] = written
        return record
    hub = target
    if span is None and target is not None and _is_span(target) and not _is_hub(target):
        span = target
        hub = None
    if span is None and hub is not None and _is_hub(hub):
        current = getattr(hub, "get_current_span", None)
        if callable(current) and not callable(getattr(hub, "start_span", None)):
            span = _safe_call(current)
    opened_cm = None
    if span is None and hub is not None:
        opened_cm, new_span = _open_span(hub, record)
        if opened_cm is not None:
            written.append("start_span")
            span = new_span
    if span is not None and _apply_to_span(span, record):
        written.append("span_data")
    if opened_cm is not None:
        with contextlib.suppress(Exception):
            if error is not None:
                opened_cm.__exit__(type(error), error, error.__traceback__)
            else:
                opened_cm.__exit__(None, None, None)
        if isinstance(span, FallbackSentrySpan):
            record["span_object"] = span
    if hub is not None:
        if _write_breadcrumb(hub, record):
            written.append("add_breadcrumb")
        if _write_context(hub, record):
            written.append("set_context")
        if _write_tags(hub, record):
            written.append("set_tag")
        if capture_errors and (error is not None or not record.get("verified")):
            captured = _capture(hub, record, error)
            if captured:
                written.append(captured)
    record["written"] = written
    return record


def record_receipt_in_sentry(
    target: Any,
    receipt: Mapping[str, Any] | None,
    *,
    verification: ReceiptVerificationResult | None = None,
    public_key: Any = None,
    expected_sha256: str | None = None,
    model: str | None = None,
    request_model: str | None = None,
    usage: Mapping[str, Any] | None = None,
    input_data: Any = None,
    output_data: Any = None,
    span: Any = None,
    privacy_mode: bool = False,
    attach_receipt: bool = False,
    strict_receipts: bool = False,
    capture_errors: bool = False,
    metadata: Mapping[str, Any] | None = None,
    tags: Mapping[str, Any] | None = None,
    secrets: Any = None,
) -> dict[str, Any]:
    """Attach signed receipt metadata to a Sentry GenAI span, breadcrumb, and context.

    Verifies the receipt offline (unless verification is supplied), builds the
    redacted span record, and writes it to the duck-typed sentry_sdk module, a
    Scope / Hub object, a plain Sentry span, or a FallbackSentryHub. The
    optional redacted canonical receipt payload is attached as span data
    receipts/<sha256>.json.

    With strict_receipts=True, the failure span data, warning breadcrumb, and
    context are written before IdemcoreReceiptError is raised (fail-closed).

    Returns the span record; record["written"] lists what was written.
    """
    if verification is None:
        verification = verify_receipt(
            receipt, public_key=public_key, expected_sha256=expected_sha256
        )
    record = build_span_record(
        receipt,
        verification,
        receipt_sha256=expected_sha256,
        model=model,
        request_model=request_model,
        usage=usage,
        input_data=input_data,
        output_data=output_data,
        privacy_mode=privacy_mode,
        attach_receipt=attach_receipt,
        metadata=metadata,
        tags=tags,
        secrets=secrets,
    )
    failed = strict_receipts and not verification.valid
    emit_span_record(target, record, span=span, capture_errors=capture_errors or failed)
    if failed:
        error = IdemcoreReceiptError(
            f"Idemcore receipt verification failed: {verification.reason}",
            verification=verification,
        )
        error.span_record = record  # type: ignore[attr-defined]
        raise error
    return record


async def arecord_receipt_in_sentry(
    target: Any, receipt: Mapping[str, Any] | None, **kwargs: Any
) -> dict[str, Any]:
    """Async variant of record_receipt_in_sentry() (runs in a worker thread)."""
    return await asyncio.to_thread(record_receipt_in_sentry, target, receipt, **kwargs)


class _BaseSentryClient:
    """Shared configuration, request building, and receipt handling."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str = DEFAULT_MODEL,
        base_url: str | None = None,
        sentry: Any = None,
        enabled: bool = True,
        span_name: str = DEFAULT_SPAN_NAME,
        metadata: Mapping[str, Any] | None = None,
        tags: Mapping[str, Any] | None = None,
        privacy_mode: bool = False,
        public_key: Any = None,
        verify_receipts: bool = True,
        strict_receipts: bool = False,
        attach_receipts: bool = False,
        record_spans: bool = True,
        capture_errors: bool = False,
        receipt_log_path: str | Path | None = None,
        ledger: ReceiptLedger | None = None,
        timeout: float = DEFAULT_TIMEOUT,
        max_retries: int = DEFAULT_MAX_RETRIES,
        transport: Any = None,
        system_prompt: str | None = None,
    ) -> None:
        resolved_key = api_key if api_key is not None else os.environ.get(IDEMCORE_ENV_KEY, "")
        if not resolved_key or not resolved_key.strip():
            raise IdemcoreConfigError(
                f"Idemcore API key is required. Pass api_key=... or set {IDEMCORE_ENV_KEY}."
            )
        self._api_key = resolved_key.strip()

        if model not in SUPPORTED_MODELS:
            supported = ", ".join(SUPPORTED_MODELS)
            raise IdemcoreConfigError(
                f"Unsupported model {model!r}. Supported models: {supported}."
            )
        self.model = model

        resolved_base = (
            base_url
            if base_url is not None
            else os.environ.get(IDEMCORE_ENV_BASE_URL, DEFAULT_BASE_URL)
        )
        self.base_url = resolved_base.rstrip("/")
        self.endpoint = f"{self.base_url}/chat/completions"

        self.enabled = bool(enabled)
        if not self.enabled:
            self.sentry: Any = NoOpSentryHub()
        elif sentry is not None:
            self.sentry = sentry
        else:
            self.sentry = FallbackSentryHub()

        self.span_name = span_name
        self.privacy_mode = bool(privacy_mode)
        self.timeout = float(timeout)
        self.transport = transport
        self._custom_metadata: dict[str, Any] = dict(metadata) if metadata else {}
        self._custom_tags: dict[str, Any] = dict(tags) if tags else {}

        self.public_key = public_key
        self.verify_receipts = bool(verify_receipts)
        self.strict_receipts = bool(strict_receipts)
        self.attach_receipts = bool(attach_receipts)
        self.record_spans = bool(record_spans)
        self.capture_errors = bool(capture_errors)
        self.receipt_log_path = Path(receipt_log_path) if receipt_log_path is not None else None
        self._ledger = ledger if ledger is not None else ReceiptLedger()
        self.max_retries = max(0, int(max_retries))
        self.system_prompt = system_prompt
        self._log_lock = threading.Lock()
        self._record_lock = threading.RLock()
        self._last_result: ChatResult | None = None

    # ------------------------------------------------------------- state
    @property
    def ledger(self) -> ReceiptLedger:
        return self._ledger

    @property
    def last_receipt(self) -> dict[str, Any] | None:
        return self._ledger.last_receipt

    @property
    def receipts(self) -> list[dict[str, Any]]:
        return self._ledger.receipts

    def clear_receipts(self) -> None:
        self._ledger.clear_receipts()

    @property
    def last_result(self) -> ChatResult | None:
        """ChatResult of the most recent completion, if any."""
        return self._last_result

    def _secrets(self) -> list[str]:
        out = [self._api_key] if self._api_key else []
        dsn = os.environ.get(SENTRY_ENV_DSN, "").strip()
        if len(dsn) >= 4:
            out.append(dsn)
        return out

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "User-Agent": f"idemcore-sentry/{PACKAGE_VERSION}",
        }

    @staticmethod
    def _retry_delay(attempt: int) -> float:
        return float(min(0.25 * (2**attempt), 2.0))

    def __repr__(self) -> str:
        return f"{type(self).__name__}(model={self.model!r}, enabled={self.enabled!r})"

    def build_payload(
        self,
        messages: str | Mapping[str, Any] | Sequence[Any] | None = None,
        *,
        prompt: Any = None,
        model: str | None = None,
        stop: str | Sequence[str] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        system_prompt: str | None = None,
        extra_body: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Build a deterministic chat completion payload with temperature=0.0 enforced."""
        chosen_model = model if model is not None else self.model
        if chosen_model not in SUPPORTED_MODELS:
            supported = ", ".join(SUPPORTED_MODELS)
            raise IdemcoreConfigError(
                f"Unsupported model {chosen_model!r}. Supported models: {supported}."
            )
        if temperature is not None and float(temperature) != DETERMINISTIC_TEMPERATURE:
            raise IdemcoreConfigError(
                "Idemcore requires deterministic decoding with temperature=0.0."
            )
        payload: dict[str, Any] = {
            "model": chosen_model,
            "messages": _normalize_messages(
                messages, prompt, system_prompt if system_prompt is not None else self.system_prompt
            ),
            "temperature": DETERMINISTIC_TEMPERATURE,
            "stream": False,
        }
        if stop is not None:
            payload["stop"] = list(stop) if not isinstance(stop, str) else stop
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if extra_body:
            for key, value in extra_body.items():
                if key in _RESERVED_BODY_KEYS:
                    if key == "temperature" and float(value) != DETERMINISTIC_TEMPERATURE:
                        raise IdemcoreConfigError(
                            "Idemcore requires deterministic decoding with temperature=0.0."
                        )
                    continue
                payload[key] = value
        return payload

    def _parse(
        self, response: HttpResponse
    ) -> tuple[dict[str, Any], dict[str, Any] | None, str | None]:
        if response.status_code >= 400:
            detail = response.text[:400].strip()
            for secret in self._secrets():
                detail = detail.replace(secret, "[redacted]")
            raise IdemcoreAPIError(
                f"Idemcore API error ({response.status_code}): {detail}",
                status_code=response.status_code,
            )
        try:
            data = response.json()
        except ValueError as exc:
            raise IdemcoreAPIError(f"Idemcore API returned invalid JSON: {exc}") from exc
        if not isinstance(data, dict):
            raise IdemcoreAPIError("Idemcore API returned a non-object JSON payload.")
        receipt, digest = extract_receipt(data, dict(response.headers))
        return data, receipt, digest

    def _log_safe_receipt(self, receipt: Mapping[str, Any]) -> dict[str, Any]:
        """Return the receipt copy written to the ledger and JSONL log.

        The Idemcore API key, the Sentry DSN, and authorization values are
        scrubbed if they were ever echoed into a receipt. The signature and
        public key stay so the stored receipt can still be verified offline.
        """
        snapshot = copy.deepcopy(dict(receipt))
        scrub = secrets_scrubber(self._secrets())

        def walk(value: Any) -> Any:
            if isinstance(value, dict):
                return {
                    k: ("[redacted]" if str(k).lower() == "authorization" else walk(v))
                    for k, v in value.items()
                }
            if isinstance(value, list):
                return [walk(v) for v in value]
            if isinstance(value, str) and scrub is not None:
                return scrub.sub("[redacted]", value)
            return value

        cleaned = walk(snapshot)
        return cleaned if isinstance(cleaned, dict) else snapshot

    def _append_receipt_log(
        self,
        receipt: Mapping[str, Any],
        *,
        digest: str | None,
        response_id: str | None,
        model: str | None,
    ) -> None:
        if self.receipt_log_path is None:
            return
        record = {
            "receipt": dict(receipt),
            "receipt_sha256": digest or compute_receipt_sha256(receipt),
            "response_id": response_id,
            "model": model,
        }
        line = json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        with self._log_lock:
            self.receipt_log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.receipt_log_path.open("a", encoding="utf-8") as handle:
                handle.write(line + chr(10))

    def _build_record(
        self,
        result: ChatResult,
        *,
        privacy_mode: bool | None = None,
        metadata: Mapping[str, Any] | None = None,
        tags: Mapping[str, Any] | None = None,
        attach_receipt: bool | None = None,
    ) -> dict[str, Any]:
        custom = dict(self._custom_metadata)
        if metadata:
            custom.update(dict(metadata))
        custom_tags = dict(self._custom_tags)
        if tags:
            custom_tags.update(dict(tags))
        return build_span_record(
            result.receipt,
            result.verification,
            receipt_sha256=result.receipt_sha256,
            model=result.model,
            input_data=_messages_as_input(result.messages),
            request_model=result.model,
            usage=result.usage,
            output_data=_output_choices(result.raw, result.content),
            privacy_mode=self.privacy_mode if privacy_mode is None else bool(privacy_mode),
            attach_receipt=self.attach_receipts if attach_receipt is None else attach_receipt,
            metadata=custom,
            tags=custom_tags,
            secrets=self._secrets(),
        )

    def _finish(
        self,
        data: dict[str, Any],
        receipt: dict[str, Any] | None,
        digest: str | None,
        *,
        requested_model: str,
        status_code: int,
        messages: list[dict[str, Any]],
    ) -> ChatResult:
        choices = data.get("choices") or []
        top_choice = choices[0] if isinstance(choices, list) and choices else {}
        message = top_choice.get("message") if isinstance(top_choice, Mapping) else {}
        content = _content_to_text(message.get("content") if isinstance(message, Mapping) else None)
        finish_reason = top_choice.get("finish_reason") if isinstance(top_choice, Mapping) else None
        response_id = data.get("id") if isinstance(data.get("id"), str) else None
        model = str(data.get("model") or requested_model)
        usage = dict(data["usage"]) if isinstance(data.get("usage"), Mapping) else None

        if receipt is not None:
            stored = self._log_safe_receipt(receipt)
            entry = self._ledger.record(
                stored, receipt_sha256=digest, response_id=response_id, model=model
            )
            digest = entry.receipt_sha256
            self._append_receipt_log(stored, digest=digest, response_id=response_id, model=model)

        verification = verify_receipt(
            receipt, public_key=self.public_key, expected_sha256=digest if receipt else None
        )
        if not self.verify_receipts and receipt is not None:
            verification = ReceiptVerificationResult(
                valid=False,
                reason="verification_skipped",
                receipt_sha256=verification.receipt_sha256,
                key_id=verification.key_id,
            )
        return ChatResult(
            content=content,
            model=model,
            response_id=response_id,
            finish_reason=finish_reason,
            usage=usage,
            receipt=copy.deepcopy(receipt) if receipt is not None else None,
            receipt_sha256=digest if receipt is not None else None,
            verification=verification,
            status_code=status_code,
            messages=copy.deepcopy(messages),
            raw=data,
        )

    def _raise_strict(self, result: ChatResult) -> None:
        if self.strict_receipts and not result.verification.valid:
            error = IdemcoreReceiptError(
                f"Idemcore receipt verification failed: {result.verification.reason}",
                verification=result.verification,
            )
            error.chat_result = result  # type: ignore[attr-defined]
            raise error

    def _emit(
        self,
        result: ChatResult,
        options: Mapping[str, Any],
        span: Any = None,
        error: BaseException | None = None,
    ) -> dict[str, Any]:
        record = self._build_record(
            result,
            **{k: options[k] for k in ("privacy_mode", "metadata", "tags") if k in options},
        )
        if error is not None:
            record["data"][KEY_ERROR_TYPE] = type(error).__name__
            record["status"] = STATUS_INTERNAL_ERROR
            record["breadcrumb"]["level"] = "error"
            record["context"]["status"] = STATUS_INTERNAL_ERROR
        target = options.get("sentry") or self.sentry
        if not self.enabled:
            target = self.sentry
            span = None
        failed_strict = self.strict_receipts and not result.verification.valid
        with self._record_lock:
            emit_span_record(
                target,
                record,
                span=span if span is not None else options.get("span"),
                error=error,
                capture_errors=self.capture_errors or failed_strict or error is not None,
            )
        return record

    def record_receipt(
        self, target: Any = None, result: ChatResult | None = None, **kwargs: Any
    ) -> dict[str, Any]:
        """Write the span record of a result (default: the last completion)."""
        chosen = result if result is not None else self._last_result
        if chosen is None:
            raise IdemcoreConfigError("No completion is available to record.")
        strict = bool(kwargs.pop("strict_receipts", self.strict_receipts))
        span = kwargs.pop("span", None)
        options: dict[str, Any] = {k: kwargs[k] for k in _RECORD_OPTIONS if k in kwargs}
        options["sentry"] = target
        record = self._emit(chosen, options, span=span)
        if strict and not chosen.verification.valid:
            error = IdemcoreReceiptError(
                f"Idemcore receipt verification failed: {chosen.verification.reason}",
                verification=chosen.verification,
            )
            error.span_record = record  # type: ignore[attr-defined]
            raise error
        return record


_RECORD_OPTIONS = frozenset({"privacy_mode", "metadata", "tags", "attach_receipt"})
_CALL_OPTIONS = ("privacy_mode", "metadata", "tags", "sentry", "span")


class IdemcoreSentryClient(_BaseSentryClient):
    """Synchronous Idemcore chat client that records Sentry AI monitoring spans.

    chat() sends a deterministic completion (temperature=0.0), verifies the
    signed receipt offline, and records a GenAI span (op="gen_ai.chat") with
    the receipt metadata, a breadcrumb, and the idemcore_receipt context on
    the configured Sentry target. With enabled=False nothing is written to
    Sentry, while inference and receipt verification still run. HTTP uses
    urllib.request or an injected transport.
    """

    def _send(self, url: str, headers: Mapping[str, str], body: bytes) -> HttpResponse:
        send = self.transport or urllib_transport
        attempt = 0
        while True:
            try:
                response = coerce_response(send("POST", url, headers, body, self.timeout))
            except (TransportError, OSError) as exc:
                if attempt < self.max_retries:
                    time.sleep(self._retry_delay(attempt))
                    attempt += 1
                    continue
                raise IdemcoreAPIError(
                    f"Idemcore API request failed: {type(exc).__name__}"
                ) from exc
            if response.status_code in _RETRY_STATUS and attempt < self.max_retries:
                time.sleep(self._retry_delay(attempt))
                attempt += 1
                continue
            return response

    def chat_result(
        self,
        messages: str | Mapping[str, Any] | Sequence[Any] | None = None,
        *,
        prompt: Any = None,
        record: bool = True,
        system_prompt: str | None = None,
        privacy_mode: bool | None = None,
        metadata: Mapping[str, Any] | None = None,
        tags: Mapping[str, Any] | None = None,
        sentry: Any = None,
        span: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        """Send a chat completion and return the full ChatResult with receipt proof."""
        payload = self.build_payload(messages, prompt=prompt, system_prompt=system_prompt, **kwargs)
        response = self._send(self.endpoint, self._headers(), encode_json(payload))
        data, receipt, digest = self._parse(response)
        result = self._finish(
            data,
            receipt,
            digest,
            requested_model=payload["model"],
            status_code=response.status_code,
            messages=payload["messages"],
        )
        self._last_result = result
        options = {
            "privacy_mode": privacy_mode,
            "metadata": metadata,
            "tags": tags,
            "sentry": sentry,
            "span": span,
        }
        failed_strict = self.strict_receipts and not result.verification.valid
        if (record and self.record_spans) or failed_strict:
            result.span = self._emit(result, options)
        self._raise_strict(result)
        return result

    chat = chat_result

    def close(self) -> None:
        """No persistent connections are held; provided for API symmetry."""

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class AsyncIdemcoreSentryClient(_BaseSentryClient):
    """Asynchronous Idemcore chat client that records Sentry AI monitoring spans.

    chat() and achat() are async. Requests run the standard-library transport
    in asyncio.to_thread unless an async transport callable is injected.
    """

    def __init__(self, *, async_transport: Any = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.async_transport = async_transport

    async def _send(self, url: str, headers: Mapping[str, str], body: bytes) -> HttpResponse:
        attempt = 0
        while True:
            try:
                if self.async_transport is not None:
                    raw = self.async_transport("POST", url, headers, body, self.timeout)
                    if inspect.isawaitable(raw):
                        raw = await raw
                    response = coerce_response(raw)
                else:
                    send = self.transport or urllib_transport
                    response = coerce_response(
                        await asyncio.to_thread(send, "POST", url, headers, body, self.timeout)
                    )
            except (TransportError, OSError) as exc:
                if attempt < self.max_retries:
                    await asyncio.sleep(self._retry_delay(attempt))
                    attempt += 1
                    continue
                raise IdemcoreAPIError(
                    f"Idemcore API request failed: {type(exc).__name__}"
                ) from exc
            if response.status_code in _RETRY_STATUS and attempt < self.max_retries:
                await asyncio.sleep(self._retry_delay(attempt))
                attempt += 1
                continue
            return response

    async def achat_result(
        self,
        messages: str | Mapping[str, Any] | Sequence[Any] | None = None,
        *,
        prompt: Any = None,
        record: bool = True,
        system_prompt: str | None = None,
        privacy_mode: bool | None = None,
        metadata: Mapping[str, Any] | None = None,
        tags: Mapping[str, Any] | None = None,
        sentry: Any = None,
        span: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        """Send an async chat completion and return the full ChatResult."""
        payload = self.build_payload(messages, prompt=prompt, system_prompt=system_prompt, **kwargs)
        response = await self._send(self.endpoint, self._headers(), encode_json(payload))
        data, receipt, digest = self._parse(response)
        result = self._finish(
            data,
            receipt,
            digest,
            requested_model=payload["model"],
            status_code=response.status_code,
            messages=payload["messages"],
        )
        self._last_result = result
        options = {
            "privacy_mode": privacy_mode,
            "metadata": metadata,
            "tags": tags,
            "sentry": sentry,
            "span": span,
        }
        failed_strict = self.strict_receipts and not result.verification.valid
        if (record and self.record_spans) or failed_strict:
            result.span = await asyncio.to_thread(self._emit, result, options)
        self._raise_strict(result)
        return result

    achat = achat_result
    chat_result = achat_result
    chat = achat_result

    async def aclose(self) -> None:
        """No persistent connections are held; provided for API symmetry."""

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()


def create_idemcore_sentry_client(**kwargs: Any) -> IdemcoreSentryClient:
    """Create a synchronous IdemcoreSentryClient."""
    return IdemcoreSentryClient(**kwargs)


def create_async_idemcore_sentry_client(**kwargs: Any) -> AsyncIdemcoreSentryClient:
    """Create an asynchronous AsyncIdemcoreSentryClient."""
    return AsyncIdemcoreSentryClient(**kwargs)


__all__ = [
    "DEFAULT_BASE_URL",
    "DEFAULT_MODEL",
    "DETERMINISTIC_TEMPERATURE",
    "IDEMCORE_ENV_BASE_URL",
    "IDEMCORE_ENV_KEY",
    "SUPPORTED_MODELS",
    "AsyncIdemcoreSentryClient",
    "ChatResult",
    "IdemcoreAPIError",
    "IdemcoreConfigError",
    "IdemcoreError",
    "IdemcoreReceiptError",
    "IdemcoreSentryClient",
    "arecord_receipt_in_sentry",
    "build_span_record",
    "create_async_idemcore_sentry_client",
    "create_idemcore_sentry_client",
    "emit_span_record",
    "record_receipt_in_sentry",
]
