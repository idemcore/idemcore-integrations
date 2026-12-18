"""OpenInference LLM span helpers and Idemcore receipt recording for Arize Phoenix."""

from __future__ import annotations

import copy
import json
import re
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from ._otel import get_current_span, make_status
from .receipts import (
    ReceiptVerificationResult,
    canonical_receipt_bytes,
    compute_receipt_sha256,
    verify_receipt,
)

LLM_PROVIDER = "idemcore"
SPAN_KIND_LLM = "LLM"

# OpenInference semantic conventions (LLM spans).
ATTR_OPENINFERENCE_SPAN_KIND = "openinference.span.kind"
ATTR_LLM_PROVIDER = "llm.provider"
ATTR_LLM_SYSTEM = "llm.system"
ATTR_LLM_MODEL_NAME = "llm.model_name"
ATTR_LLM_INVOCATION_PARAMETERS = "llm.invocation_parameters"
ATTR_LLM_TOKEN_COUNT_PROMPT = "llm.token_count.prompt"
ATTR_LLM_TOKEN_COUNT_COMPLETION = "llm.token_count.completion"
ATTR_LLM_TOKEN_COUNT_TOTAL = "llm.token_count.total"
ATTR_INPUT_VALUE = "input.value"
ATTR_INPUT_MIME_TYPE = "input.mime_type"
ATTR_OUTPUT_VALUE = "output.value"
ATTR_OUTPUT_MIME_TYPE = "output.mime_type"
ATTR_LLM_INPUT_MESSAGES = "llm.input_messages"
ATTR_LLM_OUTPUT_MESSAGES = "llm.output_messages"
MESSAGE_ROLE = "message.role"
MESSAGE_CONTENT = "message.content"

# Idemcore receipt attributes.
ATTR_RECEIPT_PRESENT = "idemcore.receipt.present"
ATTR_RECEIPT_SHA256 = "idemcore.receipt.sha256"
ATTR_RECEIPT_VERIFIED = "idemcore.receipt.verified"
ATTR_RECEIPT_KEY_ID = "idemcore.receipt.key_id"
ATTR_RECEIPT_REASON = "idemcore.receipt.reason"
ATTR_RECEIPT_SCORE = "idemcore_receipt_verified"
ATTR_ERROR_TYPE = "error.type"

SCORE_RECEIPT_VERIFIED = "idemcore_receipt_verified"
EVENT_RECEIPT_VERIFICATION_FAILED = "idemcore.receipt.verification_failed"
EVENT_RECEIPT_PAYLOAD = "idemcore.receipt.payload"
ANNOTATION_KIND = "idemcore.receipt"
ARTIFACT_DIR = "receipts"
DETERMINISTIC_TEMPERATURE = 0.0

OPENINFERENCE_ATTRIBUTES: tuple[str, ...] = (
    ATTR_OPENINFERENCE_SPAN_KIND,
    ATTR_LLM_PROVIDER,
    ATTR_LLM_SYSTEM,
    ATTR_LLM_MODEL_NAME,
    ATTR_LLM_INVOCATION_PARAMETERS,
    ATTR_LLM_TOKEN_COUNT_PROMPT,
    ATTR_LLM_TOKEN_COUNT_COMPLETION,
    ATTR_LLM_TOKEN_COUNT_TOTAL,
    ATTR_INPUT_VALUE,
    ATTR_OUTPUT_VALUE,
)
RECEIPT_ATTRIBUTES: tuple[str, ...] = (
    ATTR_RECEIPT_PRESENT,
    ATTR_RECEIPT_SHA256,
    ATTR_RECEIPT_VERIFIED,
    ATTR_RECEIPT_KEY_ID,
    ATTR_RECEIPT_REASON,
    ATTR_RECEIPT_SCORE,
)

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_SENSITIVE_KEY = re.compile(
    r"(api[_-]?key|authorization|auth[_-]?token|secret|password|passwd|"
    r"private[_-]?key|bearer|credential|access[_-]?token|"
    r"compute|internal|hardware|device|backend[_-]?id|node[_-]?id|host[_-]?id)",
    re.IGNORECASE,
)
_SIGNATURE_OR_KEY = re.compile(r"(signature|^sig$|public[_-]?key)", re.IGNORECASE)
_SENSITIVE_VALUE = re.compile(
    r"(bearer\s+\S+|\b(?:ick|ictk|idsa|idt|idc_live)_[A-Za-z0-9_-]{12,}\b"
    r"|\bsk-[A-Za-z0-9_-]{12,}\b)",
    re.IGNORECASE,
)
REDACTED = "[redacted]"
_MAX_DEPTH = 16


def sanitize_value(
    value: Any,
    _depth: int = 0,
    *,
    drop_signature: bool = True,
    scrub: Any = None,
) -> Any:
    """Recursively strip sensitive keys, raw secrets, and internal compute fields."""
    if _depth > _MAX_DEPTH:
        return REDACTED
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for key, item in value.items():
            name = str(key)
            if _SENSITIVE_KEY.search(name):
                continue
            if drop_signature and _SIGNATURE_OR_KEY.search(name):
                continue
            out[name] = sanitize_value(item, _depth + 1, drop_signature=drop_signature, scrub=scrub)
        return out
    if isinstance(value, (list, tuple)):
        return [
            sanitize_value(item, _depth + 1, drop_signature=drop_signature, scrub=scrub)
            for item in value
        ]
    if isinstance(value, str):
        return _sanitize_str(value, scrub)
    if value is None or isinstance(value, (bool, int, float)):
        return value
    return _sanitize_str(str(value), scrub)


def _receipt_secrets(receipt: Any) -> set[str]:
    out: set[str] = set()
    if isinstance(receipt, Mapping):
        for key in ("signature", "sig", "public_key"):
            value = receipt.get(key)
            if isinstance(value, str) and len(value.strip()) >= 8:
                out.add(value.strip())
    return out


def _secret_scrubber(receipt: Any) -> Any:
    secrets = _receipt_secrets(receipt)
    if not secrets:
        return None
    return re.compile("|".join(re.escape(s) for s in sorted(secrets, key=len, reverse=True)))


def _sanitize_str(value: str, scrub: Any = None) -> str:
    out = _SENSITIVE_VALUE.sub(REDACTED, value)
    if scrub is not None:
        out = scrub.sub(REDACTED, out)
    return out


def canonical_artifact_path(digest: str | None) -> str | None:
    """Return receipts/<sha256>.json when digest is a valid 64-hex SHA-256."""
    if not isinstance(digest, str):
        return None
    normalized = digest.strip().lower()
    if not _SHA256_RE.match(normalized):
        return None
    return f"{ARTIFACT_DIR}/{normalized}.json"


def redacted_receipt(receipt: Mapping[str, Any]) -> dict[str, Any]:
    """Return the redacted canonical receipt payload for the optional receipt span event.

    The payload keeps the canonical signed fields but omits the raw signature,
    the embedded public key, API keys, authorization values, and internal
    compute fields. The full signed receipt stays in the in-memory
    ReceiptLedger and the optional JSONL receipt log for offline verification.
    """
    payload = json.loads(canonical_receipt_bytes(receipt).decode("utf-8"))
    cleaned = sanitize_value(payload, drop_signature=True, scrub=_secret_scrubber(receipt))
    return cleaned if isinstance(cleaned, dict) else {}


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def _set(span: Any, key: str, value: Any) -> None:
    if value is None or span is None:
        return
    setter = getattr(span, "set_attribute", None)
    if callable(setter):
        try:
            setter(key, value)
        except Exception:  # noqa: BLE001 - a duck-typed span must never break the call
            return


def _add_event(span: Any, name: str, attributes: Mapping[str, Any] | None = None) -> None:
    if span is None:
        return
    adder = getattr(span, "add_event", None)
    if callable(adder):
        try:
            adder(name, dict(attributes or {}))
        except Exception:  # noqa: BLE001 - span context is optional
            return


def set_error(span: Any, error_type: str, description: str | None = None) -> None:
    """Mark span as failed with error.type and an error status."""
    if span is None:
        return
    _set(span, ATTR_ERROR_TYPE, error_type)
    setter = getattr(span, "set_status", None)
    if callable(setter):
        try:
            setter(make_status("ERROR", description))
        except Exception:  # noqa: BLE001 - span context is optional
            return


def _as_int(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _content_text(content: Any) -> str:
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


def set_request_attributes(
    span: Any,
    request: Mapping[str, Any] | None,
    *,
    model: str | None = None,
    record_content: bool = True,
) -> None:
    """Record OpenInference LLM request attributes on span."""
    if span is None:
        return
    request = request if isinstance(request, Mapping) else {}
    _set(span, ATTR_OPENINFERENCE_SPAN_KIND, SPAN_KIND_LLM)
    _set(span, ATTR_LLM_PROVIDER, LLM_PROVIDER)
    _set(span, ATTR_LLM_SYSTEM, LLM_PROVIDER)
    name = model or request.get("model")
    if name is not None:
        _set(span, ATTR_LLM_MODEL_NAME, str(name))
    params: dict[str, Any] = {"temperature": DETERMINISTIC_TEMPERATURE}
    for key in ("max_tokens", "stop"):
        if request.get(key) is not None:
            params[key] = sanitize_value(request.get(key), drop_signature=False)
    _set(span, ATTR_LLM_INVOCATION_PARAMETERS, _json(params))
    messages = request.get("messages")
    if record_content and isinstance(messages, Sequence) and not isinstance(messages, str):
        clean_messages: list[dict[str, str]] = []
        for message in messages:
            if isinstance(message, Mapping):
                clean_messages.append(
                    {
                        "role": str(message.get("role") or "user"),
                        "content": _sanitize_str(_content_text(message.get("content"))),
                    }
                )
        _set(span, ATTR_INPUT_VALUE, _json(clean_messages))
        _set(span, ATTR_INPUT_MIME_TYPE, "application/json")
        for index, message in enumerate(clean_messages):
            _set(span, f"{ATTR_LLM_INPUT_MESSAGES}.{index}.{MESSAGE_ROLE}", message["role"])
            _set(span, f"{ATTR_LLM_INPUT_MESSAGES}.{index}.{MESSAGE_CONTENT}", message["content"])


def set_response_attributes(
    span: Any,
    response: Mapping[str, Any] | None,
    *,
    record_content: bool = True,
) -> None:
    """Record OpenInference LLM response attributes (model, output, token counts)."""
    if span is None or not isinstance(response, Mapping):
        return
    if response.get("model") is not None:
        _set(span, ATTR_LLM_MODEL_NAME, str(response["model"]))
    choices = response.get("choices")
    if record_content and isinstance(choices, list):
        for index, choice in enumerate(choices):
            if not isinstance(choice, Mapping):
                continue
            message = choice.get("message")
            text = _content_text(message.get("content")) if isinstance(message, Mapping) else ""
            text = _sanitize_str(text)
            role = str(message.get("role") or "assistant") if isinstance(message, Mapping) else ""
            if index == 0:
                _set(span, ATTR_OUTPUT_VALUE, text)
                _set(span, ATTR_OUTPUT_MIME_TYPE, "text/plain")
            _set(span, f"{ATTR_LLM_OUTPUT_MESSAGES}.{index}.{MESSAGE_ROLE}", role or "assistant")
            _set(span, f"{ATTR_LLM_OUTPUT_MESSAGES}.{index}.{MESSAGE_CONTENT}", text)
    usage = response.get("usage")
    if isinstance(usage, Mapping):
        prompt = _as_int(usage.get("prompt_tokens"))
        completion = _as_int(usage.get("completion_tokens"))
        total = _as_int(usage.get("total_tokens"))
        if total is None and prompt is not None and completion is not None:
            total = prompt + completion
        _set(span, ATTR_LLM_TOKEN_COUNT_PROMPT, prompt)
        _set(span, ATTR_LLM_TOKEN_COUNT_COMPLETION, completion)
        _set(span, ATTR_LLM_TOKEN_COUNT_TOTAL, total)


def receipt_score(verification: ReceiptVerificationResult | None, *, verify: bool = True) -> float:
    """Return 1.0 when the receipt verified, else 0.0."""
    return 1.0 if verify and verification is not None and verification.valid else 0.0


class InMemoryAnnotationStore:
    """In-memory store of receipt evaluation/annotation records."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.records: list[dict[str, Any]] = []

    def record_annotation(self, annotation: Mapping[str, Any]) -> None:
        """Store a copy of annotation."""
        with self._lock:
            self.records.append(copy.deepcopy(dict(annotation)))

    log_annotation = record_annotation
    append = record_annotation

    def __len__(self) -> int:
        with self._lock:
            return len(self.records)

    def clear(self) -> None:
        """Remove all stored annotation records."""
        with self._lock:
            self.records.clear()


_SINK_METHODS = ("record_annotation", "log_annotation", "log_evaluation", "append", "add")


def _deliver_annotation(sink: Any, annotation: Mapping[str, Any]) -> bool:
    if sink is None:
        return False
    try:
        for method in _SINK_METHODS:
            fn = getattr(sink, method, None)
            if callable(fn):
                fn(copy.deepcopy(dict(annotation)))
                return True
        if isinstance(sink, list):
            sink.append(copy.deepcopy(dict(annotation)))
            return True
        if callable(sink):
            sink(copy.deepcopy(dict(annotation)))
            return True
    except Exception:  # noqa: BLE001 - annotation sinks must never break the call
        return False
    return False


@dataclass
class PhoenixRecordResult:
    """Outcome of recording an Idemcore receipt on a Phoenix / OpenInference span."""

    verification: ReceiptVerificationResult
    present: bool
    score: float
    attributes: dict[str, Any] = field(default_factory=dict)
    annotation: dict[str, Any] = field(default_factory=dict)
    annotation_delivered: bool = False
    receipt_event_emitted: bool = False
    failure_event_emitted: bool = False
    receipt_payload_path: str | None = None
    span: Any = field(default=None, repr=False)

    @property
    def valid(self) -> bool:
        """True when the receipt passed offline Ed25519 verification."""
        return bool(self.verification.valid)

    @property
    def reason(self) -> str:
        """Verification reason code (ok on success)."""
        return self.verification.reason

    @property
    def receipt_sha256(self) -> str | None:
        """Canonical SHA-256 digest recorded for the receipt, if any."""
        value = self.attributes.get(ATTR_RECEIPT_SHA256)
        return str(value) if value else None

    @property
    def key_id(self) -> str | None:
        """Signing key id recorded for the receipt, if any."""
        return self.verification.key_id


def record_receipt_on_phoenix_span(
    span: Any = None,
    receipt: Mapping[str, Any] | None = None,
    *,
    receipt_sha256: str | None = None,
    public_key: Any = None,
    verify: bool = True,
    strict: bool = False,
    verification: ReceiptVerificationResult | None = None,
    request: Mapping[str, Any] | None = None,
    response: Mapping[str, Any] | None = None,
    model: str | None = None,
    record_content: bool = True,
    record_score: bool = True,
    emit_receipt_payload: bool = False,
    annotation_sink: Any = None,
    response_id: str | None = None,
    error_factory: Callable[[str, ReceiptVerificationResult], BaseException] | None = None,
) -> PhoenixRecordResult:
    """Record OpenInference and Idemcore receipt data on a Phoenix span.

    Sets the OpenInference LLM attributes when request / response are given,
    then idemcore.receipt.present, idemcore.receipt.sha256,
    idemcore.receipt.verified, idemcore.receipt.key_id and, on failure,
    idemcore.receipt.reason. The evaluation score idemcore_receipt_verified is
    1.0 when the receipt verified and 0.0 when it is missing, malformed, or
    tampered; it is written as a span attribute and as an annotation record
    sent to annotation_sink.

    With emit_receipt_payload=True an idemcore.receipt.payload span event
    carries the redacted canonical receipt JSON (named receipts/<sha256>.json).
    A missing, malformed, or tampered receipt adds an
    idemcore.receipt.verification_failed event. With strict=True the failed
    attributes, event, and 0.0 score are still recorded, the span is marked as
    an error, and IdemcoreReceiptError is raised.

    When span is None, the current OpenTelemetry span is used. Signatures,
    public keys, API keys, and authorization headers are never written to the
    span.
    """
    if span is None:
        span = get_current_span()

    if request is not None:
        set_request_attributes(span, request, model=model, record_content=record_content)
    if response is not None:
        set_response_attributes(span, response, record_content=record_content)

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

    scrub = _secret_scrubber(receipt)
    digest = receipt_sha256 or verification.receipt_sha256
    if digest is None and present:
        digest = compute_receipt_sha256(receipt)  # type: ignore[arg-type]
    score = receipt_score(verification, verify=verify)
    failed = verify and not verification.valid

    attrs: dict[str, Any] = {ATTR_RECEIPT_PRESENT: bool(present)}
    if present and digest:
        attrs[ATTR_RECEIPT_SHA256] = _sanitize_str(str(digest), scrub)
    attrs[ATTR_RECEIPT_VERIFIED] = bool(verification.valid) if verify else False
    if present and verification.key_id:
        attrs[ATTR_RECEIPT_KEY_ID] = _sanitize_str(str(verification.key_id), scrub)
    if failed:
        attrs[ATTR_RECEIPT_REASON] = _sanitize_str(str(verification.reason), scrub)
    if record_score:
        attrs[ATTR_RECEIPT_SCORE] = float(score)

    for key, value in attrs.items():
        _set(span, key, value)

    result = PhoenixRecordResult(
        verification=verification,
        present=bool(present),
        score=float(score),
        attributes=dict(attrs),
        span=span,
    )

    annotation: dict[str, Any] = {
        "annotation.name": SCORE_RECEIPT_VERIFIED,
        "annotation.kind": ANNOTATION_KIND,
        "annotation.score": float(score),
        "annotation.label": "verified" if score == 1.0 else "not_verified",
        ATTR_RECEIPT_PRESENT: bool(present),
    }
    if present and digest:
        annotation[ATTR_RECEIPT_SHA256] = attrs.get(ATTR_RECEIPT_SHA256)
    if failed:
        annotation["annotation.reason"] = attrs.get(ATTR_RECEIPT_REASON)
    if response_id is not None:
        annotation["response_id"] = _sanitize_str(str(response_id))
    span_context = getattr(span, "get_span_context", None)
    if callable(span_context):
        try:
            ctx = span_context()
            span_id = getattr(ctx, "span_id", None)
            if isinstance(span_id, int) and span_id:
                annotation["context.span_id"] = format(span_id, "016x")
        except Exception:  # noqa: BLE001 - span context is optional
            annotation.pop("context.span_id", None)
    result.annotation = annotation
    if record_score:
        result.annotation_delivered = _deliver_annotation(annotation_sink, annotation)

    if emit_receipt_payload and present:
        payload = redacted_receipt(receipt)  # type: ignore[arg-type]
        path = canonical_artifact_path(str(digest) if digest else None)
        event_attrs: dict[str, Any] = {
            "idemcore.receipt.payload": _json(payload),
            ATTR_RECEIPT_PRESENT: True,
        }
        if path is not None:
            event_attrs["idemcore.receipt.payload.name"] = path
            result.receipt_payload_path = path
        if digest:
            event_attrs[ATTR_RECEIPT_SHA256] = str(digest)
        if span is not None:
            _add_event(span, EVENT_RECEIPT_PAYLOAD, event_attrs)
            result.receipt_event_emitted = True

    if failed:
        fail_attrs: dict[str, Any] = {
            ATTR_RECEIPT_PRESENT: bool(present),
            ATTR_RECEIPT_REASON: attrs.get(ATTR_RECEIPT_REASON, verification.reason),
            ATTR_RECEIPT_SCORE: float(score),
        }
        if ATTR_RECEIPT_SHA256 in attrs:
            fail_attrs[ATTR_RECEIPT_SHA256] = attrs[ATTR_RECEIPT_SHA256]
        if ATTR_RECEIPT_KEY_ID in attrs:
            fail_attrs[ATTR_RECEIPT_KEY_ID] = attrs[ATTR_RECEIPT_KEY_ID]
        if span is not None:
            _add_event(span, EVENT_RECEIPT_VERIFICATION_FAILED, fail_attrs)
            result.failure_event_emitted = True
        if strict:
            set_error(span, "receipt_verification_failed", verification.reason)
            if error_factory is not None:
                raise error_factory(verification.reason, verification)
            from .client import IdemcoreReceiptError

            raise IdemcoreReceiptError(
                f"Idemcore receipt verification failed: {verification.reason}", verification
            )

    return result
