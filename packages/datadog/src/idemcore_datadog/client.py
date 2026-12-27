"""Idemcore Datadog LLM Observability clients with signed receipt verification."""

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

from ._datadog import (
    MODEL_PROVIDER,
    FallbackDatadogLLMObs,
    FallbackLLMSpan,
    NoOpDatadogLLMObs,
)
from ._http import (
    HttpResponse,
    TransportError,
    coerce_response,
    encode_json,
    urllib_transport,
)
from .receipts import (
    ReceiptLedger,
    ReceiptVerificationResult,
    compute_receipt_sha256,
    extract_receipt,
    verify_receipt,
)
from .redaction import (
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
DD_ENV_KEY = "DD_API_KEY"
DETERMINISTIC_TEMPERATURE = 0.0
DEFAULT_TIMEOUT = 120.0
DEFAULT_MAX_RETRIES = 2
DEFAULT_SPAN_NAME = "idemcore.chat"
PACKAGE_VERSION = "0.1.0"
PRIVACY_REDACTED = "[redacted]"

KEY_RECEIPT_ID = "idemcore.receipt.id"
KEY_RECEIPT_ID_ALIAS = "receipt_id"
KEY_CHAIN_DIGEST = "chain_digest"
KEY_MODEL = "model"
KEY_VERIFIED = "verified"
KEY_PROVIDER = "model_provider"

_RETRY_STATUS = frozenset({408, 409, 429, 500, 502, 503, 504})
_RESERVED_BODY_KEYS = frozenset({"temperature", "model", "messages", "stream"})
_RECEIPT_ID_FIELDS = ("receipt_id", "id")


class IdemcoreError(RuntimeError):
    """Base error raised by idemcore-datadog."""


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


def _messages_as_llmobs(messages: Any) -> Any:
    """Convert chat messages to the LLMObs input format [{"role", "content"}]."""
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


def build_span_record(
    receipt: Mapping[str, Any] | None,
    verification: ReceiptVerificationResult,
    *,
    receipt_sha256: str | None = None,
    model: str | None = None,
    input_data: Any = None,
    output_data: Any = None,
    privacy_mode: bool = False,
    attach_receipt: bool = False,
    metadata: Mapping[str, Any] | None = None,
    tags: Mapping[str, Any] | None = None,
    secrets: Any = None,
) -> dict[str, Any]:
    """Build the redacted LLM span record (input/output, metadata, tags, metrics, evaluation).

    Metadata carries idemcore.receipt.present, .sha256, .verified, .key_id,
    idemcore.receipt.id / receipt_id, chain_digest (when the receipt has one),
    model, verified, and idemcore.receipt.reason on failure. Tags mirror the
    metadata as strings, metrics carry idemcore_receipt_verified (1.0 / 0.0),
    and the evaluation is {label: "idemcore_receipt_verified", metric_type:
    "score", value: 1.0 or 0.0}. With privacy_mode=True the input and output
    content is replaced by "[redacted]" while receipt hashes and proofs stay.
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
    resolved_model = model if model is not None else _receipt_field(receipt, ("model",))
    span_meta[KEY_MODEL] = str(resolved_model) if resolved_model is not None else ""
    span_meta[KEY_VERIFIED] = verified
    span_meta[KEY_PROVIDER] = MODEL_PROVIDER
    score = 1.0 if verified else 0.0
    span_meta[SCORE_RECEIPT_VERIFIED] = score

    if attach_receipt and present:
        digest = meta.get("idemcore.receipt.sha256") or compute_receipt_sha256(receipt)  # type: ignore[arg-type]
        path = canonical_payload_path(str(digest))
        if path is not None:
            span_meta[path] = payload_receipt(receipt)  # type: ignore[arg-type]

    cleaned_meta = sanitize_metadata(span_meta, drop_signature=True, scrub=scrub)
    cleaned_meta = cleaned_meta if isinstance(cleaned_meta, dict) else {}

    span_tags: dict[str, str] = {}
    if tags:
        cleaned_tags = sanitize_metadata(dict(tags), drop_signature=True, scrub=scrub)
        if isinstance(cleaned_tags, dict):
            span_tags.update({k: _tag_value(v) for k, v in cleaned_tags.items()})
    for key, value in cleaned_meta.items():
        if key.startswith("receipts/") or isinstance(value, (Mapping, list)):
            continue
        span_tags[key] = _tag_value(value)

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

    eval_tags = {
        k: _tag_value(cleaned_meta[k])
        for k in ("idemcore.receipt.sha256", KEY_MODEL)
        if cleaned_meta.get(k) not in (None, "")
    }
    return {
        "model_name": cleaned_meta.get(KEY_MODEL, ""),
        "model_provider": MODEL_PROVIDER,
        "input_data": span_input,
        "output_data": span_output,
        "metadata": cleaned_meta,
        "tags": span_tags,
        "metrics": {SCORE_RECEIPT_VERIFIED: score},
        "evaluation": {
            "label": SCORE_RECEIPT_VERIFIED,
            "metric_type": "score",
            "value": score,
            "tags": eval_tags,
        },
        "verified": verified,
        "privacy_mode": bool(privacy_mode),
        "written": [],
    }


def _tag_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _is_llmobs(target: Any) -> bool:
    return callable(getattr(target, "llm", None)) and callable(getattr(target, "annotate", None))


def _is_span(target: Any) -> bool:
    return callable(getattr(target, "set_tag", None)) or callable(getattr(target, "set_tags", None))


def _safe_call(fn: Any, *args: Any, **kwargs: Any) -> Any:
    try:
        return fn(*args, **kwargs)
    except Exception:  # noqa: BLE001 - observability must not break inference
        return None


def _apply_to_span(span: Any, record: Mapping[str, Any]) -> bool:
    """Write the record to a plain ddtrace-style span via set_tags / set_tag."""
    tags = {f"idemcore.{k}" if k in (KEY_MODEL,) else k: v for k, v in record["tags"].items()}
    tags[SCORE_RECEIPT_VERIFIED] = str(record["metrics"][SCORE_RECEIPT_VERIFIED])
    if not record.get("privacy_mode"):
        if record.get("input_data") is not None:
            tags["idemcore.input"] = json.dumps(record["input_data"], ensure_ascii=False)
        if record.get("output_data") is not None:
            tags["idemcore.output"] = json.dumps(record["output_data"], ensure_ascii=False)
    else:
        tags["idemcore.input"] = PRIVACY_REDACTED
        tags["idemcore.output"] = PRIVACY_REDACTED
    for key, value in record["metadata"].items():
        if key.startswith("receipts/"):
            tags[key] = json.dumps(value, sort_keys=True, ensure_ascii=False)
    setter = getattr(span, "set_tags", None)
    if callable(setter):
        _safe_call(setter, tags)
        return True
    setter = getattr(span, "set_tag", None)
    if callable(setter):
        for key, value in tags.items():
            _safe_call(setter, key, value)
        return True
    return False


def _annotate(llmobs: Any, span: Any, record: Mapping[str, Any]) -> list[str]:
    written: list[str] = []
    kwargs: dict[str, Any] = {
        "span": span,
        "metadata": dict(record["metadata"]),
        "tags": dict(record["tags"]),
        "metrics": dict(record["metrics"]),
    }
    if record.get("input_data") is not None:
        kwargs["input_data"] = record["input_data"]
    if record.get("output_data") is not None:
        kwargs["output_data"] = record["output_data"]
    annotated = False
    with contextlib.suppress(Exception):
        llmobs.annotate(**kwargs)
        annotated = True
    if not annotated:
        kwargs.pop("span", None)
        with contextlib.suppress(Exception):
            llmobs.annotate(**kwargs)
            annotated = True
    if annotated:
        written.append("annotate")
    submit = getattr(llmobs, "submit_evaluation", None)
    if callable(submit):
        ev = record["evaluation"]
        with contextlib.suppress(Exception):
            submit(
                span=span,
                label=ev["label"],
                metric_type=ev["metric_type"],
                value=ev["value"],
                tags=dict(ev["tags"]),
            )
            written.append("submit_evaluation")
    return written


def emit_span_record(
    target: Any,
    record: dict[str, Any],
    *,
    span: Any = None,
    span_name: str = DEFAULT_SPAN_NAME,
    ml_app: str | None = None,
    error: BaseException | None = None,
) -> dict[str, Any]:
    """Write a span record to a duck-typed LLMObs target or a plain span.

    When target exposes llm(...) and annotate(...), a new LLM span is opened
    with model_provider="idemcore" unless an existing span is supplied.
    A plain span (set_tag / set_tags) receives the record as tags.
    NoOpDatadogLLMObs and None write nothing. Returns the record with
    "written" listing what was written and "span_context" when exportable.
    """
    written: list[str] = []
    if target is None or isinstance(target, NoOpDatadogLLMObs):
        record["written"] = written
        return record
    if span is None and _is_span(target) and not _is_llmobs(target):
        span = target
        target = None
    if target is not None and _is_llmobs(target):
        if span is not None:
            written.extend(_annotate(target, span, record))
            if _is_span(span):
                _apply_to_span(span, record)
                written.append("span_tags")
        else:
            kwargs: dict[str, Any] = {
                "model_name": record["model_name"],
                "name": span_name,
                "model_provider": MODEL_PROVIDER,
            }
            if ml_app is not None:
                kwargs["ml_app"] = ml_app
            try:
                cm = target.llm(**kwargs)
            except TypeError:
                kwargs.pop("ml_app", None)
                try:
                    cm = target.llm(**kwargs)
                except Exception:  # noqa: BLE001
                    cm = None
            except Exception:  # noqa: BLE001
                cm = None
            if cm is not None and hasattr(cm, "__enter__"):
                new_span = None
                try:
                    new_span = cm.__enter__()
                except Exception:  # noqa: BLE001
                    cm = None
                if cm is not None:
                    written.append("llm")
                    written.extend(_annotate(target, new_span, record))
                    if _is_span(new_span):
                        _apply_to_span(new_span, record)
                    export = getattr(target, "export_span", None)
                    if callable(export) and new_span is not None:
                        ctx = _safe_call(export, span=new_span)
                        if isinstance(ctx, Mapping):
                            record["span_context"] = {
                                str(k): str(v)
                                for k, v in ctx.items()
                                if k in ("span_id", "trace_id")
                            }
                    if isinstance(new_span, FallbackLLMSpan):
                        record["span_object"] = new_span
                    with contextlib.suppress(Exception):
                        if error is not None:
                            cm.__exit__(type(error), error, error.__traceback__)
                        else:
                            cm.__exit__(None, None, None)
            elif cm is not None:
                written.append("llm")
                written.extend(_annotate(target, cm, record))
    elif span is not None:
        if _apply_to_span(span, record):
            written.append("span_tags")
    elif target is not None and callable(getattr(target, "annotate", None)):
        written.extend(_annotate(target, None, record))
    record["written"] = written
    return record


def record_receipt_in_datadog(
    target: Any,
    receipt: Mapping[str, Any] | None,
    *,
    verification: ReceiptVerificationResult | None = None,
    public_key: Any = None,
    expected_sha256: str | None = None,
    model: str | None = None,
    input_data: Any = None,
    output_data: Any = None,
    span: Any = None,
    span_name: str = DEFAULT_SPAN_NAME,
    ml_app: str | None = None,
    privacy_mode: bool = False,
    attach_receipt: bool = False,
    strict_receipts: bool = False,
    metadata: Mapping[str, Any] | None = None,
    tags: Mapping[str, Any] | None = None,
    secrets: Any = None,
) -> dict[str, Any]:
    """Attach signed receipt metadata and the verification score to a Datadog LLM span.

    Verifies the receipt offline (unless verification is supplied), builds the
    redacted span record, and writes it to a duck-typed ddtrace LLMObs target
    (LLMObs.llm / annotate / submit_evaluation), a plain ddtrace-style span, or
    a FallbackDatadogLLMObs. The optional redacted canonical receipt payload is
    attached as metadata receipts/<sha256>.json.

    With strict_receipts=True, the failure metadata and the 0.0 evaluation are
    written before IdemcoreReceiptError is raised (fail-closed).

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
        input_data=input_data,
        output_data=output_data,
        privacy_mode=privacy_mode,
        attach_receipt=attach_receipt,
        metadata=metadata,
        tags=tags,
        secrets=secrets,
    )
    emit_span_record(target, record, span=span, span_name=span_name, ml_app=ml_app)
    if strict_receipts and not verification.valid:
        error = IdemcoreReceiptError(
            f"Idemcore receipt verification failed: {verification.reason}",
            verification=verification,
        )
        error.span_record = record  # type: ignore[attr-defined]
        raise error
    return record


async def arecord_receipt_in_datadog(
    target: Any, receipt: Mapping[str, Any] | None, **kwargs: Any
) -> dict[str, Any]:
    """Async variant of record_receipt_in_datadog() (runs in a worker thread)."""
    return await asyncio.to_thread(record_receipt_in_datadog, target, receipt, **kwargs)


class _BaseDatadogClient:
    """Shared configuration, request building, and receipt handling."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str = DEFAULT_MODEL,
        base_url: str | None = None,
        llmobs: Any = None,
        enabled: bool = True,
        ml_app: str | None = None,
        span_name: str = DEFAULT_SPAN_NAME,
        metadata: Mapping[str, Any] | None = None,
        tags: Mapping[str, Any] | None = None,
        privacy_mode: bool = False,
        public_key: Any = None,
        verify_receipts: bool = True,
        strict_receipts: bool = False,
        attach_receipts: bool = False,
        record_spans: bool = True,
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
            self.llmobs: Any = NoOpDatadogLLMObs()
        elif llmobs is not None:
            self.llmobs = llmobs
        else:
            self.llmobs = FallbackDatadogLLMObs(ml_app=ml_app)

        self.ml_app = ml_app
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
        dd_key = os.environ.get(DD_ENV_KEY, "").strip()
        if len(dd_key) >= 4:
            out.append(dd_key)
        return out

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "User-Agent": f"idemcore-datadog/{PACKAGE_VERSION}",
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

        The Idemcore API key, the Datadog API key, and authorization values are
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
            input_data=_messages_as_llmobs(result.messages),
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
        self, result: ChatResult, options: Mapping[str, Any], span: Any = None
    ) -> dict[str, Any]:
        record = self._build_record(
            result,
            **{k: options[k] for k in ("privacy_mode", "metadata", "tags") if k in options},
        )
        target = options.get("llmobs") or self.llmobs
        if not self.enabled:
            target = self.llmobs
            span = None
        with self._record_lock:
            emit_span_record(
                target,
                record,
                span=span if span is not None else options.get("span"),
                span_name=self.span_name,
                ml_app=self.ml_app,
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
        options["llmobs"] = target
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
_CALL_OPTIONS = ("privacy_mode", "metadata", "tags", "llmobs", "span")


class IdemcoreDatadogClient(_BaseDatadogClient):
    """Synchronous Idemcore chat client that annotates Datadog LLM Observability spans.

    chat() sends a deterministic completion (temperature=0.0), verifies the
    signed receipt offline, and writes an LLM span with the receipt metadata
    and the idemcore_receipt_verified evaluation to the configured LLMObs
    target. With enabled=False no span is written, while inference and receipt
    verification still run. HTTP uses urllib.request or an injected transport.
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
        llmobs: Any = None,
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
            "llmobs": llmobs,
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


class AsyncIdemcoreDatadogClient(_BaseDatadogClient):
    """Asynchronous Idemcore chat client that annotates Datadog LLM Observability spans.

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
        llmobs: Any = None,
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
            "llmobs": llmobs,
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


def create_idemcore_datadog_client(**kwargs: Any) -> IdemcoreDatadogClient:
    """Create a synchronous IdemcoreDatadogClient."""
    return IdemcoreDatadogClient(**kwargs)


def create_async_idemcore_datadog_client(**kwargs: Any) -> AsyncIdemcoreDatadogClient:
    """Create an asynchronous AsyncIdemcoreDatadogClient."""
    return AsyncIdemcoreDatadogClient(**kwargs)


__all__ = [
    "DEFAULT_BASE_URL",
    "DEFAULT_MODEL",
    "DETERMINISTIC_TEMPERATURE",
    "IDEMCORE_ENV_BASE_URL",
    "IDEMCORE_ENV_KEY",
    "SUPPORTED_MODELS",
    "AsyncIdemcoreDatadogClient",
    "ChatResult",
    "IdemcoreAPIError",
    "IdemcoreConfigError",
    "IdemcoreDatadogClient",
    "IdemcoreError",
    "IdemcoreReceiptError",
    "arecord_receipt_in_datadog",
    "build_span_record",
    "create_async_idemcore_datadog_client",
    "create_idemcore_datadog_client",
    "emit_span_record",
    "record_receipt_in_datadog",
]
