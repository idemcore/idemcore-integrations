"""Idemcore PostHog LLM Analytics clients with signed receipt verification."""

from __future__ import annotations

import asyncio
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
from ._posthog import (
    AI_GENERATION_EVENT,
    DEFAULT_POSTHOG_HOST,
    POSTHOG_ENV_HOST,
    POSTHOG_ENV_KEY,
    FallbackPostHogRecorder,
    PostHogCaptureClient,
    emit_event,
    new_id,
    plain,
)
from .receipts import (
    ReceiptLedger,
    ReceiptVerificationResult,
    compute_receipt_sha256,
    extract_receipt,
    verify_receipt,
)
from .redaction import (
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
DETERMINISTIC_TEMPERATURE = 0.0
DEFAULT_TIMEOUT = 120.0
DEFAULT_MAX_RETRIES = 2
DEFAULT_DISTINCT_ID = "idemcore"
PACKAGE_VERSION = "0.1.1"
PRIVACY_REDACTED = "[redacted]"

AI_TRACE_ID = "$ai_trace_id"
AI_SPAN_ID = "$ai_span_id"
AI_PARENT_ID = "$ai_parent_id"
AI_MODEL = "$ai_model"
AI_PROVIDER = "$ai_provider"
AI_INPUT = "$ai_input"
AI_OUTPUT_CHOICES = "$ai_output_choices"
AI_HTTP_STATUS = "$ai_http_status"
AI_PROVIDER_VALUE = "idemcore"

AI_PROPERTY_KEYS: tuple[str, ...] = (
    AI_TRACE_ID,
    AI_SPAN_ID,
    AI_MODEL,
    AI_PROVIDER,
    AI_INPUT,
    AI_OUTPUT_CHOICES,
    AI_HTTP_STATUS,
)

_RETRY_STATUS = frozenset({408, 409, 429, 500, 502, 503, 504})
_RESERVED_BODY_KEYS = frozenset({"temperature", "model", "messages", "stream"})


class IdemcoreError(RuntimeError):
    """Base error raised by idemcore-posthog."""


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
    """Result of one Idemcore chat completion with its receipt proof and PostHog event."""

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
    trace_id: str | None = None
    span_id: str | None = None
    event: dict[str, Any] = field(default_factory=dict, repr=False)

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
    def properties(self) -> dict[str, Any]:
        """Properties of the emitted $ai_generation event (empty when not recorded)."""
        props = self.event.get("properties") if isinstance(self.event, Mapping) else None
        return copy.deepcopy(dict(props)) if isinstance(props, Mapping) else {}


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


def build_ai_generation_event(
    receipt: Mapping[str, Any] | None,
    verification: ReceiptVerificationResult,
    *,
    receipt_sha256: str | None = None,
    model: str | None = None,
    ai_input: Any = None,
    output_choices: Any = None,
    http_status: int | None = None,
    trace_id: str | None = None,
    span_id: str | None = None,
    parent_id: str | None = None,
    distinct_id: str | None = None,
    privacy_mode: bool = False,
    attach_receipt: bool = False,
    properties: Mapping[str, Any] | None = None,
    secrets: Any = None,
) -> dict[str, Any]:
    """Build a redacted PostHog LLM Analytics $ai_generation event.

    The event carries the standard PostHog LLM Analytics properties
    ($ai_trace_id, $ai_span_id, $ai_model, $ai_provider "idemcore", $ai_input,
    $ai_output_choices, $ai_http_status), the signed receipt properties
    (idemcore.receipt.present, .sha256, .verified, .key_id, plus .reason on
    failure), and the numeric score idemcore_receipt_verified (1.0 verified,
    0.0 otherwise). Secret-named keys and configured API key values are
    removed from properties. With privacy_mode=True, $ai_input and
    $ai_output_choices are omitted while receipt hashes and proofs stay.
    """
    scrub = secrets_scrubber(secrets)
    present = isinstance(receipt, Mapping) and bool(receipt)
    meta = receipt_metadata(receipt, verification, receipt_sha256=receipt_sha256)
    props: dict[str, Any] = {}
    if properties:
        cleaned = sanitize_metadata(plain(dict(properties)), scrub=scrub)
        if isinstance(cleaned, dict):
            props.update(cleaned)
    props[AI_TRACE_ID] = trace_id or new_id()
    props[AI_SPAN_ID] = span_id or new_id()
    if parent_id is not None:
        props[AI_PARENT_ID] = str(parent_id)
    props[AI_MODEL] = str(model) if model is not None else ""
    props[AI_PROVIDER] = AI_PROVIDER_VALUE
    if http_status is not None:
        props[AI_HTTP_STATUS] = int(http_status)
    if privacy_mode:
        props.pop(AI_INPUT, None)
        props.pop(AI_OUTPUT_CHOICES, None)
    else:
        if ai_input is not None:
            props[AI_INPUT] = plain(ai_input)
        if output_choices is not None:
            props[AI_OUTPUT_CHOICES] = plain(output_choices)
    props.update(meta)
    props[SCORE_RECEIPT_VERIFIED] = 1.0 if meta.get(KEY_RECEIPT_VERIFIED) else 0.0
    if attach_receipt and present:
        digest = meta.get(KEY_RECEIPT_SHA256) or compute_receipt_sha256(receipt)  # type: ignore[arg-type]
        path = canonical_payload_path(str(digest))
        if path is not None:
            props[path] = payload_receipt(receipt)  # type: ignore[arg-type]
    cleaned_props = sanitize_metadata(props, drop_signature=True, scrub=scrub)
    cleaned_props = cleaned_props if isinstance(cleaned_props, dict) else {}
    # sanitize_metadata keeps numbers; booleans of receipt flags are preserved.
    event: dict[str, Any] = {
        "event": AI_GENERATION_EVENT,
        "distinct_id": str(distinct_id) if distinct_id is not None else DEFAULT_DISTINCT_ID,
        "properties": cleaned_props,
    }
    if scrub is not None:
        event["distinct_id"] = scrub.sub(PRIVACY_REDACTED, event["distinct_id"])
    return event


def record_receipt_in_posthog(
    target: Any,
    receipt: Mapping[str, Any] | None,
    *,
    verification: ReceiptVerificationResult | None = None,
    public_key: Any = None,
    expected_sha256: str | None = None,
    model: str | None = None,
    ai_input: Any = None,
    output_choices: Any = None,
    http_status: int | None = None,
    trace_id: str | None = None,
    span_id: str | None = None,
    parent_id: str | None = None,
    distinct_id: str | None = None,
    privacy_mode: bool = False,
    attach_receipt: bool = False,
    strict_receipts: bool = False,
    properties: Mapping[str, Any] | None = None,
    secrets: Any = None,
) -> dict[str, Any]:
    """Emit a PostHog $ai_generation event with signed receipt properties.

    Verifies the receipt offline (unless verification is supplied), builds the
    redacted event, and sends it to a duck-typed posthog.capture(...) client,
    a PostHogCaptureClient, a FallbackPostHogRecorder, a list, or a dict. The
    optional redacted canonical receipt payload is attached as the property
    receipts/<sha256>.json.

    With strict_receipts=True, the failed event (idemcore.receipt.verified
    False, idemcore_receipt_verified 0.0) is emitted before the error, then
    IdemcoreReceiptError is raised (fail-closed).

    Returns the emitted event; event["written"] lists the places written.
    """
    if verification is None:
        verification = verify_receipt(
            receipt, public_key=public_key, expected_sha256=expected_sha256
        )
    event = build_ai_generation_event(
        receipt,
        verification,
        receipt_sha256=expected_sha256,
        model=model,
        ai_input=ai_input,
        output_choices=output_choices,
        http_status=http_status,
        trace_id=trace_id,
        span_id=span_id,
        parent_id=parent_id,
        distinct_id=distinct_id,
        privacy_mode=privacy_mode,
        attach_receipt=attach_receipt,
        properties=properties,
        secrets=secrets,
    )
    written, _ = emit_event(target, event)
    event["written"] = written
    if strict_receipts and not verification.valid:
        error = IdemcoreReceiptError(
            f"Idemcore receipt verification failed: {verification.reason}",
            verification=verification,
        )
        error.event = event  # type: ignore[attr-defined]
        raise error
    return event


async def arecord_receipt_in_posthog(
    target: Any, receipt: Mapping[str, Any] | None, **kwargs: Any
) -> dict[str, Any]:
    """Async variant of record_receipt_in_posthog().

    Uses PostHogCaptureClient.acapture_event() for HTTP targets; other targets
    are handled like the sync helper, awaiting a capture() that returns an
    awaitable.
    """
    strict = bool(kwargs.pop("strict_receipts", False))
    verification = kwargs.pop("verification", None)
    if verification is None:
        verification = verify_receipt(
            receipt,
            public_key=kwargs.get("public_key"),
            expected_sha256=kwargs.get("expected_sha256"),
        )
    kwargs.pop("public_key", None)
    if isinstance(target, PostHogCaptureClient):
        event = build_ai_generation_event(
            receipt,
            verification,
            receipt_sha256=kwargs.pop("expected_sha256", None),
            **kwargs,
        )
        ok = await target.acapture_event(event)
        event["written"] = ["PostHogCaptureClient"] if ok else []
    else:
        event = record_receipt_in_posthog(
            target, receipt, verification=verification, strict_receipts=False, **kwargs
        )
    if strict and not verification.valid:
        error = IdemcoreReceiptError(
            f"Idemcore receipt verification failed: {verification.reason}",
            verification=verification,
        )
        error.event = event  # type: ignore[attr-defined]
        raise error
    return event


class _BasePostHogClient:
    """Shared configuration, request building, and receipt handling."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str = DEFAULT_MODEL,
        base_url: str | None = None,
        posthog_client: Any = None,
        posthog_api_key: str | None = None,
        posthog_host: str | None = None,
        posthog_transport: Any = None,
        distinct_id: str | None = None,
        trace_id: str | None = None,
        properties: Mapping[str, Any] | None = None,
        privacy_mode: bool = False,
        public_key: Any = None,
        verify_receipts: bool = True,
        strict_receipts: bool = False,
        attach_receipts: bool = False,
        record_events: bool = True,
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

        self._posthog_api_key = (
            posthog_api_key if posthog_api_key is not None else os.environ.get(POSTHOG_ENV_KEY, "")
        ).strip()
        if posthog_client is not None:
            self.posthog_client: Any = posthog_client
        elif self._posthog_api_key:
            host = (
                posthog_host
                if posthog_host is not None
                else os.environ.get(POSTHOG_ENV_HOST, DEFAULT_POSTHOG_HOST)
            )
            self.posthog_client = PostHogCaptureClient(
                self._posthog_api_key,
                host=host,
                transport=posthog_transport,
                secrets=[self._api_key],
            )
        else:
            self.posthog_client = FallbackPostHogRecorder()

        self.distinct_id = distinct_id
        self.trace_id = trace_id
        self.privacy_mode = bool(privacy_mode)
        self.timeout = float(timeout)
        self.transport = transport

        self._custom_properties: dict[str, Any] = dict(properties) if properties else {}

        self.public_key = public_key
        self.verify_receipts = bool(verify_receipts)
        self.strict_receipts = bool(strict_receipts)
        self.attach_receipts = bool(attach_receipts)
        self.record_events = bool(record_events)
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
        if self._posthog_api_key:
            out.append(self._posthog_api_key)
        return out

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "User-Agent": f"idemcore-posthog/{PACKAGE_VERSION}",
        }

    @staticmethod
    def _retry_delay(attempt: int) -> float:
        return float(min(0.25 * (2**attempt), 2.0))

    def __repr__(self) -> str:
        return f"{type(self).__name__}(model={self.model!r})"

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

        The Idemcore and PostHog API keys and authorization values are scrubbed
        if they were ever echoed into a receipt. The signature and public key
        stay so the stored receipt can still be verified offline.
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

    def _build_event(
        self,
        result: ChatResult,
        *,
        trace_id: str | None = None,
        span_id: str | None = None,
        parent_id: str | None = None,
        distinct_id: str | None = None,
        privacy_mode: bool | None = None,
        properties: Mapping[str, Any] | None = None,
        attach_receipt: bool | None = None,
    ) -> dict[str, Any]:
        custom = dict(self._custom_properties)
        if properties:
            custom.update(dict(properties))
        choices = _output_choices(result.raw, result.content)
        return build_ai_generation_event(
            result.receipt,
            result.verification,
            receipt_sha256=result.receipt_sha256,
            model=result.model,
            ai_input=result.messages,
            output_choices=choices,
            http_status=result.status_code,
            trace_id=trace_id or self.trace_id,
            span_id=span_id,
            parent_id=parent_id,
            distinct_id=distinct_id or self.distinct_id,
            privacy_mode=self.privacy_mode if privacy_mode is None else bool(privacy_mode),
            attach_receipt=self.attach_receipts if attach_receipt is None else attach_receipt,
            properties=custom,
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

    def record_receipt(
        self, target: Any = None, result: ChatResult | None = None, **kwargs: Any
    ) -> dict[str, Any]:
        """Emit the $ai_generation event of a result (default: the last completion).

        target defaults to this client's PostHog target.
        """
        chosen = result if result is not None else self._last_result
        if chosen is None:
            raise IdemcoreConfigError("No completion is available to record.")
        kwargs.setdefault("strict_receipts", self.strict_receipts)
        event = self._build_event(
            chosen, **{k: kwargs.pop(k) for k in list(kwargs) if k in _EVENT_OPTIONS}
        )
        strict = bool(kwargs.pop("strict_receipts", False))
        written, _ = emit_event(self.posthog_client if target is None else target, event)
        event["written"] = written
        if strict and not chosen.verification.valid:
            error = IdemcoreReceiptError(
                f"Idemcore receipt verification failed: {chosen.verification.reason}",
                verification=chosen.verification,
            )
            error.event = event  # type: ignore[attr-defined]
            raise error
        return event


_EVENT_OPTIONS = frozenset(
    {
        "trace_id",
        "span_id",
        "parent_id",
        "distinct_id",
        "privacy_mode",
        "properties",
        "attach_receipt",
    }
)


class IdemcorePostHogClient(_BasePostHogClient):
    """Synchronous Idemcore chat client that emits PostHog LLM Analytics events.

    chat() sends a deterministic completion (temperature=0.0), verifies the
    signed receipt offline, and emits a $ai_generation event with the receipt
    properties and the idemcore_receipt_verified score to the configured
    PostHog target. HTTP uses urllib.request or an injected transport.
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

    def _emit(self, result: ChatResult, options: Mapping[str, Any]) -> dict[str, Any]:
        event = self._build_event(result, **dict(options))
        with self._record_lock:
            written, _ = emit_event(self.posthog_client, event)
        event["written"] = written
        return event

    def chat_result(
        self,
        messages: str | Mapping[str, Any] | Sequence[Any] | None = None,
        *,
        prompt: Any = None,
        record: bool = True,
        system_prompt: str | None = None,
        trace_id: str | None = None,
        span_id: str | None = None,
        parent_id: str | None = None,
        distinct_id: str | None = None,
        privacy_mode: bool | None = None,
        properties: Mapping[str, Any] | None = None,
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
            "trace_id": trace_id,
            "span_id": span_id,
            "parent_id": parent_id,
            "distinct_id": distinct_id,
            "privacy_mode": privacy_mode,
            "properties": properties,
        }
        failed_strict = self.strict_receipts and not result.verification.valid
        if (record and self.record_events) or failed_strict:
            result.event = self._emit(result, options)
        self._raise_strict(result)
        return result

    chat = chat_result

    def close(self) -> None:
        """No persistent connections are held; provided for API symmetry."""

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class AsyncIdemcorePostHogClient(_BasePostHogClient):
    """Asynchronous Idemcore chat client that emits PostHog LLM Analytics events.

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

    async def _emit(self, result: ChatResult, options: Mapping[str, Any]) -> dict[str, Any]:
        event = self._build_event(result, **dict(options))
        if isinstance(self.posthog_client, PostHogCaptureClient):
            ok = await self.posthog_client.acapture_event(event)
            written = ["PostHogCaptureClient"] if ok else []
        else:
            with self._record_lock:
                written, raw = emit_event(self.posthog_client, event)
            if inspect.isawaitable(raw):
                await raw
        event["written"] = written
        return event

    async def achat_result(
        self,
        messages: str | Mapping[str, Any] | Sequence[Any] | None = None,
        *,
        prompt: Any = None,
        record: bool = True,
        system_prompt: str | None = None,
        trace_id: str | None = None,
        span_id: str | None = None,
        parent_id: str | None = None,
        distinct_id: str | None = None,
        privacy_mode: bool | None = None,
        properties: Mapping[str, Any] | None = None,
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
            "trace_id": trace_id,
            "span_id": span_id,
            "parent_id": parent_id,
            "distinct_id": distinct_id,
            "privacy_mode": privacy_mode,
            "properties": properties,
        }
        failed_strict = self.strict_receipts and not result.verification.valid
        if (record and self.record_events) or failed_strict:
            result.event = await self._emit(result, options)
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


def create_idemcore_posthog_client(**kwargs: Any) -> IdemcorePostHogClient:
    """Create a synchronous IdemcorePostHogClient."""
    return IdemcorePostHogClient(**kwargs)


def create_async_idemcore_posthog_client(**kwargs: Any) -> AsyncIdemcorePostHogClient:
    """Create an asynchronous AsyncIdemcorePostHogClient."""
    return AsyncIdemcorePostHogClient(**kwargs)


__all__ = [
    "AI_GENERATION_EVENT",
    "AI_HTTP_STATUS",
    "AI_INPUT",
    "AI_MODEL",
    "AI_OUTPUT_CHOICES",
    "AI_PARENT_ID",
    "AI_PROPERTY_KEYS",
    "AI_PROVIDER",
    "AI_SPAN_ID",
    "AI_TRACE_ID",
    "DEFAULT_BASE_URL",
    "DEFAULT_MODEL",
    "DETERMINISTIC_TEMPERATURE",
    "IDEMCORE_ENV_BASE_URL",
    "IDEMCORE_ENV_KEY",
    "SUPPORTED_MODELS",
    "AsyncIdemcorePostHogClient",
    "ChatResult",
    "IdemcoreAPIError",
    "IdemcoreConfigError",
    "IdemcoreError",
    "IdemcorePostHogClient",
    "IdemcoreReceiptError",
    "arecord_receipt_in_posthog",
    "build_ai_generation_event",
    "create_async_idemcore_posthog_client",
    "create_idemcore_posthog_client",
    "record_receipt_in_posthog",
]
