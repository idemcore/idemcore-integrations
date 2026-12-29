"""Idemcore TruLens feedback providers with signed receipt verification."""

from __future__ import annotations

import asyncio
import copy
import inspect
import json
import math
import os
import re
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
from .receipts import (
    ReceiptLedger,
    ReceiptVerificationResult,
    compute_receipt_sha256,
    extract_receipt,
    verify_receipt,
)
from .recording import (
    FallbackTruLensRecorder,
    attach_trulens_entry,
    build_feedback_entry,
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
PACKAGE_VERSION = "0.1.1"

_RETRY_STATUS = frozenset({408, 409, 429, 500, 502, 503, 504})
_RESERVED_BODY_KEYS = frozenset({"temperature", "model", "messages", "stream"})

_SCORE_INSTRUCTION = (
    "Respond with a single number between 0 and 10, where 0 means the lowest "
    "quality and 10 means the highest quality."
)
_COT_INSTRUCTION = (
    'Respond with a JSON object {"reason": "<short explanation>", "score": <number '
    "between 0 and 10>}."
)
RELEVANCE_SYSTEM = "You evaluate how relevant a response is to a prompt. " + _SCORE_INSTRUCTION
GROUNDEDNESS_SYSTEM = (
    "You evaluate how well a statement is supported by the given source. " + _SCORE_INSTRUCTION
)
COHERENCE_SYSTEM = (
    "You evaluate how coherent, well structured, and consistent a text is. " + _SCORE_INSTRUCTION
)


class IdemcoreError(RuntimeError):
    """Base error raised by idemcore-trulens."""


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
    """Result of one Idemcore chat completion with its receipt proof."""

    content: str
    model: str
    response_id: str | None
    finish_reason: str | None
    usage: dict[str, Any] | None
    receipt: dict[str, Any] | None = field(repr=False)
    receipt_sha256: str | None
    verification: ReceiptVerificationResult
    raw: dict[str, Any] = field(repr=False)
    metadata: dict[str, Any] = field(default_factory=dict)
    feedback_entry: dict[str, Any] = field(default_factory=dict, repr=False)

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


@dataclass
class FeedbackScore:
    """A feedback score in [0.0, 1.0] with a non-sensitive reason and receipt metadata."""

    score: float
    reason: str
    feedback_name: str
    metadata: dict[str, Any] = field(default_factory=dict)
    feedback: dict[str, float] = field(default_factory=dict)
    receipt_sha256: str | None = None
    verified: bool = False
    key_id: str | None = None
    model: str | None = None
    response_id: str | None = None
    payload_path: str | None = None
    payload: dict[str, Any] | None = None
    written: list[str] = field(default_factory=list)

    def as_tuple(self) -> tuple[float, dict[str, Any]]:
        """Return (score, details) in the TruLens with-reasons style."""
        details: dict[str, Any] = {"reason": self.reason, "metadata": dict(self.metadata)}
        details.update(self.feedback)
        return self.score, details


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


_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")


def parse_score(text: Any) -> tuple[float, str]:
    """Parse a model score on a 0-10 scale into ([0.0, 1.0], reason).

    Accepts a bare number, a JSON object with "score" (and optional "reason"),
    or free text containing a number. Values are clamped to [0.0, 1.0].
    """
    raw = _content_to_text(text).strip()
    reason = ""
    value: float | None = None
    candidate = raw
    start, end = raw.find("{"), raw.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(raw[start : end + 1])
        except ValueError:
            obj = None
        if isinstance(obj, Mapping):
            if "score" in obj:
                candidate = str(obj.get("score"))
            if isinstance(obj.get("reason"), str):
                reason = obj["reason"]
    match = _NUMBER_RE.search(candidate)
    if match is None and candidate is not raw:
        match = _NUMBER_RE.search(raw)
    if match is not None:
        try:
            value = float(match.group(0))
        except ValueError:
            value = None
    if value is None or math.isnan(value):
        return 0.0, reason
    if value > 1.0:
        value = value / 10.0
    return max(0.0, min(1.0, value)), reason


def _source_text(source: Any) -> str:
    if isinstance(source, (list, tuple)):
        return "\n\n".join(_content_to_text(s) for s in source)
    return _content_to_text(source)


def record_receipt_in_trulens(
    target: Any,
    receipt: Mapping[str, Any] | None,
    *,
    verification: ReceiptVerificationResult | None = None,
    public_key: Any = None,
    expected_sha256: str | None = None,
    attach_receipt: bool = False,
    strict_receipts: bool = False,
    model: str | None = None,
    response_id: str | None = None,
    feedback_name: str | None = None,
    secrets: Any = None,
    extra_metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Record signed receipt metadata and the idemcore_receipt_verified feedback score.

    Verifies the receipt offline (unless verification is supplied), builds
    redacted metadata (idemcore.receipt.present, .sha256, .verified, .key_id,
    and .reason on failure) and feedback score 1.0 / 0.0, and attaches the
    entry to a duck-typed TruLens record, recorder, dict, or list. The optional
    redacted canonical receipt payload is attached as receipts/<sha256>.json.

    With strict_receipts=True, the failed metadata and 0.0 score are recorded
    first, then IdemcoreReceiptError is raised (fail-closed).
    """
    if verification is None:
        verification = verify_receipt(
            receipt, public_key=public_key, expected_sha256=expected_sha256
        )
    entry = build_feedback_entry(
        receipt,
        verification,
        receipt_sha256=expected_sha256,
        attach_receipt=attach_receipt,
        model=model,
        response_id=response_id,
        feedback_name=feedback_name,
        secrets=secrets,
        extra_metadata=extra_metadata,
    )
    entry["written"] = attach_trulens_entry(target, entry)
    if strict_receipts and not verification.valid:
        error = IdemcoreReceiptError(
            f"Idemcore receipt verification failed: {verification.reason}",
            verification=verification,
        )
        error.feedback_entry = entry  # type: ignore[attr-defined]
        raise error
    return entry


class _BaseTruLensProvider:
    """Shared configuration, request building, and receipt handling."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str = DEFAULT_MODEL,
        base_url: str | None = None,
        recorder: Any = None,
        metadata: Mapping[str, Any] | None = None,
        public_key: Any = None,
        verify_receipts: bool = True,
        strict_receipts: bool = False,
        attach_receipts: bool = False,
        record_feedback: bool = True,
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

        self.timeout = float(timeout)
        self.transport = transport
        self.recorder: Any = recorder if recorder is not None else FallbackTruLensRecorder()

        cleaned = (
            sanitize_metadata(dict(metadata), scrub=secrets_scrubber(self._secrets()))
            if metadata
            else {}
        )
        self._default_metadata: dict[str, Any] = cleaned if isinstance(cleaned, dict) else {}

        self.public_key = public_key
        self.verify_receipts = bool(verify_receipts)
        self.strict_receipts = bool(strict_receipts)
        self.attach_receipts = bool(attach_receipts)
        self.record_feedback = bool(record_feedback)
        self.receipt_log_path = Path(receipt_log_path) if receipt_log_path is not None else None
        self._ledger = ledger if ledger is not None else ReceiptLedger()
        self.max_retries = max(0, int(max_retries))
        self.system_prompt = system_prompt
        self._log_lock = threading.Lock()
        self._record_lock = threading.RLock()
        self._last_result: ChatResult | None = None
        self._last_score: FeedbackScore | None = None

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

    @property
    def last_score(self) -> FeedbackScore | None:
        """FeedbackScore of the most recent feedback evaluation, if any."""
        return self._last_score

    def _secrets(self) -> list[str]:
        return [self._api_key] if self._api_key else []

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "User-Agent": f"idemcore-trulens/{PACKAGE_VERSION}",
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

    def _finish(
        self,
        data: dict[str, Any],
        receipt: dict[str, Any] | None,
        digest: str | None,
        *,
        requested_model: str,
        record: bool,
        feedback_name: str | None = None,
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
            entry = self._ledger.record(
                receipt, receipt_sha256=digest, response_id=response_id, model=model
            )
            digest = entry.receipt_sha256
            self._append_receipt_log(receipt, digest=digest, response_id=response_id, model=model)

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
        metadata = dict(self._default_metadata)
        metadata["idemcore.temperature"] = DETERMINISTIC_TEMPERATURE
        result = ChatResult(
            content=content,
            model=model,
            response_id=response_id,
            finish_reason=finish_reason,
            usage=usage,
            receipt=copy.deepcopy(receipt) if receipt is not None else None,
            receipt_sha256=digest if receipt is not None else None,
            verification=verification,
            raw=data,
            metadata=metadata,
        )
        self._last_result = result
        if record and self.record_feedback:
            result.feedback_entry = self._record_result(result, feedback_name=feedback_name)
        if self.strict_receipts and not verification.valid:
            if not result.feedback_entry:
                result.feedback_entry = self._record_result(result, feedback_name=feedback_name)
            error = IdemcoreReceiptError(
                f"Idemcore receipt verification failed: {verification.reason}",
                verification=verification,
            )
            error.chat_result = result  # type: ignore[attr-defined]
            raise error
        return result

    def _record_result(
        self, result: ChatResult, *, feedback_name: str | None = None
    ) -> dict[str, Any]:
        entry = build_feedback_entry(
            result.receipt,
            result.verification,
            receipt_sha256=result.receipt_sha256,
            attach_receipt=self.attach_receipts,
            model=result.model,
            response_id=result.response_id,
            feedback_name=feedback_name,
            secrets=self._secrets(),
            extra_metadata=result.metadata,
        )
        with self._record_lock:
            entry["written"] = attach_trulens_entry(self.recorder, entry)
        return entry

    def record_receipt(
        self,
        target: Any = None,
        result: ChatResult | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Record the receipt of a result (default: the last completion) on a target.

        target defaults to this provider's recorder. strict_receipts defaults to
        the provider setting.
        """
        chosen = result if result is not None else self._last_result
        kwargs.setdefault("strict_receipts", self.strict_receipts)
        kwargs.setdefault("attach_receipt", self.attach_receipts)
        kwargs.setdefault("secrets", self._secrets())
        kwargs.setdefault("public_key", self.public_key)
        receipt = chosen.receipt if chosen is not None else None
        if chosen is not None:
            kwargs.setdefault("verification", chosen.verification)
            kwargs.setdefault("expected_sha256", chosen.receipt_sha256)
            kwargs.setdefault("model", chosen.model)
            kwargs.setdefault("response_id", chosen.response_id)
        return record_receipt_in_trulens(
            self.recorder if target is None else target, receipt, **kwargs
        )

    # ------------------------------------------------------- scoring logic
    @staticmethod
    def _feedback_messages(
        system_prompt: str, user_prompt: str, *, with_reasons: bool
    ) -> list[dict[str, Any]]:
        system = system_prompt
        if with_reasons and _COT_INSTRUCTION not in system:
            system = f"{system}\n{_COT_INSTRUCTION}"
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user_prompt},
        ]

    def _score_from_result(
        self, result: ChatResult, feedback_name: str, *, with_reasons: bool
    ) -> FeedbackScore:
        scrub = secrets_scrubber(self._secrets())
        score, reason = parse_score(result.content)
        if not with_reasons and not reason:
            reason = ""
        cleaned = sanitize_metadata(reason, scrub=scrub) if reason else ""
        entry = result.feedback_entry or self._record_result(result, feedback_name=feedback_name)
        meta = dict(entry.get("metadata", {}))
        out = FeedbackScore(
            score=score,
            reason=str(cleaned),
            feedback_name=feedback_name,
            metadata=meta,
            feedback=dict(entry.get("feedback", {})),
            receipt_sha256=result.receipt_sha256,
            verified=result.verified,
            key_id=result.key_id,
            model=result.model,
            response_id=result.response_id,
            written=list(entry.get("written", [])),
        )
        if "payloads" in entry:
            path, payload = next(iter(entry["payloads"].items()))
            out.payload_path = path
            out.payload = payload
        self._last_score = out
        return out


def _relevance_user(prompt: Any, response: Any) -> str:
    return f"Prompt:\n{_content_to_text(prompt)}\n\nResponse:\n{_content_to_text(response)}"


def _groundedness_user(source: Any, statement: Any) -> str:
    return f"Source:\n{_source_text(source)}\n\nStatement:\n{_content_to_text(statement)}"


def _coherence_user(text: Any) -> str:
    return f"Text:\n{_content_to_text(text)}"


def _completion_options(kwargs: dict[str, Any]) -> dict[str, Any]:
    """Map provider call kwargs; a temperature from TruLens is overridden to 0.0."""
    opts: dict[str, Any] = {}
    for key in ("temperature", "model", "max_tokens", "stop"):
        if key in kwargs:
            opts[key] = kwargs.pop(key)
    if "temperature" in opts and opts["temperature"] is not None:
        try:
            if float(opts["temperature"]) != DETERMINISTIC_TEMPERATURE:
                opts["temperature"] = DETERMINISTIC_TEMPERATURE
        except (TypeError, ValueError) as exc:
            raise IdemcoreConfigError("temperature must be a number.") from exc
    extra = {k: v for k, v in kwargs.items() if k not in ("stream", "n", "seed", "response_format")}
    if extra:
        opts["extra_body"] = extra
    return opts


class IdemcoreTruLensProvider(_BaseTruLensProvider):
    """Synchronous TruLens-compatible feedback provider backed by Idemcore.

    Implements the TruLens OpenAI-style feedback provider surface:
    _create_chat_completion(), relevance(), groundedness(), coherence(), and
    custom prompt scoring helpers. HTTP uses urllib.request or an injected
    transport callable (method, url, headers, body, timeout).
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
        feedback_name: str | None = None,
        system_prompt: str | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        """Send a chat completion and return the full ChatResult with receipt proof."""
        payload = self.build_payload(messages, prompt=prompt, system_prompt=system_prompt, **kwargs)
        response = self._send(self.endpoint, self._headers(), encode_json(payload))
        data, receipt, digest = self._parse(response)
        return self._finish(
            data,
            receipt,
            digest,
            requested_model=payload["model"],
            record=record,
            feedback_name=feedback_name,
        )

    chat = chat_result

    def _create_chat_completion(
        self,
        prompt: Any = None,
        messages: str | Mapping[str, Any] | Sequence[Any] | None = None,
        **kwargs: Any,
    ) -> str:
        """TruLens provider hook: run a completion and return the response text."""
        return self.chat_result(messages, prompt=prompt, **_completion_options(kwargs)).content

    def _score(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        feedback_name: str,
        with_reasons: bool,
        **kwargs: Any,
    ) -> FeedbackScore:
        messages = self._feedback_messages(system_prompt, user_prompt, with_reasons=with_reasons)
        result = self.chat_result(messages, feedback_name=feedback_name, **kwargs)
        return self._score_from_result(result, feedback_name, with_reasons=with_reasons)

    def score_prompt(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        feedback_name: str = "score_prompt",
        with_reasons: bool = False,
        **kwargs: Any,
    ) -> float:
        """Score a custom prompt and return a float in [0.0, 1.0]."""
        return self._score(
            system_prompt,
            user_prompt,
            feedback_name=feedback_name,
            with_reasons=with_reasons,
            **kwargs,
        ).score

    def score_custom(self, system_prompt: str, user_prompt: str, **kwargs: Any) -> float:
        """Score a custom rubric prompt and return a float in [0.0, 1.0]."""
        kwargs.setdefault("feedback_name", "score_custom")
        return self.score_prompt(system_prompt, user_prompt, **kwargs)

    def score_custom_with_reasons(
        self, system_prompt: str, user_prompt: str, **kwargs: Any
    ) -> tuple[float, dict[str, Any]]:
        """Score a custom rubric prompt; return (score, {reason, metadata, ...})."""
        kwargs.setdefault("feedback_name", "score_custom")
        return self._score(system_prompt, user_prompt, with_reasons=True, **kwargs).as_tuple()

    def score_prompt_with_reasons(
        self, system_prompt: str, user_prompt: str, **kwargs: Any
    ) -> tuple[float, dict[str, Any]]:
        kwargs.setdefault("feedback_name", "score_prompt")
        return self._score(system_prompt, user_prompt, with_reasons=True, **kwargs).as_tuple()

    def relevance(self, prompt: Any, response: Any, **kwargs: Any) -> float:
        """TruLens relevance feedback score in [0.0, 1.0]."""
        return self.score_prompt(
            RELEVANCE_SYSTEM,
            _relevance_user(prompt, response),
            feedback_name="relevance",
            **kwargs,
        )

    def relevance_with_cot_reasons(
        self, prompt: Any, response: Any, **kwargs: Any
    ) -> tuple[float, dict[str, Any]]:
        """Relevance score with a non-sensitive reason and receipt metadata."""
        return self.score_prompt_with_reasons(
            RELEVANCE_SYSTEM,
            _relevance_user(prompt, response),
            feedback_name="relevance",
            **kwargs,
        )

    def groundedness(self, source: Any, statement: Any, **kwargs: Any) -> float:
        """TruLens groundedness feedback score in [0.0, 1.0]."""
        return self.score_prompt(
            GROUNDEDNESS_SYSTEM,
            _groundedness_user(source, statement),
            feedback_name="groundedness",
            **kwargs,
        )

    def groundedness_measure_with_cot_reasons(
        self, source: Any, statement: Any, **kwargs: Any
    ) -> tuple[float, dict[str, Any]]:
        """Groundedness score with a non-sensitive reason and receipt metadata."""
        return self.score_prompt_with_reasons(
            GROUNDEDNESS_SYSTEM,
            _groundedness_user(source, statement),
            feedback_name="groundedness",
            **kwargs,
        )

    groundedness_with_cot_reasons = groundedness_measure_with_cot_reasons

    def coherence(self, text: Any, **kwargs: Any) -> float:
        """TruLens coherence feedback score in [0.0, 1.0]."""
        return self.score_prompt(
            COHERENCE_SYSTEM, _coherence_user(text), feedback_name="coherence", **kwargs
        )

    def coherence_with_cot_reasons(self, text: Any, **kwargs: Any) -> tuple[float, dict[str, Any]]:
        """Coherence score with a non-sensitive reason and receipt metadata."""
        return self.score_prompt_with_reasons(
            COHERENCE_SYSTEM, _coherence_user(text), feedback_name="coherence", **kwargs
        )

    def close(self) -> None:
        """No persistent connections are held; provided for API symmetry."""

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class AsyncIdemcoreTruLensProvider(_BaseTruLensProvider):
    """Asynchronous TruLens-compatible feedback provider backed by Idemcore.

    Async methods are prefixed with a (arelevance, agroundedness, ...). The
    TruLens-style names relevance(), groundedness(), coherence(), and
    _create_chat_completion() are async here and return awaitables. Requests
    run the standard-library transport in asyncio.to_thread unless an async
    transport callable is injected.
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
        feedback_name: str | None = None,
        system_prompt: str | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        """Send an async chat completion and return the full ChatResult."""
        payload = self.build_payload(messages, prompt=prompt, system_prompt=system_prompt, **kwargs)
        response = await self._send(self.endpoint, self._headers(), encode_json(payload))
        data, receipt, digest = self._parse(response)
        return self._finish(
            data,
            receipt,
            digest,
            requested_model=payload["model"],
            record=record,
            feedback_name=feedback_name,
        )

    achat = achat_result
    chat_result = achat_result
    chat = achat_result

    async def _create_chat_completion(
        self,
        prompt: Any = None,
        messages: str | Mapping[str, Any] | Sequence[Any] | None = None,
        **kwargs: Any,
    ) -> str:
        """Async TruLens provider hook returning the response text."""
        return (
            await self.achat_result(messages, prompt=prompt, **_completion_options(kwargs))
        ).content

    async def _score(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        feedback_name: str,
        with_reasons: bool,
        **kwargs: Any,
    ) -> FeedbackScore:
        messages = self._feedback_messages(system_prompt, user_prompt, with_reasons=with_reasons)
        result = await self.achat_result(messages, feedback_name=feedback_name, **kwargs)
        return self._score_from_result(result, feedback_name, with_reasons=with_reasons)

    async def ascore_prompt(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        feedback_name: str = "score_prompt",
        with_reasons: bool = False,
        **kwargs: Any,
    ) -> float:
        return (
            await self._score(
                system_prompt,
                user_prompt,
                feedback_name=feedback_name,
                with_reasons=with_reasons,
                **kwargs,
            )
        ).score

    score_prompt = ascore_prompt

    async def ascore_custom(self, system_prompt: str, user_prompt: str, **kwargs: Any) -> float:
        kwargs.setdefault("feedback_name", "score_custom")
        return await self.ascore_prompt(system_prompt, user_prompt, **kwargs)

    score_custom = ascore_custom

    async def ascore_custom_with_reasons(
        self, system_prompt: str, user_prompt: str, **kwargs: Any
    ) -> tuple[float, dict[str, Any]]:
        kwargs.setdefault("feedback_name", "score_custom")
        return (
            await self._score(system_prompt, user_prompt, with_reasons=True, **kwargs)
        ).as_tuple()

    score_custom_with_reasons = ascore_custom_with_reasons

    async def arelevance(self, prompt: Any, response: Any, **kwargs: Any) -> float:
        return await self.ascore_prompt(
            RELEVANCE_SYSTEM, _relevance_user(prompt, response), feedback_name="relevance", **kwargs
        )

    relevance = arelevance

    async def arelevance_with_cot_reasons(
        self, prompt: Any, response: Any, **kwargs: Any
    ) -> tuple[float, dict[str, Any]]:
        return (
            await self._score(
                RELEVANCE_SYSTEM,
                _relevance_user(prompt, response),
                feedback_name="relevance",
                with_reasons=True,
                **kwargs,
            )
        ).as_tuple()

    relevance_with_cot_reasons = arelevance_with_cot_reasons

    async def agroundedness(self, source: Any, statement: Any, **kwargs: Any) -> float:
        return await self.ascore_prompt(
            GROUNDEDNESS_SYSTEM,
            _groundedness_user(source, statement),
            feedback_name="groundedness",
            **kwargs,
        )

    groundedness = agroundedness

    async def agroundedness_measure_with_cot_reasons(
        self, source: Any, statement: Any, **kwargs: Any
    ) -> tuple[float, dict[str, Any]]:
        return (
            await self._score(
                GROUNDEDNESS_SYSTEM,
                _groundedness_user(source, statement),
                feedback_name="groundedness",
                with_reasons=True,
                **kwargs,
            )
        ).as_tuple()

    groundedness_measure_with_cot_reasons = agroundedness_measure_with_cot_reasons
    groundedness_with_cot_reasons = agroundedness_measure_with_cot_reasons

    async def acoherence(self, text: Any, **kwargs: Any) -> float:
        return await self.ascore_prompt(
            COHERENCE_SYSTEM, _coherence_user(text), feedback_name="coherence", **kwargs
        )

    coherence = acoherence

    async def acoherence_with_cot_reasons(
        self, text: Any, **kwargs: Any
    ) -> tuple[float, dict[str, Any]]:
        return (
            await self._score(
                COHERENCE_SYSTEM,
                _coherence_user(text),
                feedback_name="coherence",
                with_reasons=True,
                **kwargs,
            )
        ).as_tuple()

    coherence_with_cot_reasons = acoherence_with_cot_reasons

    async def aclose(self) -> None:
        """No persistent connections are held; provided for API symmetry."""

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()
