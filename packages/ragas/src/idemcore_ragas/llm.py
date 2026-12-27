"""Ragas `BaseRagasLLM` backed by the Idemcore chat API with signed receipts."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import httpx

from ._compat import Generation, LLMResult, RagasLLMBase
from .receipts import ReceiptEntry, ReceiptLedger, extract_receipt

logger = logging.getLogger(__name__)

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
PACKAGE_VERSION = "0.1.0"

FINISHED_REASONS = frozenset({"stop", "tool_calls"})
_RETRY_STATUS = frozenset({408, 409, 429, 500, 502, 503, 504})

# Request fields this client sets itself or does not forward.
_RESERVED_BODY_KEYS = frozenset({"temperature", "model", "messages", "stream", "n"})


class IdemcoreError(RuntimeError):
    """Base error raised by idemcore-ragas."""


class IdemcoreConfigError(IdemcoreError):
    """Raised when configuration such as the API key, model, or `n` is invalid."""


class IdemcoreAPIError(IdemcoreError):
    """Raised when the Idemcore API returns an error or an unusable response."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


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


def _message_to_dict(message: Any) -> dict[str, Any]:
    if isinstance(message, Mapping):
        return {
            "role": str(message.get("role") or "user"),
            "content": _content_to_text(message.get("content")),
        }
    role = getattr(message, "role", None)
    if role is None:
        msg_type = getattr(message, "type", None)
        role = {"human": "user", "ai": "assistant", "system": "system"}.get(str(msg_type), "user")
    return {"role": str(role), "content": _content_to_text(getattr(message, "content", ""))}


def prompt_to_messages(prompt: Any) -> list[dict[str, Any]]:
    """Convert a Ragas `PromptValue`, plain string, or message list to chat messages."""
    if prompt is None:
        return [{"role": "user", "content": ""}]
    if isinstance(prompt, str):
        return [{"role": "user", "content": prompt}]
    to_messages = getattr(prompt, "to_messages", None)
    if callable(to_messages):
        try:
            converted = to_messages()
        except Exception:  # noqa: BLE001 - defensive
            converted = None
        if isinstance(converted, Sequence) and not isinstance(converted, (str, bytes)):
            return [_message_to_dict(m) for m in converted]
    to_string = getattr(prompt, "to_string", None)
    if callable(to_string):
        return [{"role": "user", "content": _content_to_text(to_string())}]
    if isinstance(prompt, Mapping):
        return [_message_to_dict(prompt)]
    if isinstance(prompt, Sequence) and not isinstance(prompt, (str, bytes)):
        return [_message_to_dict(m) for m in prompt]
    return [{"role": "user", "content": str(prompt)}]


def _error_message(response: httpx.Response) -> str:
    try:
        data = response.json()
    except ValueError:
        text = response.text.strip()
        return text[:500] if text else (response.reason_phrase or "request failed")
    if isinstance(data, Mapping):
        err = data.get("error")
        if isinstance(err, Mapping):
            return str(err.get("message") or err)
        if isinstance(err, str):
            return err
        if isinstance(data.get("message"), str):
            return data["message"]
    return response.reason_phrase or "request failed"


def _normalise_stop(stop: Any) -> list[str] | None:
    if stop is None:
        return None
    if isinstance(stop, str):
        return [stop] if stop else None
    if isinstance(stop, Sequence):
        values = [str(item) for item in stop if item is not None and str(item) != ""]
        return values or None
    return [str(stop)]


def _validate_n(n: Any) -> int:
    if isinstance(n, bool) or not isinstance(n, int):
        try:
            if isinstance(n, float) and n == int(n):
                n = int(n)
            else:
                raise ValueError
        except (TypeError, ValueError) as exc:
            raise IdemcoreConfigError(f"n must be a whole number >= 1, got {n!r}.") from exc
    if n < 1:
        raise IdemcoreConfigError(f"n must be >= 1, got {n!r}.")
    return int(n)


class _CallResult:
    __slots__ = ("digest", "finish_reason", "model", "receipt", "text", "usage")

    def __init__(
        self,
        text: str,
        finish_reason: str | None,
        usage: dict[str, Any] | None,
        receipt: dict[str, Any] | None,
        digest: str | None,
        model: str,
    ) -> None:
        self.text = text
        self.finish_reason = finish_reason
        self.usage = usage
        self.receipt = receipt
        self.digest = digest
        self.model = model


class IdemcoreRagasLLM(RagasLLMBase):
    """Ragas LLM for Idemcore hosted models with signed verifiable receipts.

    Every request goes to `/v1/chat/completions` with `temperature=0.0` (greedy
    decoding), whatever temperature is passed at construction, in `extra_body`,
    or per call. `generate_text` and `agenerate_text` return an `LLMResult`
    whose `llm_output["idemcore_receipt"]` carries the signed receipt and its
    canonical SHA-256 digest.
    """

    def __init__(
        self,
        model: str | None = None,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        system_prompt: str | None = None,
        max_tokens: int | None = None,
        stop: str | Sequence[str] | None = None,
        receipt_log_path: str | os.PathLike[str] | None = None,
        timeout: float = DEFAULT_TIMEOUT,
        max_retries: int = DEFAULT_MAX_RETRIES,
        strict_models: bool = False,
        temperature: float | None = None,
        extra_body: Mapping[str, Any] | None = None,
        http_client: httpx.Client | None = None,
        async_http_client: httpx.AsyncClient | None = None,
        transport: httpx.BaseTransport | None = None,
        async_transport: httpx.AsyncBaseTransport | None = None,
        ledger: ReceiptLedger | None = None,
        run_config: Any = None,
        cache: Any = None,
        **kwargs: Any,
    ) -> None:
        init_kwargs: dict[str, Any] = {}
        if run_config is not None:
            init_kwargs["run_config"] = run_config
        if cache is not None:
            init_kwargs["cache"] = cache
        super().__init__(**init_kwargs)
        self.multiple_completion_supported = True
        self._requested_model = str(model).strip() if model else DEFAULT_MODEL
        self.strict_models = bool(strict_models)
        if self._requested_model not in SUPPORTED_MODELS:
            if self.strict_models:
                raise IdemcoreConfigError(
                    f"Unsupported model {self._requested_model!r}. "
                    f"Supported models: {', '.join(SUPPORTED_MODELS)}."
                )
            logger.warning(
                "Model %r is not one of the documented Idemcore hosted models: %s",
                self._requested_model,
                ", ".join(SUPPORTED_MODELS),
            )
        self.model_id = self._requested_model
        self._api_key = api_key
        self._base_url = base_url
        self.system_prompt = system_prompt if system_prompt else None
        if max_tokens is not None and (isinstance(max_tokens, bool) or int(max_tokens) <= 0):
            raise IdemcoreConfigError("max_tokens must be a positive number.")
        self.max_tokens = int(max_tokens) if max_tokens is not None else None
        self.stop = _normalise_stop(stop)
        self.receipt_log_path = (
            Path(os.fspath(receipt_log_path)).expanduser() if receipt_log_path else None
        )
        self.timeout = float(timeout)
        self.max_retries = max(0, int(max_retries))
        self._warn_temperature(temperature)
        body = dict(extra_body or {})
        for key, value in kwargs.items():
            body.setdefault(key, value)
        if "temperature" in body:
            self._warn_temperature(body.pop("temperature"))
        for key in list(body):
            if key in _RESERVED_BODY_KEYS:
                body.pop(key)
        self.extra_body = body
        self._transport = transport
        self._async_transport = async_transport
        self._client = http_client
        self._owns_client = http_client is None
        self._async_client = async_http_client
        self._owns_async_client = async_http_client is None
        self._client_lock = threading.Lock()
        self._log_lock = threading.Lock()
        self._ledger = ledger if ledger is not None else ReceiptLedger()
        self._request_counter = 0
        self._last_usage: dict[str, Any] | None = None

    @staticmethod
    def _warn_temperature(temperature: Any) -> None:
        if temperature is None:
            return
        try:
            requested = float(temperature)
        except (TypeError, ValueError):
            requested = None
        if requested is None or requested != DETERMINISTIC_TEMPERATURE:
            logger.info("Ignoring temperature=%r; idemcore-ragas always sends 0.0.", temperature)

    # ------------------------------------------------------------------ config
    def _resolve_api_key(self) -> str:
        key = self._api_key or os.environ.get(IDEMCORE_ENV_KEY)
        if not key:
            raise IdemcoreConfigError(
                "An Idemcore API key is required. Pass api_key=... or set IDEMCORE_API_KEY."
            )
        return key

    def _resolve_base_url(self) -> str:
        base = self._base_url or os.environ.get(IDEMCORE_ENV_BASE_URL) or DEFAULT_BASE_URL
        if not isinstance(base, str) or not base.strip():
            raise IdemcoreConfigError("base_url must be a non-empty URL.")
        return base.strip().rstrip("/")

    @property
    def endpoint(self) -> str:
        base = self._resolve_base_url()
        if base.endswith("/chat/completions"):
            return base
        return f"{base}/chat/completions"

    @property
    def temperature(self) -> float:
        return DETERMINISTIC_TEMPERATURE

    @property
    def last_usage(self) -> dict[str, Any] | None:
        """Token usage reported by the most recent successful response, if any."""
        return dict(self._last_usage) if self._last_usage is not None else None

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._resolve_api_key()}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": f"idemcore-ragas/{PACKAGE_VERSION}",
        }

    def get_client(self) -> httpx.Client:
        with self._client_lock:
            if self._client is None:
                self._client = httpx.Client(timeout=self.timeout, transport=self._transport)
                self._owns_client = True
            return self._client

    def get_async_client(self) -> httpx.AsyncClient:
        if self._async_client is None:
            self._async_client = httpx.AsyncClient(
                timeout=self.timeout, transport=self._async_transport
            )
            self._owns_async_client = True
        return self._async_client

    def close(self) -> None:
        """Close the synchronous HTTP client created by this model."""
        with self._client_lock:
            if self._client is not None and self._owns_client:
                self._client.close()
                self._client = None

    async def aclose(self) -> None:
        """Close the asynchronous HTTP client created by this model."""
        if self._async_client is not None and self._owns_async_client:
            await self._async_client.aclose()
            self._async_client = None

    # ---------------------------------------------------------------- receipts
    @property
    def ledger(self) -> ReceiptLedger:
        return self._ledger

    @property
    def last_receipt(self) -> dict[str, Any] | None:
        return self._ledger.last_receipt

    @property
    def last_receipt_entry(self) -> ReceiptEntry | None:
        return self._ledger.last_receipt_entry

    @property
    def receipts(self) -> list[dict[str, Any]]:
        return self._ledger.receipts

    @property
    def receipt_entries(self) -> list[ReceiptEntry]:
        return self._ledger.receipt_entries

    def clear_receipts(self) -> None:
        """Remove all receipts recorded by this model."""
        self._ledger.clear_receipts()

    def _next_request_index(self) -> int:
        with self._log_lock:
            index = self._request_counter
            self._request_counter += 1
            return index

    def _record(
        self,
        data: Mapping[str, Any],
        headers: Mapping[str, str] | None,
        request_index: int,
    ) -> tuple[dict[str, Any] | None, str | None]:
        receipt, digest = extract_receipt(data, headers)
        response_id = str(data["id"]) if data.get("id") is not None else None
        model = str(data.get("model") or self.model_id)
        if receipt is not None:
            entry = self._ledger.record(
                receipt, receipt_sha256=digest, response_id=response_id, model=model
            )
            digest = entry.receipt_sha256
        usage = data.get("usage")
        self._last_usage = dict(usage) if isinstance(usage, Mapping) else None
        if self.receipt_log_path is not None:
            line = {
                "request_index": request_index,
                "response_id": response_id,
                "model": model,
                "receipt": receipt,
                "receipt_sha256": digest if receipt is not None else None,
            }
            self._append_log(line)
        return receipt, digest

    def _append_log(self, line: Mapping[str, Any]) -> None:
        assert self.receipt_log_path is not None
        text = json.dumps(line, ensure_ascii=False, sort_keys=True) + "\n"
        with self._log_lock:
            path = self.receipt_log_path
            if path.parent and not path.parent.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "a", encoding="utf-8") as handle:
                handle.write(text)
                handle.flush()

    # ----------------------------------------------------------------- request
    def build_payload(
        self,
        prompt: Any,
        *,
        stop: Any = None,
        temperature: Any = None,
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        """Build the JSON body for /chat/completions with temperature=0.0."""
        if temperature is not None:
            self._warn_temperature(temperature)
        messages: list[dict[str, Any]] = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.extend(prompt_to_messages(prompt))

        payload: dict[str, Any] = dict(self.extra_body)
        payload.update({"model": self.model_id, "messages": messages, "stream": False})
        limit = max_tokens if max_tokens is not None else self.max_tokens
        if limit is not None:
            payload["max_tokens"] = int(limit)
        stops = _normalise_stop(stop) or self.stop
        if stops:
            payload["stop"] = stops
        payload.pop("temperature", None)
        # Greedy decoding is enforced whatever temperature was requested.
        payload["temperature"] = DETERMINISTIC_TEMPERATURE
        return payload

    def _parse_response(self, response: httpx.Response, request_index: int) -> _CallResult:
        if response.status_code >= 400:
            raise IdemcoreAPIError(
                f"Idemcore API error {response.status_code}: {_error_message(response)}",
                status_code=response.status_code,
            )
        try:
            data = response.json()
        except ValueError as exc:
            raise IdemcoreAPIError(
                "Idemcore API returned a non-JSON response.", status_code=response.status_code
            ) from exc
        if not isinstance(data, Mapping):
            raise IdemcoreAPIError(
                "Idemcore API returned an unexpected response body.",
                status_code=response.status_code,
            )
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise IdemcoreAPIError(
                "Idemcore API response has no choices.", status_code=response.status_code
            )
        receipt, digest = self._record(data, response.headers, request_index)
        choice = choices[0] if isinstance(choices[0], Mapping) else {}
        message = choice.get("message")
        text = _content_to_text(message.get("content")) if isinstance(message, Mapping) else ""
        finish = choice.get("finish_reason")
        usage = data.get("usage")
        return _CallResult(
            text=text,
            finish_reason=str(finish) if finish is not None else None,
            usage=dict(usage) if isinstance(usage, Mapping) else None,
            receipt=receipt,
            digest=digest,
            model=str(data.get("model") or self.model_id),
        )

    @staticmethod
    def _retry_delay(attempt: int) -> float:
        return min(2.0**attempt * 0.5, 8.0)

    def _request_sync(self, payload: dict[str, Any]) -> _CallResult:
        headers = self._headers()
        client = self.get_client()
        request_index = self._next_request_index()
        attempt = 0
        while True:
            try:
                response = client.post(self.endpoint, json=payload, headers=headers)
            except httpx.HTTPError as exc:
                if attempt < self.max_retries:
                    time.sleep(self._retry_delay(attempt))
                    attempt += 1
                    continue
                raise IdemcoreAPIError(f"Idemcore API request failed: {exc}") from exc
            if response.status_code in _RETRY_STATUS and attempt < self.max_retries:
                time.sleep(self._retry_delay(attempt))
                attempt += 1
                continue
            return self._parse_response(response, request_index)

    async def _request_async(self, payload: dict[str, Any]) -> _CallResult:
        headers = self._headers()
        client = self.get_async_client()
        request_index = self._next_request_index()
        attempt = 0
        while True:
            try:
                response = await client.post(self.endpoint, json=payload, headers=headers)
            except httpx.HTTPError as exc:
                if attempt < self.max_retries:
                    await asyncio.sleep(self._retry_delay(attempt))
                    attempt += 1
                    continue
                raise IdemcoreAPIError(f"Idemcore API request failed: {exc}") from exc
            if response.status_code in _RETRY_STATUS and attempt < self.max_retries:
                await asyncio.sleep(self._retry_delay(attempt))
                attempt += 1
                continue
            return self._parse_response(response, request_index)

    def _combine(self, results: list[_CallResult]) -> Any:
        generations = [
            Generation(
                text=r.text,
                generation_info={
                    "finish_reason": r.finish_reason,
                    "idemcore_receipt": (
                        {"receipt": r.receipt, "receipt_sha256": r.digest}
                        if r.receipt is not None
                        else None
                    ),
                },
            )
            for r in results
        ]
        usage: dict[str, Any] = {}
        for r in results:
            for key, value in (r.usage or {}).items():
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    usage[key] = usage.get(key, 0) + value
        last = results[-1]
        llm_output = {
            "model_name": last.model,
            "token_usage": usage or None,
            "idemcore_receipt": {
                "receipt": last.receipt,
                "receipt_sha256": last.digest if last.receipt is not None else None,
            },
            "idemcore_receipts": [
                {"receipt": r.receipt, "receipt_sha256": r.digest}
                for r in results
                if r.receipt is not None
            ],
        }
        return LLMResult(generations=[generations], llm_output=llm_output)

    # --------------------------------------------------------------- Ragas API
    def generate_text(
        self,
        prompt: Any,
        n: int = 1,
        temperature: float | None = 0.0,
        stop: list[str] | None = None,
        callbacks: Any = None,
    ) -> Any:
        """Generate `n` completions synchronously and return an `LLMResult`."""
        count = _validate_n(n)
        payload = self.build_payload(prompt, stop=stop, temperature=temperature)
        results = [self._request_sync(payload) for _ in range(count)]
        return self._combine(results)

    async def agenerate_text(
        self,
        prompt: Any,
        n: int = 1,
        temperature: float | None = 0.0,
        stop: list[str] | None = None,
        callbacks: Any = None,
    ) -> Any:
        """Generate `n` completions asynchronously and return an `LLMResult`."""
        count = _validate_n(n)
        payload = self.build_payload(prompt, stop=stop, temperature=temperature)
        results = [await self._request_async(payload) for _ in range(count)]
        return self._combine(results)

    def is_finished(self, response: Any) -> bool:
        """Return True when every generation finished cleanly.

        A generation counts as finished when its `generation_info["finish_reason"]`
        is `"stop"` or `"tool_calls"`. Truncated (`"length"`), missing, or empty
        generations return False.
        """
        batches = getattr(response, "generations", None)
        if not batches:
            return False
        seen = 0
        for batch in batches:
            if not batch:
                return False
            for gen in batch:
                seen += 1
                if not getattr(gen, "text", "") and not _has_tool_finish(gen):
                    return False
                info = getattr(gen, "generation_info", None)
                reason = info.get("finish_reason") if isinstance(info, Mapping) else None
                if reason is None or str(reason).lower() not in FINISHED_REASONS:
                    return False
        return seen > 0


def _has_tool_finish(gen: Any) -> bool:
    info = getattr(gen, "generation_info", None)
    reason = info.get("finish_reason") if isinstance(info, Mapping) else None
    return reason is not None and str(reason).lower() == "tool_calls"


__all__ = [
    "DEFAULT_BASE_URL",
    "DEFAULT_MODEL",
    "DETERMINISTIC_TEMPERATURE",
    "FINISHED_REASONS",
    "IDEMCORE_ENV_BASE_URL",
    "IDEMCORE_ENV_KEY",
    "SUPPORTED_MODELS",
    "IdemcoreAPIError",
    "IdemcoreConfigError",
    "IdemcoreError",
    "IdemcoreRagasLLM",
    "prompt_to_messages",
]
