"""DeepEval `DeepEvalBaseLLM` judge model backed by the Idemcore chat API."""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel

from ._compat import DeepEvalLLMBase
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
PACKAGE_VERSION = "0.1.2"

_RETRY_STATUS = frozenset({408, 409, 429, 500, 502, 503, 504})

# Request fields this client sets itself or does not forward.
_RESERVED_BODY_KEYS = frozenset({"temperature", "model", "messages", "stream"})


class IdemcoreError(RuntimeError):
    """Base error raised by idemcore-deepeval."""


class IdemcoreConfigError(IdemcoreError):
    """Raised when configuration such as the API key, model, or base URL is invalid."""


class IdemcoreAPIError(IdemcoreError):
    """Raised when the Idemcore API returns an error or an unusable response."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class IdemcoreSchemaError(IdemcoreAPIError):
    """Raised when a structured response cannot be parsed into the requested schema."""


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


def extract_json_object(text: str | None) -> Any:
    """Parse JSON from model text, tolerating surrounding prose or code fences."""
    if text is None:
        raise ValueError("empty response")
    stripped = text.strip()
    try:
        return json.loads(stripped)
    except ValueError:
        pass
    starts = [i for i in (stripped.find("{"), stripped.find("[")) if i != -1]
    if not starts:
        raise ValueError("response does not contain JSON")
    start = min(starts)
    end = max(stripped.rfind("}"), stripped.rfind("]"))
    if end < start:
        raise ValueError("response does not contain complete JSON")
    return json.loads(stripped[start : end + 1])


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


def _schema_response_format(schema: Any) -> dict[str, Any]:
    if isinstance(schema, type) and issubclass(schema, BaseModel):
        name = schema.__name__
        json_schema = schema.model_json_schema()
    elif isinstance(schema, BaseModel):
        name = type(schema).__name__
        json_schema = type(schema).model_json_schema()
    else:
        raise IdemcoreConfigError("schema must be a pydantic BaseModel subclass.")
    return {
        "type": "json_schema",
        "json_schema": {"name": name, "schema": json_schema},
    }


def _normalise_stop(stop: Any) -> list[str] | None:
    if stop is None:
        return None
    if isinstance(stop, str):
        return [stop] if stop else None
    if isinstance(stop, Sequence):
        values = [str(item) for item in stop if item is not None and str(item) != ""]
        return values or None
    return [str(stop)]


class IdemcoreDeepEvalLLM(DeepEvalLLMBase):
    """DeepEval judge model for Idemcore hosted models with signed verifiable receipts.

    Every request goes to `/v1/chat/completions` with `temperature=0.0` (greedy
    decoding), whatever temperature is passed at construction, in `extra_body`,
    or per call. `generate` and `a_generate` return the response text, or the
    parsed pydantic object when a `schema` is passed.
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
        **kwargs: Any,
    ) -> None:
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
        super().__init__(model=self._requested_model)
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
            logger.info("Ignoring temperature=%r; idemcore-deepeval always sends 0.0.", temperature)

    # ------------------------------------------------------------- DeepEval API
    def load_model(self, *args: Any, **kwargs: Any) -> IdemcoreDeepEvalLLM:
        """Return this client; requests are sent over HTTP."""
        return self

    def get_model_name(self, *args: Any, **kwargs: Any) -> str:
        return f"idemcore/{self.model_id}"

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
            "User-Agent": f"idemcore-deepeval/{PACKAGE_VERSION}",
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
    ) -> None:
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
        schema: Any = None,
        *,
        temperature: Any = None,
        **call_kwargs: Any,
    ) -> dict[str, Any]:
        """Build the JSON body for /chat/completions with temperature=0.0."""
        if temperature is not None:
            self._warn_temperature(temperature)
        messages: list[dict[str, Any]] = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        if isinstance(prompt, (list, tuple)):
            for item in prompt:
                if isinstance(item, Mapping):
                    messages.append(
                        {
                            "role": str(item.get("role") or "user"),
                            "content": _content_to_text(item.get("content")),
                        }
                    )
                else:
                    messages.append({"role": "user", "content": str(item)})
        else:
            messages.append({"role": "user", "content": "" if prompt is None else str(prompt)})

        payload: dict[str, Any] = dict(self.extra_body)
        payload.update(
            {
                "model": self.model_id,
                "messages": messages,
                "stream": False,
            }
        )
        max_tokens = call_kwargs.pop("max_tokens", None)
        if max_tokens is None:
            max_tokens = self.max_tokens
        if max_tokens is not None:
            payload["max_tokens"] = int(max_tokens)
        stop = _normalise_stop(call_kwargs.pop("stop", None)) or self.stop
        if stop:
            payload["stop"] = stop
        for key, value in call_kwargs.items():
            if key in _RESERVED_BODY_KEYS or key == "temperature":
                if key == "temperature":
                    self._warn_temperature(value)
                continue
            payload[key] = value
        if schema is not None:
            payload["response_format"] = _schema_response_format(schema)
        # Greedy decoding is enforced whatever temperature was requested.
        payload["temperature"] = DETERMINISTIC_TEMPERATURE
        return payload

    def _parse_response(self, response: httpx.Response, request_index: int) -> dict[str, Any]:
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
        self._record(data, response.headers, request_index)
        return dict(data)

    @staticmethod
    def _output(data: Mapping[str, Any], schema: Any) -> Any:
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise IdemcoreAPIError("Idemcore API response has no choices.")
        choice = choices[0]
        message = choice.get("message") if isinstance(choice, Mapping) else None
        text = _content_to_text(message.get("content")) if isinstance(message, Mapping) else ""
        if schema is None:
            return text
        schema_cls = schema if isinstance(schema, type) else type(schema)
        try:
            parsed = extract_json_object(text)
            return schema_cls.model_validate(parsed)
        except Exception as exc:
            raise IdemcoreSchemaError(
                f"Could not parse the response into {schema_cls.__name__}: {exc}"
            ) from exc

    def _retry_delay(self, attempt: int) -> float:
        return min(2.0**attempt * 0.5, 8.0)

    def generate(self, prompt: Any, schema: Any = None, **kwargs: Any) -> Any:
        """Generate a response synchronously.

        Returns the response text, or an instance of `schema` when provided.
        """
        payload = self.build_payload(prompt, schema, **kwargs)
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
            data = self._parse_response(response, request_index)
            return self._output(data, schema)

    async def a_generate(self, prompt: Any, schema: Any = None, **kwargs: Any) -> Any:
        """Generate a response asynchronously.

        Returns the response text, or an instance of `schema` when provided.
        """
        import asyncio

        payload = self.build_payload(prompt, schema, **kwargs)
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
            data = self._parse_response(response, request_index)
            return self._output(data, schema)


__all__ = [
    "DEFAULT_BASE_URL",
    "DEFAULT_MODEL",
    "DETERMINISTIC_TEMPERATURE",
    "IDEMCORE_ENV_BASE_URL",
    "IDEMCORE_ENV_KEY",
    "SUPPORTED_MODELS",
    "IdemcoreAPIError",
    "IdemcoreConfigError",
    "IdemcoreDeepEvalLLM",
    "IdemcoreError",
    "IdemcoreSchemaError",
    "extract_json_object",
]
