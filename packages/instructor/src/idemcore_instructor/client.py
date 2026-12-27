"""Instructor clients for Idemcore deterministic inference with signed receipts."""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Mapping
from typing import Any

import httpx
import instructor
from instructor import Mode
from openai import AsyncOpenAI, OpenAI

from .receipts import ReceiptEntry, ReceiptLedger, extract_receipt

DEFAULT_BASE_URL = "https://api.idemcore.net/v1"
DEFAULT_MODEL = "qwen3-30b-a3b-fp8"
SUPPORTED_MODELS: tuple[str, ...] = (
    "qwen3-30b-a3b-fp8",
    "qwen3-coder-30b-a3b-fp8",
    "qwen3-vl-30b-a3b-fp8",
)
DETERMINISTIC_TEMPERATURE = 0.0
IDEMCORE_ENV_KEY = "IDEMCORE_API_KEY"
IDEMCORE_ENV_BASE_URL = "IDEMCORE_BASE_URL"
_COMPLETIONS_SUFFIX = "/chat/completions"


class IdemcoreError(Exception):
    """Base error raised by idemcore-instructor."""


class IdemcoreConfigError(IdemcoreError):
    """Raised when the client configuration is invalid."""


def _resolve_api_key(api_key: str | None) -> str:
    key = api_key or os.environ.get(IDEMCORE_ENV_KEY)
    if not key:
        raise IdemcoreConfigError(
            f"Missing Idemcore API key: pass api_key=... or set {IDEMCORE_ENV_KEY}."
        )
    return key


def _resolve_base_url(base_url: str | None) -> str:
    return (base_url or os.environ.get(IDEMCORE_ENV_BASE_URL) or DEFAULT_BASE_URL).rstrip("/")


def check_model(model: str) -> str:
    """Return `model` if it is a hosted Idemcore model, otherwise raise."""
    if model not in SUPPORTED_MODELS:
        raise IdemcoreConfigError(
            f"Unsupported model {model!r}; supported models: {', '.join(SUPPORTED_MODELS)}."
        )
    return model


def enforce_temperature_body(content: bytes) -> bytes | None:
    """Return a request body with `temperature` set to 0.0, or None if unchanged/not JSON."""
    if not content:
        return None
    try:
        body = json.loads(content)
    except (ValueError, UnicodeDecodeError):
        return None
    if not isinstance(body, dict):
        return None
    if body.get("temperature") == DETERMINISTIC_TEMPERATURE and isinstance(
        body.get("temperature"), float
    ):
        return None
    body["temperature"] = DETERMINISTIC_TEMPERATURE
    return json.dumps(body).encode("utf-8")


def _is_completions(request: httpx.Request) -> bool:
    return request.url.path.rstrip("/").endswith(_COMPLETIONS_SUFFIX)


def _rewrite_request(request: httpx.Request) -> None:
    if not _is_completions(request):
        return
    try:
        content = request.content
    except httpx.RequestNotRead:  # pragma: no cover - streaming request bodies
        return
    new = enforce_temperature_body(content)
    if new is None:
        return
    request.stream = httpx.ByteStream(new)
    request._content = new
    request.headers["content-length"] = str(len(new))


def _receipts_from_sse(text: str) -> Iterable[tuple[dict[str, Any], str | None, Mapping[str, Any]]]:
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if not data or data == "[DONE]":
            continue
        try:
            obj = json.loads(data)
        except ValueError:
            continue
        if isinstance(obj, Mapping):
            receipt, digest = extract_receipt(obj)
            if receipt is not None:
                yield receipt, digest, obj


def capture_receipts(
    ledger: ReceiptLedger, body: bytes, headers: Mapping[str, str]
) -> list[ReceiptEntry]:
    """Record every signed Idemcore receipt found in a response body or its headers."""
    entries: list[ReceiptEntry] = []
    text = body.decode("utf-8", errors="replace") if body else ""
    payload: Any = None
    if text.lstrip().startswith("{"):
        try:
            payload = json.loads(text)
        except ValueError:
            payload = None
    if isinstance(payload, Mapping):
        receipt, digest = extract_receipt(payload, headers)
        if receipt is not None:
            entries.append(
                ledger.record(
                    receipt,
                    receipt_sha256=digest,
                    response_id=payload.get("id") if isinstance(payload.get("id"), str) else None,
                    model=payload.get("model") if isinstance(payload.get("model"), str) else None,
                )
            )
        return entries
    if "data:" in text:
        for receipt, digest, obj in _receipts_from_sse(text):
            entries.append(
                ledger.record(
                    receipt,
                    receipt_sha256=digest,
                    response_id=obj.get("id") if isinstance(obj.get("id"), str) else None,
                    model=obj.get("model") if isinstance(obj.get("model"), str) else None,
                )
            )
        if entries:
            return entries
    receipt, digest = extract_receipt(None, headers)
    if receipt is not None:
        entries.append(ledger.record(receipt, receipt_sha256=digest))
    return entries


class ReceiptCaptureTransport(httpx.BaseTransport):
    """Sync transport that forces temperature=0.0 and records receipts."""

    def __init__(self, inner: httpx.BaseTransport, ledger: ReceiptLedger) -> None:
        self._inner = inner
        self._ledger = ledger

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        _rewrite_request(request)
        response = self._inner.handle_request(request)
        response.read()
        capture_receipts(self._ledger, response.content, response.headers)
        return response

    def close(self) -> None:
        self._inner.close()


class AsyncReceiptCaptureTransport(httpx.AsyncBaseTransport):
    """Async transport that forces temperature=0.0 and records receipts."""

    def __init__(self, inner: httpx.AsyncBaseTransport, ledger: ReceiptLedger) -> None:
        self._inner = inner
        self._ledger = ledger

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        _rewrite_request(request)
        response = await self._inner.handle_async_request(request)
        await response.aread()
        capture_receipts(self._ledger, response.content, response.headers)
        return response

    async def aclose(self) -> None:
        await self._inner.aclose()


def _inner_sync_transport(http_client: httpx.Client | None) -> httpx.BaseTransport:
    if http_client is None:
        return httpx.HTTPTransport()
    return http_client._transport


def _inner_async_transport(
    http_client: httpx.AsyncClient | httpx.Client | None,
) -> httpx.AsyncBaseTransport:
    if http_client is None:
        return httpx.AsyncHTTPTransport()
    if isinstance(http_client, httpx.Client):
        raise IdemcoreConfigError("async clients need an httpx.AsyncClient.")
    return http_client._transport


class _LedgerMixin:
    _ledger: ReceiptLedger

    @property
    def ledger(self) -> ReceiptLedger:
        """The thread-safe receipt ledger shared by this client."""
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
        self._ledger.clear_receipts()


def _prepare_kwargs(kwargs: dict[str, Any], default_model: str) -> dict[str, Any]:
    kwargs = dict(kwargs)
    model = kwargs.get("model") or default_model
    kwargs["model"] = check_model(model)
    kwargs["temperature"] = DETERMINISTIC_TEMPERATURE
    return kwargs


class _CompletionsProxy:
    """Wraps instructor completions so each call gets the default model and temperature 0.0."""

    def __init__(self, completions: Any, owner: Any) -> None:
        self._completions = completions
        self._owner = owner

    def create(self, *args: Any, **kwargs: Any) -> Any:
        return self._completions.create(*args, **_prepare_kwargs(kwargs, self._owner.model))

    def create_with_completion(self, *args: Any, **kwargs: Any) -> Any:
        return self._completions.create_with_completion(
            *args, **_prepare_kwargs(kwargs, self._owner.model)
        )

    def __getattr__(self, name: str) -> Any:
        return getattr(self._completions, name)


class _ChatProxy:
    def __init__(self, chat: Any, owner: Any) -> None:
        self._chat = chat
        self.completions = _CompletionsProxy(chat.completions, owner)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._chat, name)


class IdemcoreInstructorClient(_LedgerMixin):
    """Synchronous Instructor client bound to the Idemcore API."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str = DEFAULT_MODEL,
        mode: Mode = Mode.TOOLS,
        http_client: httpx.Client | None = None,
        max_retries: int = 0,
        timeout: float | None = None,
        ledger: ReceiptLedger | None = None,
        **instructor_kwargs: Any,
    ) -> None:
        self.model = check_model(model)
        self.mode = mode
        self.base_url = _resolve_base_url(base_url)
        self._ledger = ledger if ledger is not None else ReceiptLedger()
        transport = ReceiptCaptureTransport(_inner_sync_transport(http_client), self._ledger)
        self._http_client = httpx.Client(transport=transport)
        client_kwargs: dict[str, Any] = {
            "api_key": _resolve_api_key(api_key),
            "base_url": self.base_url,
            "http_client": self._http_client,
            "max_retries": max_retries,
        }
        if timeout is not None:
            client_kwargs["timeout"] = timeout
        self.openai_client = OpenAI(**client_kwargs)
        self.instructor: instructor.Instructor = instructor.from_openai(
            self.openai_client, mode=mode, **instructor_kwargs
        )

    @property
    def chat(self) -> Any:
        """`instructor` chat namespace (`client.chat.completions.create(...)`)."""
        return _ChatProxy(self.instructor.chat, self)

    def create(self, *args: Any, **kwargs: Any) -> Any:
        return self.instructor.create(*args, **_prepare_kwargs(kwargs, self.model))

    def create_with_completion(self, *args: Any, **kwargs: Any) -> Any:
        return self.instructor.create_with_completion(*args, **_prepare_kwargs(kwargs, self.model))

    def close(self) -> None:
        self._http_client.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class AsyncIdemcoreInstructorClient(_LedgerMixin):
    """Asynchronous Instructor client bound to the Idemcore API."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str = DEFAULT_MODEL,
        mode: Mode = Mode.TOOLS,
        http_client: httpx.AsyncClient | None = None,
        max_retries: int = 0,
        timeout: float | None = None,
        ledger: ReceiptLedger | None = None,
        **instructor_kwargs: Any,
    ) -> None:
        self.model = check_model(model)
        self.mode = mode
        self.base_url = _resolve_base_url(base_url)
        self._ledger = ledger if ledger is not None else ReceiptLedger()
        transport = AsyncReceiptCaptureTransport(_inner_async_transport(http_client), self._ledger)
        self._http_client = httpx.AsyncClient(transport=transport)
        client_kwargs: dict[str, Any] = {
            "api_key": _resolve_api_key(api_key),
            "base_url": self.base_url,
            "http_client": self._http_client,
            "max_retries": max_retries,
        }
        if timeout is not None:
            client_kwargs["timeout"] = timeout
        self.openai_client = AsyncOpenAI(**client_kwargs)
        self.instructor: instructor.AsyncInstructor = instructor.from_openai(
            self.openai_client, mode=mode, **instructor_kwargs
        )

    @property
    def chat(self) -> Any:
        """`instructor` chat namespace (`await client.chat.completions.create(...)`)."""
        return _ChatProxy(self.instructor.chat, self)

    async def create(self, *args: Any, **kwargs: Any) -> Any:
        return await self.instructor.create(*args, **_prepare_kwargs(kwargs, self.model))

    async def create_with_completion(self, *args: Any, **kwargs: Any) -> Any:
        return await self.instructor.create_with_completion(
            *args, **_prepare_kwargs(kwargs, self.model)
        )

    async def close(self) -> None:
        await self._http_client.aclose()

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.close()


def from_idemcore(
    api_key: str | None = None,
    *,
    base_url: str | None = None,
    model: str = DEFAULT_MODEL,
    mode: Mode = Mode.TOOLS,
    http_client: httpx.Client | None = None,
    **kwargs: Any,
) -> IdemcoreInstructorClient:
    """Create a synchronous Idemcore Instructor client."""
    return IdemcoreInstructorClient(
        api_key=api_key,
        base_url=base_url,
        model=model,
        mode=mode,
        http_client=http_client,
        **kwargs,
    )


def async_from_idemcore(
    api_key: str | None = None,
    *,
    base_url: str | None = None,
    model: str = DEFAULT_MODEL,
    mode: Mode = Mode.TOOLS,
    http_client: httpx.AsyncClient | None = None,
    **kwargs: Any,
) -> AsyncIdemcoreInstructorClient:
    """Create an asynchronous Idemcore Instructor client."""
    return AsyncIdemcoreInstructorClient(
        api_key=api_key,
        base_url=base_url,
        model=model,
        mode=mode,
        http_client=http_client,
        **kwargs,
    )


__all__ = [
    "DEFAULT_BASE_URL",
    "DEFAULT_MODEL",
    "DETERMINISTIC_TEMPERATURE",
    "IDEMCORE_ENV_BASE_URL",
    "IDEMCORE_ENV_KEY",
    "SUPPORTED_MODELS",
    "AsyncIdemcoreInstructorClient",
    "AsyncReceiptCaptureTransport",
    "IdemcoreConfigError",
    "IdemcoreError",
    "IdemcoreInstructorClient",
    "ReceiptCaptureTransport",
    "async_from_idemcore",
    "capture_receipts",
    "check_model",
    "enforce_temperature_body",
    "from_idemcore",
]
