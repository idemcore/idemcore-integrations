"""Portkey feedback clients and in-memory fallback logger for offline use."""

from __future__ import annotations

import asyncio
import copy
import datetime as _dt
import inspect
import itertools
import threading
from collections.abc import Mapping
from typing import Any

from ._http import (
    HttpResponse,
    TransportError,
    coerce_response,
    encode_json,
    urllib_transport,
)

DEFAULT_PORTKEY_GATEWAY_URL = "https://api.portkey.ai/v1"

_ids = itertools.count(1)
_ids_lock = threading.Lock()


def _next_id(prefix: str) -> str:
    with _ids_lock:
        return f"{prefix}-{next(_ids)}"


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat()


def new_trace_id() -> str:
    """Return a new random Portkey trace id."""
    import uuid

    return str(uuid.uuid4())


def plain(value: Any) -> Any:
    """Deep-copy a recorded value, converting bytes and model objects to plain data."""
    if isinstance(value, (bytes, bytearray)):
        return bytes(value).decode("utf-8", errors="replace")
    if isinstance(value, Mapping):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if hasattr(value, "model_dump") and callable(value.model_dump):
        try:
            return plain(value.model_dump())
        except Exception:  # noqa: BLE001 - duck-typed value
            return str(value)
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    try:
        return copy.deepcopy(value)
    except Exception:  # noqa: BLE001
        return str(value)


def safe_call(obj: Any, method: str, /, *args: Any, **kwargs: Any) -> tuple[bool, Any]:
    """Call obj.method when it exists; return (called_ok, result)."""
    fn = getattr(obj, method, None)
    if not callable(fn):
        return False, None
    try:
        return True, fn(*args, **kwargs)
    except Exception:  # noqa: BLE001 - duck-typed target may fail in many ways
        return False, None


class FallbackPortkeyLogger:
    """In-memory replacement for a Portkey logger or feedback sink.

    Keeps log entries in memory so offline and unit tests run without network
    access. Each entry holds the Portkey metadata, the feedback record with
    the idemcore_receipt_verified value (1 or 0), the optional redacted
    receipts/<sha256>.json payload, and the trace id when known.
    """

    def __init__(self) -> None:
        self._entries: list[dict[str, Any]] = []
        self._lock = threading.RLock()

    def log(self, entry: Mapping[str, Any] | None = None, **kwargs: Any) -> str:
        """Store a log entry and return its id."""
        body: dict[str, Any] = {}
        if isinstance(entry, Mapping):
            body.update(plain(entry))
        body.update(plain(kwargs))
        body.setdefault("id", _next_id("portkey-log"))
        body.setdefault("logged_at", _now())
        with self._lock:
            self._entries.append(body)
        return str(body["id"])

    record = log
    add_feedback = log
    feedback = log

    @property
    def entries(self) -> list[dict[str, Any]]:
        with self._lock:
            return copy.deepcopy(self._entries)

    logs = entries

    @property
    def metadata(self) -> list[dict[str, Any]]:
        """Return the metadata of every stored entry."""
        return [dict(e.get("metadata") or {}) for e in self.entries]

    @property
    def feedbacks(self) -> list[dict[str, Any]]:
        """Return the feedback record of every stored entry."""
        return [dict(e.get("feedback") or {}) for e in self.entries]

    def payloads(self) -> dict[str, Any]:
        """Return stored payloads keyed by '<entry id>/<path>'."""
        out: dict[str, Any] = {}
        for e in self.entries:
            for name, value in (e.get("payloads") or {}).items():
                out[f"{e.get('id')}/{name}"] = plain(value)
        return out

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def to_dict(self) -> dict[str, Any]:
        return {"entries": self.entries}

    def __repr__(self) -> str:
        return f"FallbackPortkeyLogger(entries={len(self)})"


class PortkeyFeedbackClient:
    """HTTP client for the Portkey feedback endpoint (POST /v1/feedback).

    The Portkey API key is sent in the x-portkey-api-key request header and is
    never placed in the feedback payload or metadata. Requests use the Python
    standard library (urllib.request) or an injected transport callable.
    """

    def __init__(
        self,
        api_key: str | None = None,
        *,
        gateway_url: str = DEFAULT_PORTKEY_GATEWAY_URL,
        feedback_url: str | None = None,
        transport: Any = None,
        async_transport: Any = None,
        timeout: float = 30.0,
    ) -> None:
        self._api_key = (api_key or "").strip()
        self.gateway_url = gateway_url.rstrip("/")
        self.feedback_url = feedback_url or f"{self.gateway_url}/feedback"
        self.transport = transport
        self.async_transport = async_transport
        self.timeout = float(timeout)
        self.last_status: int | None = None
        self.failures = 0

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["x-portkey-api-key"] = self._api_key
        return headers

    @staticmethod
    def feedback_payload(entry: Mapping[str, Any]) -> dict[str, Any]:
        """Build the Portkey /v1/feedback body from a recorded entry."""
        feedback = entry.get("feedback")
        if isinstance(feedback, Mapping):
            body = plain(feedback)
        else:
            body = {
                "value": 0,
                "weight": 1.0,
                "metadata": plain(entry.get("metadata") or {}),
            }
            if entry.get("trace_id"):
                body["trace_id"] = entry["trace_id"]
        body.pop("x-portkey-api-key", None)
        return body

    def _send(self, entry: Mapping[str, Any], transport: Any) -> HttpResponse:
        send = transport or urllib_transport
        return coerce_response(
            send(
                "POST",
                self.feedback_url,
                self._headers(),
                encode_json(self.feedback_payload(entry)),
                self.timeout,
            )
        )

    def _finish(self, response: HttpResponse) -> bool:
        self.last_status = response.status_code
        ok = 200 <= response.status_code < 300
        if not ok:
            self.failures += 1
        return ok

    def log(self, entry: Mapping[str, Any]) -> bool:
        """Post feedback synchronously. Returns True on a 2xx response."""
        try:
            response = self._send(entry, self.transport)
        except (TransportError, OSError, ValueError):
            self.failures += 1
            return False
        return self._finish(response)

    record = log

    async def alog(self, entry: Mapping[str, Any]) -> bool:
        """Post feedback asynchronously. Returns True on a 2xx response."""
        try:
            if self.async_transport is not None:
                result = self.async_transport(
                    "POST",
                    self.feedback_url,
                    self._headers(),
                    encode_json(self.feedback_payload(entry)),
                    self.timeout,
                )
                if inspect.isawaitable(result):
                    result = await result
                response = coerce_response(result)
            else:
                response = await asyncio.to_thread(self._send, entry, self.transport)
        except (TransportError, OSError, ValueError):
            self.failures += 1
            return False
        return self._finish(response)

    def __repr__(self) -> str:
        return f"PortkeyFeedbackClient(feedback_url={self.feedback_url!r})"


class AsyncPortkeyFeedbackClient(PortkeyFeedbackClient):
    """Async-oriented Portkey feedback client (same API as PortkeyFeedbackClient)."""

    def __repr__(self) -> str:
        return f"AsyncPortkeyFeedbackClient(feedback_url={self.feedback_url!r})"


__all__ = [
    "DEFAULT_PORTKEY_GATEWAY_URL",
    "AsyncPortkeyFeedbackClient",
    "FallbackPortkeyLogger",
    "PortkeyFeedbackClient",
    "new_trace_id",
    "plain",
    "safe_call",
]
