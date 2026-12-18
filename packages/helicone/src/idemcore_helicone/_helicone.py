"""Helicone logging helpers and in-memory fallback logger for offline use."""

from __future__ import annotations

import copy
import datetime as _dt
import itertools
import threading
from collections.abc import Mapping
from typing import Any

import httpx

DEFAULT_HELICONE_LOG_URL = "https://api.worker.helicone.ai/custom/v1/log"

_ids = itertools.count(1)
_ids_lock = threading.Lock()


def _next_id(prefix: str) -> str:
    with _ids_lock:
        return f"{prefix}-{next(_ids)}"


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat()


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


class FallbackHeliconeLogger:
    """In-memory replacement for a Helicone logger.

    Keeps log entries in memory so offline and unit tests run without network
    access. Each entry holds the Helicone custom properties, the
    idemcore_receipt_verified score, the optional redacted
    receipts/<sha256>.json payload, and optional request/response data.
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
        body.setdefault("id", _next_id("helicone-log"))
        body.setdefault("logged_at", _now())
        with self._lock:
            self._entries.append(body)
        return str(body["id"])

    record = log
    log_request = log

    @property
    def entries(self) -> list[dict[str, Any]]:
        with self._lock:
            return copy.deepcopy(self._entries)

    logs = entries

    @property
    def properties(self) -> list[dict[str, Any]]:
        """Return the custom properties of every stored entry."""
        return [dict(e.get("properties") or {}) for e in self.entries]

    @property
    def scores(self) -> list[dict[str, Any]]:
        """Return the scores of every stored entry."""
        return [dict(e.get("scores") or {}) for e in self.entries]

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


class HeliconeLogClient:
    """HTTP client for the Helicone manual (custom) logging endpoint.

    Posts log entries to helicone_log_url (default
    https://api.worker.helicone.ai/custom/v1/log). The Helicone API key is sent
    in the Authorization request header and is never placed in the payload.
    """

    def __init__(
        self,
        api_key: str | None = None,
        *,
        log_url: str = DEFAULT_HELICONE_LOG_URL,
        http_client: httpx.Client | None = None,
        async_http_client: httpx.AsyncClient | None = None,
        timeout: float = 30.0,
    ) -> None:
        self._api_key = (api_key or "").strip()
        self.log_url = log_url
        self.timeout = float(timeout)
        self._http_client = http_client
        self._async_http_client = async_http_client
        self.last_status: int | None = None
        self.failures = 0

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return headers

    def _sync(self) -> httpx.Client:
        if self._http_client is None:
            self._http_client = httpx.Client(timeout=self.timeout)
        return self._http_client

    def log(self, entry: Mapping[str, Any]) -> bool:
        """Post a log entry synchronously. Returns True on a 2xx response."""
        try:
            response = self._sync().post(self.log_url, json=plain(entry), headers=self._headers())
        except httpx.HTTPError:
            self.failures += 1
            return False
        self.last_status = response.status_code
        ok = 200 <= response.status_code < 300
        if not ok:
            self.failures += 1
        return ok

    async def alog(self, entry: Mapping[str, Any]) -> bool:
        """Post a log entry asynchronously. Returns True on a 2xx response."""
        if self._async_http_client is None:
            self._async_http_client = httpx.AsyncClient(timeout=self.timeout)
        try:
            response = await self._async_http_client.post(
                self.log_url, json=plain(entry), headers=self._headers()
            )
        except httpx.HTTPError:
            self.failures += 1
            return False
        self.last_status = response.status_code
        ok = 200 <= response.status_code < 300
        if not ok:
            self.failures += 1
        return ok

    def __repr__(self) -> str:
        return f"HeliconeLogClient(log_url={self.log_url!r})"


__all__ = [
    "DEFAULT_HELICONE_LOG_URL",
    "FallbackHeliconeLogger",
    "HeliconeLogClient",
    "plain",
    "safe_call",
]
