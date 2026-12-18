"""PostHog capture clients and $ai_generation event targets for the Idemcore PostHog integration."""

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
from .redaction import sanitize_metadata, secrets_scrubber

DEFAULT_POSTHOG_HOST = "https://us.i.posthog.com"
POSTHOG_ENV_KEY = "POSTHOG_API_KEY"
POSTHOG_ENV_HOST = "POSTHOG_HOST"
AI_GENERATION_EVENT = "$ai_generation"

_ids = itertools.count(1)
_ids_lock = threading.Lock()


def _next_id(prefix: str) -> str:
    with _ids_lock:
        return f"{prefix}-{next(_ids)}"


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat()


def new_id() -> str:
    """Return a new random identifier (trace or span id)."""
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


def sanitize_event(event: Mapping[str, Any], secrets: Any = None) -> dict[str, Any]:
    """Return an event copy whose properties are scrubbed of secret-named keys and key values.

    The PostHog project key, when a capture body carries it as the top-level
    api_key auth field, is kept outside properties.
    """
    out = plain(event)
    if not isinstance(out, dict):
        return {}
    scrub = secrets_scrubber(secrets)
    props = out.get("properties")
    if isinstance(props, Mapping):
        cleaned = sanitize_metadata(dict(props), drop_signature=True, scrub=scrub)
        out["properties"] = cleaned if isinstance(cleaned, dict) else {}
    for key in list(out):
        if key in ("properties", "api_key"):
            continue
        if isinstance(out[key], str) and scrub is not None:
            out[key] = scrub.sub("[redacted]", out[key])
    return out


class FallbackPostHogRecorder:
    """In-memory replacement for a PostHog client.

    Keeps $ai_generation events in memory so offline and unit tests run
    without the posthog SDK and without network access.
    """

    def __init__(self) -> None:
        self._events: list[dict[str, Any]] = []
        self._lock = threading.RLock()

    def capture(
        self,
        distinct_id: Any = None,
        event: Any = None,
        properties: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> str:
        """Store one event and return its id.

        Accepts the PostHog SDK positional form capture(distinct_id, event,
        properties), the keyword form capture(event, distinct_id=...,
        properties=...), or a whole event mapping as the opening argument.
        """
        if isinstance(distinct_id, Mapping):
            record = plain(distinct_id)
            record = record if isinstance(record, dict) else {}
        else:
            if isinstance(distinct_id, str) and distinct_id.startswith("$") and event is None:
                distinct_id, event = None, distinct_id
            record = {
                "event": kwargs.get("event", event) or AI_GENERATION_EVENT,
                "distinct_id": kwargs.get("distinct_id", distinct_id),
                "properties": plain(
                    properties if properties is not None else kwargs.get("properties") or {}
                ),
            }
        record.setdefault("id", _next_id("posthog-event"))
        record.setdefault("captured_at", _now())
        with self._lock:
            self._events.append(record)
        return str(record["id"])

    record = capture
    capture_event = capture
    log = capture

    @property
    def events(self) -> list[dict[str, Any]]:
        with self._lock:
            return copy.deepcopy(self._events)

    @property
    def properties(self) -> list[dict[str, Any]]:
        """Return the properties of every stored event."""
        return [dict(e.get("properties") or {}) for e in self.events]

    def payloads(self) -> dict[str, Any]:
        """Return stored receipts/<sha256>.json payloads keyed by event id and path."""
        out: dict[str, Any] = {}
        for e in self.events:
            for name, value in dict(e.get("properties") or {}).items():
                if str(name).startswith("receipts/"):
                    out[f"{e.get('id')}/{name}"] = plain(value)
        return out

    def clear(self) -> None:
        with self._lock:
            self._events.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._events)

    def __repr__(self) -> str:
        return f"FallbackPostHogRecorder(events={len(self)})"


class PostHogCaptureClient:
    """HTTP client posting events to the PostHog capture endpoint (POST /capture/).

    The PostHog project key is sent as the top-level api_key field of the
    capture body (the PostHog capture authentication field) and is never
    placed inside event properties. Requests use the Python standard library
    (urllib.request) or an injected transport callable.
    """

    def __init__(
        self,
        api_key: str | None = None,
        *,
        host: str = DEFAULT_POSTHOG_HOST,
        capture_url: str | None = None,
        transport: Any = None,
        async_transport: Any = None,
        timeout: float = 30.0,
        secrets: Any = None,
    ) -> None:
        self._api_key = (api_key or "").strip()
        self.host = host.rstrip("/")
        self.capture_url = capture_url or f"{self.host}/capture/"
        self.transport = transport
        self.async_transport = async_transport
        self.timeout = float(timeout)
        self.secrets = list(secrets or [])
        self.last_status: int | None = None
        self.failures = 0
        self._lock = threading.Lock()

    def _secrets(self) -> list[str]:
        return [*self.secrets, *([self._api_key] if self._api_key else [])]

    @staticmethod
    def _headers() -> dict[str, str]:
        return {"Content-Type": "application/json"}

    def capture_body(self, event: Mapping[str, Any]) -> dict[str, Any]:
        """Build the PostHog /capture/ body from an event."""
        clean = sanitize_event(event, self._secrets())
        body: dict[str, Any] = {
            "api_key": self._api_key,
            "event": clean.get("event") or AI_GENERATION_EVENT,
            "properties": dict(clean.get("properties") or {}),
        }
        distinct = clean.get("distinct_id")
        if distinct is not None:
            body["distinct_id"] = distinct
            body["properties"].setdefault("distinct_id", distinct)
        if clean.get("timestamp"):
            body["timestamp"] = clean["timestamp"]
        body["properties"].pop("api_key", None)
        return body

    def _normalize_args(
        self,
        distinct_id: Any,
        event: Any,
        properties: Mapping[str, Any] | None,
        kwargs: Mapping[str, Any],
    ) -> dict[str, Any]:
        if isinstance(distinct_id, Mapping):
            return plain(distinct_id)
        if isinstance(distinct_id, str) and distinct_id.startswith("$") and event is None:
            distinct_id, event = None, distinct_id
        return {
            "event": kwargs.get("event", event) or AI_GENERATION_EVENT,
            "distinct_id": kwargs.get("distinct_id", distinct_id),
            "properties": plain(
                properties if properties is not None else kwargs.get("properties") or {}
            ),
        }

    def _post(self, body: Mapping[str, Any], transport: Any) -> HttpResponse:
        send = transport or urllib_transport
        return coerce_response(
            send("POST", self.capture_url, self._headers(), encode_json(body), self.timeout)
        )

    def _finish(self, response: HttpResponse) -> bool:
        with self._lock:
            self.last_status = response.status_code
            ok = 200 <= response.status_code < 300
            if not ok:
                self.failures += 1
        return ok

    def _count_failure(self) -> None:
        with self._lock:
            self.failures += 1

    def capture_event(self, event: Mapping[str, Any]) -> bool:
        """Post one event synchronously. Returns True on a 2xx response."""
        try:
            response = self._post(self.capture_body(event), self.transport)
        except (TransportError, OSError, ValueError):
            self._count_failure()
            return False
        return self._finish(response)

    def capture(
        self,
        distinct_id: Any = None,
        event: Any = None,
        properties: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> bool:
        """PostHog-SDK-style capture, posting synchronously to /capture/."""
        return self.capture_event(self._normalize_args(distinct_id, event, properties, kwargs))

    record = capture_event
    log = capture_event

    async def acapture_event(self, event: Mapping[str, Any]) -> bool:
        """Post one event asynchronously. Returns True on a 2xx response."""
        body = self.capture_body(event)
        try:
            if self.async_transport is not None:
                result = self.async_transport(
                    "POST", self.capture_url, self._headers(), encode_json(body), self.timeout
                )
                if inspect.isawaitable(result):
                    result = await result
                response = coerce_response(result)
            else:
                response = await asyncio.to_thread(self._post, body, self.transport)
        except (TransportError, OSError, ValueError):
            self._count_failure()
            return False
        return self._finish(response)

    async def acapture(
        self,
        distinct_id: Any = None,
        event: Any = None,
        properties: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> bool:
        """PostHog-SDK-style capture, posting asynchronously to /capture/."""
        return await self.acapture_event(
            self._normalize_args(distinct_id, event, properties, kwargs)
        )

    def __repr__(self) -> str:
        return f"PostHogCaptureClient(capture_url={self.capture_url!r})"


def _call_capture(fn: Any, event: Mapping[str, Any]) -> tuple[bool, Any]:
    distinct = event.get("distinct_id")
    name = event.get("event") or AI_GENERATION_EVENT
    props = copy.deepcopy(dict(event.get("properties") or {}))
    attempts: list[tuple[tuple[Any, ...], dict[str, Any]]] = [
        ((), {"distinct_id": distinct, "event": name, "properties": props}),
        ((name,), {"distinct_id": distinct, "properties": props}),
        ((distinct, name, props), {}),
        ((copy.deepcopy(dict(event)),), {}),
    ]
    for args, kw in attempts:
        try:
            return True, fn(*args, **kw)
        except TypeError:
            continue
        except Exception:  # noqa: BLE001 - duck-typed target may fail in many ways
            return False, None
    return False, None


def emit_event(target: Any, event: Mapping[str, Any]) -> tuple[list[str], Any]:
    """Send a $ai_generation event to a duck-typed PostHog target.

    Supported targets:
    - FallbackPostHogRecorder or PostHogCaptureClient.
    - Any object with capture() (for example a posthog module or Posthog
      client instance). Keyword, positional, and whole-event call forms are
      tried.
    - An object with capture_event(), record_event(), or record().
    - A plain list (the event is appended) or a plain dict (the event is
      stored under "events").
    Returns (places written, raw return value or awaitable).
    """
    if target is None:
        return [], None
    snapshot = copy.deepcopy(dict(event))
    if isinstance(target, PostHogCaptureClient):
        return ["PostHogCaptureClient"], target.capture_event(snapshot)
    if isinstance(target, FallbackPostHogRecorder):
        return ["FallbackPostHogRecorder"], target.capture(snapshot)
    if isinstance(target, list):
        target.append(snapshot)
        return ["list"], None
    if isinstance(target, dict):
        events = target.setdefault("events", [])
        if isinstance(events, list):
            events.append(snapshot)
        return ["dict"], None
    fn = getattr(target, "capture", None)
    if callable(fn):
        ok, result = _call_capture(fn, snapshot)
        return (["capture"] if ok else []), result
    for name in ("capture_event", "record_event", "record", "log"):
        method = getattr(target, name, None)
        if callable(method):
            try:
                return [name], method(snapshot)
            except Exception:  # noqa: BLE001
                return [], None
    return [], None


__all__ = [
    "AI_GENERATION_EVENT",
    "DEFAULT_POSTHOG_HOST",
    "POSTHOG_ENV_HOST",
    "POSTHOG_ENV_KEY",
    "FallbackPostHogRecorder",
    "PostHogCaptureClient",
    "emit_event",
    "new_id",
    "plain",
    "sanitize_event",
]
