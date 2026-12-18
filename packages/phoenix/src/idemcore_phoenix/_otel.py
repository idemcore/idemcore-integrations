"""OpenTelemetry / Arize Phoenix bridge with a lightweight in-memory fallback.

When ``opentelemetry-api`` is importable, tracers and spans come from the real
OpenTelemetry API (and record through the configured SDK ``TracerProvider``).
Otherwise a small built-in FallbackPhoenixTracer and FallbackPhoenixSpan implement the subset of the span
protocol used by this package (``set_attribute``, ``add_event``,
``set_status``, ``record_exception``, ``end`` and context-manager use), so the
package and its unit tests work without the optional ``opentelemetry`` extra.
"""

from __future__ import annotations

import enum
import threading
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from types import TracebackType
from typing import Any

INSTRUMENTATION_NAME = "idemcore_phoenix"
INSTRUMENTATION_VERSION = "0.1.0"

try:  # pragma: no cover - depends on the optional extra
    from opentelemetry import trace as _otel_trace
    from opentelemetry.trace import Status as _OtelStatus
    from opentelemetry.trace import StatusCode as _OtelStatusCode

    OTEL_AVAILABLE = True
except Exception:  # noqa: BLE001 - optional dependency may be absent or broken
    _otel_trace = None  # type: ignore[assignment]
    OTEL_AVAILABLE = False


class FallbackStatusCode(enum.Enum):
    """Stand-in for ``opentelemetry.trace.StatusCode``."""

    UNSET = 0
    OK = 1
    ERROR = 2


class FallbackStatus:
    """Stand-in for ``opentelemetry.trace.Status``."""

    def __init__(self, status_code: FallbackStatusCode, description: str | None = None) -> None:
        self.status_code = status_code
        self.description = description

    def __repr__(self) -> str:
        return f"FallbackStatus({self.status_code.name}, {self.description!r})"


if OTEL_AVAILABLE:  # pragma: no cover - exercised with the extra installed
    StatusCode: Any = _OtelStatusCode
else:
    StatusCode = FallbackStatusCode


def _clean_attributes(attributes: Mapping[str, Any] | None) -> dict[str, Any]:
    if not attributes:
        return {}
    clean: dict[str, Any] = {}
    for key, value in attributes.items():
        if value is None:
            continue
        if isinstance(value, (str, bool, int, float)):
            clean[str(key)] = value
        elif isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
            clean[str(key)] = [str(v) for v in value]
        else:
            clean[str(key)] = str(value)
    return clean


class FallbackPhoenixEvent:
    """Recorded span event."""

    def __init__(self, name: str, attributes: Mapping[str, Any] | None = None) -> None:
        self.name = name
        self.attributes = _clean_attributes(attributes)
        self.timestamp = time.time_ns()


class FallbackPhoenixSpan:
    """Minimal in-memory span used when OpenTelemetry is not installed."""

    def __init__(self, name: str, attributes: Mapping[str, Any] | None = None) -> None:
        self.name = name
        self.attributes: dict[str, Any] = _clean_attributes(attributes)
        self.events: list[FallbackPhoenixEvent] = []
        self.status = FallbackStatus(FallbackStatusCode.UNSET)
        self.exceptions: list[BaseException] = []
        self.start_time = time.time_ns()
        self.end_time: int | None = None
        self._lock = threading.Lock()

    def set_attribute(self, key: str, value: Any) -> FallbackPhoenixSpan:
        if value is not None:
            with self._lock:
                self.attributes.update(_clean_attributes({key: value}))
        return self

    def set_attributes(self, attributes: Mapping[str, Any]) -> FallbackPhoenixSpan:
        with self._lock:
            self.attributes.update(_clean_attributes(attributes))
        return self

    def add_event(
        self,
        name: str,
        attributes: Mapping[str, Any] | None = None,
        timestamp: int | None = None,
    ) -> FallbackPhoenixSpan:
        event = FallbackPhoenixEvent(name, attributes)
        if timestamp is not None:
            event.timestamp = timestamp
        with self._lock:
            self.events.append(event)
        return self

    def set_status(self, status: Any, description: str | None = None) -> FallbackPhoenixSpan:
        if isinstance(status, FallbackStatus):
            self.status = status
        elif isinstance(status, FallbackStatusCode):
            self.status = FallbackStatus(status, description)
        else:
            inner = getattr(status, "status_code", status)
            if description is None:
                description = getattr(status, "description", None)
            name = getattr(inner, "name", str(inner)).upper()
            code = FallbackStatusCode.__members__.get(name, FallbackStatusCode.UNSET)
            self.status = FallbackStatus(code, description)
        return self

    def update_name(self, name: str) -> FallbackPhoenixSpan:
        self.name = name
        return self

    def record_exception(
        self,
        exception: BaseException,
        attributes: Mapping[str, Any] | None = None,
        timestamp: int | None = None,
        escaped: bool = False,
    ) -> FallbackPhoenixSpan:
        self.exceptions.append(exception)
        self.add_event(
            "exception",
            {
                "exception.type": type(exception).__qualname__,
                "exception.message": str(exception),
                "exception.escaped": bool(escaped),
                **dict(attributes or {}),
            },
            timestamp,
        )
        return self

    def is_recording(self) -> bool:
        return self.end_time is None

    def end(self, end_time: int | None = None) -> None:
        if self.end_time is None:
            self.end_time = end_time if end_time is not None else time.time_ns()

    def get_span_context(self) -> None:
        return None

    def __enter__(self) -> FallbackPhoenixSpan:  # noqa: PYI034
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if exc is not None:
            self.record_exception(exc, escaped=True)
            self.set_status(FallbackStatusCode.ERROR, str(exc))
        self.end()


class FallbackPhoenixTracer:
    """Minimal tracer that keeps finished and live spans in memory."""

    def __init__(self, name: str = INSTRUMENTATION_NAME) -> None:
        self.name = name
        self.spans: list[FallbackPhoenixSpan] = []
        self._lock = threading.Lock()
        self.annotations: list[dict[str, Any]] = []

    def record_annotation(self, annotation: Mapping[str, Any]) -> None:
        """Store an evaluation/annotation record in memory."""
        with self._lock:
            self.annotations.append(dict(annotation))

    def start_span(self, name: str, attributes: Mapping[str, Any] | None = None, **_: Any) -> Any:
        span = FallbackPhoenixSpan(name, attributes)
        with self._lock:
            self.spans.append(span)
        return span

    @contextmanager
    def start_as_current_span(
        self,
        name: str,
        attributes: Mapping[str, Any] | None = None,
        record_exception: bool = True,
        set_status_on_exception: bool = True,
        **kwargs: Any,
    ) -> Iterator[Any]:
        span = self.start_span(name, attributes)
        try:
            yield span
        except BaseException as exc:
            if record_exception:
                span.record_exception(exc, escaped=True)
            if set_status_on_exception:
                span.set_status(FallbackStatusCode.ERROR, str(exc))
            raise
        finally:
            span.end()

    def finished_spans(self) -> list[FallbackPhoenixSpan]:
        with self._lock:
            return [s for s in self.spans if s.end_time is not None]

    def clear(self) -> None:
        with self._lock:
            self.spans.clear()
            self.annotations.clear()


def get_tracer(
    tracer: Any = None,
    *,
    tracer_provider: Any = None,
    name: str = INSTRUMENTATION_NAME,
) -> Any:
    """Return ``tracer`` if given, else an OpenTelemetry tracer, else a fallback tracer."""
    if tracer is not None:
        return tracer
    if OTEL_AVAILABLE:  # pragma: no cover - exercised with the extra installed
        return _otel_trace.get_tracer(
            name, INSTRUMENTATION_VERSION, tracer_provider=tracer_provider
        )
    return FallbackPhoenixTracer(name)


def get_current_span() -> Any:
    """Return the current OpenTelemetry span, or ``None`` without OpenTelemetry."""
    if OTEL_AVAILABLE:  # pragma: no cover - exercised with the extra installed
        return _otel_trace.get_current_span()
    return None


def make_status(code: str, description: str | None = None) -> Any:
    """Build a status object for ``code`` ("ERROR" or "OK") for either backend."""
    if OTEL_AVAILABLE:  # pragma: no cover - exercised with the extra installed
        status_code = _OtelStatusCode.ERROR if code == "ERROR" else _OtelStatusCode.OK
        return _OtelStatus(status_code, description)
    status_code = FallbackStatusCode.ERROR if code == "ERROR" else FallbackStatusCode.OK
    return FallbackStatus(status_code, description)


def is_error_status(span: Any) -> bool:
    """Return True if ``span`` (real or fallback) carries an error status."""
    status = getattr(span, "status", None)
    code = getattr(status, "status_code", None)
    return getattr(code, "name", None) == "ERROR"


FallbackEvent = FallbackPhoenixEvent
FallbackSpan = FallbackPhoenixSpan
FallbackTracer = FallbackPhoenixTracer


__all__ = [
    "INSTRUMENTATION_NAME",
    "INSTRUMENTATION_VERSION",
    "OTEL_AVAILABLE",
    "FallbackEvent",
    "FallbackPhoenixEvent",
    "FallbackPhoenixSpan",
    "FallbackPhoenixTracer",
    "FallbackSpan",
    "FallbackStatus",
    "FallbackStatusCode",
    "FallbackTracer",
    "StatusCode",
    "get_current_span",
    "get_tracer",
    "is_error_status",
    "make_status",
]
