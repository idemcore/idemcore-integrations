"""Duck-typed Sentry AI monitoring adapters for idemcore-sentry.

The package never imports ``sentry_sdk``. Targets are duck-typed:

- The ``sentry_sdk`` module itself, or a ``Scope`` / ``Hub`` object, exposing
  ``start_span(op=..., name=..., description=...)``, ``add_breadcrumb(...)``,
  ``set_context(...)``, ``set_tag(...)``, and optionally
  ``capture_exception(...)`` / ``capture_message(...)``.
- Plain Sentry span objects exposing ``set_data(...)`` (or ``set_attribute``),
  ``set_tag(...)``, and ``set_status(...)``.
- The in-memory :class:`FallbackSentryHub` and :class:`NoOpSentryHub`.
"""

from __future__ import annotations

import copy
import threading
import uuid
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any

GEN_AI_SYSTEM = "idemcore"
SPAN_OP = "gen_ai.chat"
BREADCRUMB_CATEGORY = "gen_ai.idemcore"
CONTEXT_NAME = "idemcore_receipt"


class FallbackSentrySpan:
    """In-memory span that records data, tags, and status like a Sentry span."""

    def __init__(
        self,
        op: str = SPAN_OP,
        name: str | None = None,
        description: str | None = None,
    ) -> None:
        label = name if name is not None else description
        self.op = op
        self.name = label
        self.description = description if description is not None else label
        self.span_id = uuid.uuid4().hex[:16]
        self.trace_id = uuid.uuid4().hex
        self.data: dict[str, Any] = {}
        self.tags: dict[str, Any] = {}
        self.status: str | None = None
        self.error: str | None = None
        self.finished = False

    def set_data(self, key: str, value: Any = None) -> None:
        self.data[str(key)] = copy.deepcopy(value)

    set_attribute = set_data

    def set_tag(self, key: str, value: Any = None) -> None:
        self.tags[str(key)] = value

    def set_status(self, status: str) -> None:
        self.status = str(status)

    def get_data(self, key: str) -> Any:
        return self.data.get(str(key))

    def finish(self) -> None:
        self.finished = True

    def to_dict(self) -> dict[str, Any]:
        return copy.deepcopy(
            {
                "op": self.op,
                "name": self.name,
                "description": self.description,
                "span_id": self.span_id,
                "trace_id": self.trace_id,
                "data": self.data,
                "tags": self.tags,
                "status": self.status,
                "error": self.error,
                "finished": self.finished,
            }
        )

    def __repr__(self) -> str:
        return f"FallbackSentrySpan(op={self.op!r}, name={self.name!r}, status={self.status!r})"


class FallbackSentryHub:
    """In-memory, thread-safe stand-in for the ``sentry_sdk`` module or a Scope."""

    def __init__(self) -> None:
        self.spans: list[FallbackSentrySpan] = []
        self.breadcrumbs: list[dict[str, Any]] = []
        self.contexts: dict[str, Any] = {}
        self.tags: dict[str, Any] = {}
        self.captured: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._stacks: dict[int, list[FallbackSentrySpan]] = {}

    @contextmanager
    def start_span(
        self,
        op: str = SPAN_OP,
        name: str | None = None,
        description: str | None = None,
        **_: Any,
    ) -> Iterator[FallbackSentrySpan]:
        span = FallbackSentrySpan(op, name=name, description=description)
        with self._lock:
            self.spans.append(span)
        with self._lock:
            stack = self._stacks.setdefault(threading.get_ident(), [])
        stack.append(span)
        try:
            yield span
        except BaseException as exc:
            span.error = type(exc).__name__
            raise
        finally:
            stack.pop()
            span.finish()

    start_transaction = start_span

    def get_current_span(self) -> FallbackSentrySpan | None:
        with self._lock:
            stack = self._stacks.get(threading.get_ident())
            return stack[-1] if stack else None

    def add_breadcrumb(
        self,
        crumb: Mapping[str, Any] | None = None,
        *,
        category: str | None = None,
        message: str | None = None,
        level: str | None = None,
        data: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        record: dict[str, Any] = dict(crumb) if isinstance(crumb, Mapping) else {}
        if category is not None:
            record["category"] = category
        if message is not None:
            record["message"] = message
        if level is not None:
            record["level"] = level
        if data is not None:
            record["data"] = copy.deepcopy(dict(data))
        record.setdefault("category", kwargs.get("type"))
        with self._lock:
            self.breadcrumbs.append(copy.deepcopy(record))

    def set_context(self, key: str, value: Any) -> None:
        with self._lock:
            self.contexts[str(key)] = copy.deepcopy(value)

    def set_tag(self, key: str, value: Any = None) -> None:
        with self._lock:
            self.tags[str(key)] = value

    def capture_exception(self, error: Any = None, **_: Any) -> str:
        with self._lock:
            self.captured.append(
                {"kind": "exception", "type": type(error).__name__ if error is not None else None}
            )
        return uuid.uuid4().hex

    def capture_message(self, message: str, level: str | None = None, **_: Any) -> str:
        with self._lock:
            self.captured.append({"kind": "message", "message": str(message), "level": level})
        return uuid.uuid4().hex

    @property
    def last_span(self) -> FallbackSentrySpan | None:
        with self._lock:
            return self.spans[-1] if self.spans else None

    @property
    def last_breadcrumb(self) -> dict[str, Any] | None:
        with self._lock:
            return copy.deepcopy(self.breadcrumbs[-1]) if self.breadcrumbs else None

    def clear(self) -> None:
        with self._lock:
            self.spans.clear()
            self.breadcrumbs.clear()
            self.contexts.clear()
            self.tags.clear()
            self.captured.clear()
            self._stacks.clear()

    def __repr__(self) -> str:
        return f"FallbackSentryHub(spans={len(self.spans)}, breadcrumbs={len(self.breadcrumbs)})"


class _NoOpContext:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *exc: object) -> bool:
        return False


class NoOpSentryHub:
    """Disabled Sentry target: records and emits nothing."""

    enabled = False

    def start_span(self, *args: Any, **kwargs: Any) -> _NoOpContext:
        return _NoOpContext()

    start_transaction = start_span

    def get_current_span(self, *args: Any, **kwargs: Any) -> None:
        return None

    def add_breadcrumb(self, *args: Any, **kwargs: Any) -> None:
        return None

    def set_context(self, *args: Any, **kwargs: Any) -> None:
        return None

    def set_tag(self, *args: Any, **kwargs: Any) -> None:
        return None

    def capture_exception(self, *args: Any, **kwargs: Any) -> None:
        return None

    def capture_message(self, *args: Any, **kwargs: Any) -> None:
        return None

    def __repr__(self) -> str:
        return "NoOpSentryHub()"


__all__ = [
    "BREADCRUMB_CATEGORY",
    "CONTEXT_NAME",
    "GEN_AI_SYSTEM",
    "SPAN_OP",
    "FallbackSentryHub",
    "FallbackSentrySpan",
    "NoOpSentryHub",
]
