"""Duck-typed Braintrust helpers and an in-memory fallback client for offline use."""

from __future__ import annotations

import copy
import importlib.util
import itertools
import threading
from collections.abc import Mapping
from typing import Any

try:  # pragma: no cover - depends on the environment
    BRAINTRUST_AVAILABLE = importlib.util.find_spec("braintrust") is not None
except (ImportError, ValueError):  # pragma: no cover
    BRAINTRUST_AVAILABLE = False

_ids = itertools.count(1)
_ids_lock = threading.Lock()


def _next_id(prefix: str) -> str:
    with _ids_lock:
        return f"{prefix}-{next(_ids)}"


class FallbackAttachment:
    """In-memory replacement for braintrust.Attachment."""

    def __init__(
        self,
        *,
        data: str | bytes | bytearray,
        filename: str,
        content_type: str = "application/json",
    ) -> None:
        self.data = data
        self.filename = filename
        self.content_type = content_type

    def text(self) -> str:
        """Return the attachment data decoded as UTF-8 text."""
        if isinstance(self.data, (bytes, bytearray)):
            return bytes(self.data).decode("utf-8")
        return str(self.data)

    def reference(self) -> dict[str, Any]:
        return {
            "type": "fallback_attachment",
            "filename": self.filename,
            "content_type": self.content_type,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "filename": self.filename,
            "content_type": self.content_type,
            "data": self.text(),
        }

    def __repr__(self) -> str:
        return f"FallbackAttachment(filename={self.filename!r})"


def _plain(value: Any) -> Any:
    """Deep-copy a logged value, converting attachments to plain dictionaries."""
    if isinstance(value, FallbackAttachment):
        return value.to_dict()
    if hasattr(value, "filename") and hasattr(value, "data") and not isinstance(value, type):
        data = value.data
        if isinstance(data, (bytes, bytearray)):
            data = bytes(data).decode("utf-8", errors="replace")
        return {
            "filename": getattr(value, "filename", None),
            "content_type": getattr(value, "content_type", None),
            "data": copy.deepcopy(data),
        }
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return copy.deepcopy(value)


def _merge_event(row: dict[str, Any], event: Mapping[str, Any]) -> None:
    for key, value in event.items():
        if value is None:
            continue
        if key in ("metadata", "scores", "metrics") and isinstance(value, Mapping):
            current = row.get(key)
            if not isinstance(current, dict):
                current = {}
                row[key] = current
            current.update(_plain(value))
        elif key == "tags" and isinstance(value, (list, tuple)):
            current_tags = row.get("tags")
            if not isinstance(current_tags, list):
                current_tags = []
                row["tags"] = current_tags
            current_tags.extend(str(t) for t in value)
        else:
            row[key] = _plain(value)


class FallbackSpan:
    """In-memory replacement for a Braintrust span."""

    def __init__(
        self,
        owner: FallbackBraintrustClient,
        *,
        name: str | None = None,
        parent_id: str | None = None,
        span_attributes: Mapping[str, Any] | None = None,
        event: Mapping[str, Any] | None = None,
    ) -> None:
        self.id = _next_id("span")
        self.name = name
        self.parent_id = parent_id
        self._owner = owner
        self._lock = threading.Lock()
        self.row: dict[str, Any] = {
            "id": self.id,
            "span_id": self.id,
            "parent_id": parent_id,
            "span_attributes": {"name": name, **dict(span_attributes or {})},
        }
        if event:
            _merge_event(self.row, event)
        self.closed = False

    def log(self, **event: Any) -> None:
        """Merge event fields (input, output, metadata, scores, metrics, ...) into the span."""
        with self._lock:
            _merge_event(self.row, event)

    def start_span(
        self,
        name: str | None = None,
        span_attributes: Mapping[str, Any] | None = None,
        **event: Any,
    ) -> FallbackSpan:
        """Start a child span."""
        return self._owner._new_span(
            name=name, parent_id=self.id, span_attributes=span_attributes, event=event
        )

    def close(self, end_time: float | None = None) -> None:
        del end_time
        self.closed = True

    def end(self, end_time: float | None = None) -> None:
        self.close(end_time)

    def flush(self) -> None:
        self._owner.flush()

    def __enter__(self) -> FallbackSpan:  # noqa: PYI034
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            return copy.deepcopy(self.row)

    def __repr__(self) -> str:
        return f"FallbackSpan(id={self.id!r}, name={self.name!r})"


class FallbackBraintrustClient:
    """In-memory duck-typed Braintrust experiment/logger for offline tests and inspection."""

    Attachment = FallbackAttachment

    def __init__(
        self,
        project: str | None = None,
        experiment: str | None = None,
        **kwargs: Any,
    ) -> None:
        del kwargs
        self.id = _next_id("braintrust")
        self.project = project or "idemcore"
        self.experiment = experiment
        self._lock = threading.Lock()
        self.rows: list[dict[str, Any]] = []
        self.spans: list[FallbackSpan] = []
        self.flush_count = 0
        self.closed = False

    def _new_span(
        self,
        *,
        name: str | None,
        parent_id: str | None,
        span_attributes: Mapping[str, Any] | None,
        event: Mapping[str, Any] | None,
    ) -> FallbackSpan:
        span = FallbackSpan(
            self, name=name, parent_id=parent_id, span_attributes=span_attributes, event=event
        )
        with self._lock:
            self.spans.append(span)
        return span

    def start_span(
        self,
        name: str | None = None,
        span_attributes: Mapping[str, Any] | None = None,
        **event: Any,
    ) -> FallbackSpan:
        """Start a root span on this in-memory experiment or logger."""
        return self._new_span(
            name=name, parent_id=None, span_attributes=span_attributes, event=event
        )

    def log(
        self,
        input: Any = None,
        output: Any = None,
        expected: Any = None,
        error: str | None = None,
        tags: Any = None,
        scores: Mapping[str, Any] | None = None,
        metadata: Mapping[str, Any] | None = None,
        metrics: Mapping[str, Any] | None = None,
        id: str | None = None,
        **extra: Any,
    ) -> str:
        """Record one logged row and return its id."""
        row_id = id or _next_id("row")
        row: dict[str, Any] = {"id": row_id}
        _merge_event(
            row,
            {
                "input": input,
                "output": output,
                "expected": expected,
                "error": error,
                "tags": tags,
                "scores": scores,
                "metadata": metadata,
                "metrics": metrics,
                **extra,
            },
        )
        with self._lock:
            self.rows.append(row)
        return row_id

    def flush(self) -> None:
        """Count a flush (nothing leaves memory)."""
        with self._lock:
            self.flush_count += 1

    def summarize(self, summarize_scores: bool = True) -> dict[str, Any]:
        """Return a small summary of recorded rows and spans."""
        score_totals: dict[str, list[float]] = {}
        if summarize_scores:
            for record in self.all_records():
                scores = record.get("scores")
                if isinstance(scores, Mapping):
                    for key, value in scores.items():
                        if isinstance(value, (int, float)) and not isinstance(value, bool):
                            score_totals.setdefault(str(key), []).append(float(value))
        return {
            "project": self.project,
            "experiment": self.experiment,
            "rows": len(self.rows),
            "spans": len(self.spans),
            "scores": {
                key: {"count": len(values), "mean": sum(values) / len(values)}
                for key, values in score_totals.items()
                if values
            },
        }

    def close(self) -> None:
        self.closed = True

    def __enter__(self) -> FallbackBraintrustClient:  # noqa: PYI034
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def all_records(self) -> list[dict[str, Any]]:
        """Return copies of all logged rows and span rows."""
        with self._lock:
            rows = copy.deepcopy(self.rows)
            spans = list(self.spans)
        return rows + [s.to_dict() for s in spans]

    def attachments(self) -> list[dict[str, Any]]:
        """Return every attachment-like value found in logged rows and spans."""
        found: list[dict[str, Any]] = []

        def walk(value: Any) -> None:
            if isinstance(value, Mapping):
                if "filename" in value and "data" in value:
                    found.append(dict(value))
                    return
                for item in value.values():
                    walk(item)
            elif isinstance(value, list):
                for item in value:
                    walk(item)

        walk(self.all_records())
        return found

    def clear(self) -> None:
        with self._lock:
            self.rows.clear()
            self.spans.clear()
            self.flush_count = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "project": self.project,
            "experiment": self.experiment,
            "rows": copy.deepcopy(self.rows),
            "spans": [s.to_dict() for s in self.spans],
        }

    def __repr__(self) -> str:
        return f"FallbackBraintrustClient(project={self.project!r}, rows={len(self.rows)})"


def safe_call(obj: Any, method: str, /, *args: Any, **kwargs: Any) -> Any:
    """Call obj.method when it exists and is callable; return None otherwise."""
    fn = getattr(obj, method, None)
    if not callable(fn):
        return None
    try:
        return fn(*args, **kwargs)
    except Exception:  # noqa: BLE001 - duck-typed target may fail in many ways
        return None


def try_call(
    obj: Any, method: str, /, *arg_variants: tuple[tuple[Any, ...], dict[str, Any]]
) -> bool:
    """Try obj.method with each (args, kwargs) variant; True when one succeeds."""
    fn = getattr(obj, method, None)
    if not callable(fn):
        return False
    for args, kwargs in arg_variants:
        try:
            fn(*args, **kwargs)
            return True
        except Exception:  # noqa: BLE001, S112 - try the next signature
            continue
    return False


__all__ = [
    "BRAINTRUST_AVAILABLE",
    "FallbackAttachment",
    "FallbackBraintrustClient",
    "FallbackSpan",
    "safe_call",
    "try_call",
]
