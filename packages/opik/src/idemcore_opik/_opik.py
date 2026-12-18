"""Duck-typed Comet Opik helpers and in-memory fallback objects for offline use."""

from __future__ import annotations

import copy
import datetime as _dt
import importlib.util
import itertools
import threading
import uuid
from collections.abc import Mapping
from typing import Any

try:  # pragma: no cover - depends on the environment
    OPIK_AVAILABLE = importlib.util.find_spec("opik") is not None
except (ImportError, ValueError):  # pragma: no cover
    OPIK_AVAILABLE = False

_ids = itertools.count(1)
_ids_lock = threading.Lock()


def _next_id(prefix: str) -> str:
    with _ids_lock:
        return f"{prefix}-{next(_ids)}"


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat()


def _copyable(value: Any) -> bool:
    try:
        copy.deepcopy(value)
    except Exception:  # noqa: BLE001
        return False
    return True


def _plain(value: Any) -> Any:
    """Deep-copy a recorded value, converting attachment objects and bytes to plain data."""
    if isinstance(value, (bytes, bytearray)):
        return bytes(value).decode("utf-8", errors="replace")
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if hasattr(value, "model_dump") and callable(value.model_dump):
        try:
            return _plain(value.model_dump())
        except Exception:  # noqa: BLE001 - duck-typed value
            return str(value)
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (_dt.datetime, uuid.UUID)):
        return str(value)
    return copy.deepcopy(value) if _copyable(value) else str(value)


def attachment_parts(item: Any, index: int = 0) -> tuple[str, Any, str | None]:
    """Return (file_name, data, content_type) for an Opik-style attachment or mapping."""
    if isinstance(item, Mapping):
        name = item.get("file_name") or item.get("name")
        return (
            str(name or f"attachment-{index}"),
            item.get("data"),
            item.get("content_type"),
        )
    name = getattr(item, "file_name", None)
    data = getattr(item, "data", None)
    ctype = getattr(item, "content_type", None)
    return str(name or f"attachment-{index}"), data, ctype


class _FallbackObservation:
    """Shared in-memory state for fallback traces and spans."""

    kind = "trace"

    def __init__(
        self,
        *,
        id: str,
        name: str | None,
        project_name: str | None,
        input: Any = None,
        output: Any = None,
        metadata: Any = None,
        tags: Any = None,
        feedback_scores: Any = None,
        attachments: Any = None,
        store: dict[str, Any] | None = None,
    ) -> None:
        self.id = id
        self.name = name
        self.project_name = project_name
        self.input = _plain(input) if input is not None else None
        self.output = _plain(output) if output is not None else None
        self.metadata: dict[str, Any] = (
            dict(_plain(metadata)) if isinstance(metadata, Mapping) else {}
        )
        self.tags = list(tags) if tags else []
        self.feedback_scores: list[dict[str, Any]] = []
        self.attachments: dict[str, dict[str, Any]] = {}
        self.start_time = _now()
        self.end_time: str | None = None
        self._store = store if store is not None else {}
        self._lock = threading.RLock()
        self.add_attachments(attachments)
        for score in feedback_scores or []:
            if isinstance(score, Mapping):
                self.log_feedback_score(
                    str(score.get("name")),
                    float(score.get("value", 0.0)),
                    category_name=score.get("category_name"),
                    reason=score.get("reason"),
                )

    def add_attachments(self, attachments: Any) -> None:
        if not attachments:
            return
        items = attachments if isinstance(attachments, (list, tuple)) else [attachments]
        with self._lock:
            for index, item in enumerate(items):
                name, data, ctype = attachment_parts(item, index)
                self.attachments[name] = {"content_type": ctype, "data": _plain(data)}

    def _merge(
        self,
        *,
        metadata: Any = None,
        input: Any = None,
        output: Any = None,
        tags: Any = None,
    ) -> None:
        with self._lock:
            if isinstance(metadata, Mapping):
                self.metadata.update(_plain(metadata))
            if input is not None:
                if isinstance(self.input, dict) and isinstance(input, Mapping):
                    self.input.update(_plain(input))
                else:
                    self.input = _plain(input)
            if output is not None:
                if isinstance(self.output, dict) and isinstance(output, Mapping):
                    self.output.update(_plain(output))
                else:
                    self.output = _plain(output)
            for tag in tags or []:
                if tag not in self.tags:
                    self.tags.append(tag)

    def update(
        self,
        end_time: Any = None,
        metadata: Any = None,
        input: Any = None,
        output: Any = None,
        tags: Any = None,
        **kwargs: Any,
    ) -> None:
        """Merge metadata, input, output, and tags into this observation."""
        self._merge(metadata=metadata, input=input, output=output, tags=tags)
        if end_time is not None:
            self.end_time = str(end_time)

    def end(
        self,
        end_time: Any = None,
        metadata: Any = None,
        input: Any = None,
        output: Any = None,
        tags: Any = None,
        **kwargs: Any,
    ) -> None:
        """Merge attributes and mark this observation as ended."""
        self._merge(metadata=metadata, input=input, output=output, tags=tags)
        self.end_time = str(end_time) if end_time is not None else _now()

    def log_feedback_score(
        self,
        name: str,
        value: float,
        category_name: str | None = None,
        reason: str | None = None,
    ) -> None:
        """Record a feedback score on this observation."""
        entry = {
            "id": self.id,
            "entity": self.kind,
            "name": name,
            "value": float(value),
            "category_name": category_name,
            "reason": reason,
        }
        with self._lock:
            self.feedback_scores.append(entry)
            sink = self._store.get("feedback")
            if isinstance(sink, list):
                sink.append(copy.deepcopy(entry))

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "id": self.id,
                "kind": self.kind,
                "name": self.name,
                "project_name": self.project_name,
                "input": _plain(self.input),
                "output": _plain(self.output),
                "metadata": _plain(self.metadata),
                "tags": list(self.tags),
                "feedback_scores": copy.deepcopy(self.feedback_scores),
                "attachments": _plain(self.attachments),
                "start_time": self.start_time,
                "end_time": self.end_time,
            }


class FallbackOpikSpan(_FallbackObservation):
    """In-memory replacement for an Opik span."""

    kind = "span"

    def __init__(
        self,
        *,
        trace_id: str,
        parent_span_id: str | None = None,
        type: str = "general",
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.trace_id = trace_id
        self.parent_span_id = parent_span_id
        self.type = type
        self.spans: list[FallbackOpikSpan] = []

    def span(self, **kwargs: Any) -> FallbackOpikSpan:
        """Create a nested fallback span."""
        child = _new_span(
            self._store,
            trace_id=self.trace_id,
            parent_span_id=kwargs.pop("parent_span_id", None) or self.id,
            project_name=kwargs.pop("project_name", None) or self.project_name,
            **kwargs,
        )
        with self._lock:
            self.spans.append(child)
        return child

    def to_dict(self) -> dict[str, Any]:
        out = super().to_dict()
        out["trace_id"] = self.trace_id
        out["parent_span_id"] = self.parent_span_id
        out["type"] = self.type
        return out


def _new_span(store: dict[str, Any], **kwargs: Any) -> FallbackOpikSpan:
    kwargs.setdefault("id", None)
    kwargs["id"] = kwargs["id"] or _next_id("span")
    kwargs = {
        k: v
        for k, v in kwargs.items()
        if k
        in {
            "trace_id",
            "parent_span_id",
            "type",
            "id",
            "name",
            "project_name",
            "input",
            "output",
            "metadata",
            "tags",
            "feedback_scores",
            "attachments",
        }
    }
    span = FallbackOpikSpan(store=store, **kwargs)
    spans = store.get("spans")
    if isinstance(spans, list):
        spans.append(span)
    return span


class FallbackOpikTrace(_FallbackObservation):
    """In-memory replacement for an Opik trace."""

    kind = "trace"

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.spans: list[FallbackOpikSpan] = []

    def span(self, **kwargs: Any) -> FallbackOpikSpan:
        """Create a fallback span under this trace."""
        child = _new_span(
            self._store,
            trace_id=self.id,
            project_name=kwargs.pop("project_name", None) or self.project_name,
            **kwargs,
        )
        with self._lock:
            self.spans.append(child)
        return child

    def to_dict(self) -> dict[str, Any]:
        out = super().to_dict()
        out["spans"] = [s.to_dict() for s in self.spans]
        return out


class FallbackOpikClient:
    """In-memory replacement for opik.Opik.

    Supports trace, span, update_trace, update_span, log_traces_feedback_scores,
    log_spans_feedback_scores, and flush, plus inspection helpers (traces, spans,
    feedback, attachments, get_trace, get_span, to_dict) so unit tests run offline.
    """

    def __init__(self, project_name: str | None = None) -> None:
        self.project_name = project_name
        self._lock = threading.RLock()
        self._traces: list[FallbackOpikTrace] = []
        self._spans: list[FallbackOpikSpan] = []
        self._feedback: list[dict[str, Any]] = []
        self._store: dict[str, Any] = {"spans": self._spans, "feedback": self._feedback}
        self.flush_count = 0

    def trace(
        self,
        id: str | None = None,
        name: str | None = None,
        input: Any = None,
        output: Any = None,
        metadata: Any = None,
        tags: Any = None,
        feedback_scores: Any = None,
        project_name: str | None = None,
        attachments: Any = None,
        **kwargs: Any,
    ) -> FallbackOpikTrace:
        """Create an in-memory trace."""
        trace = FallbackOpikTrace(
            id=id or _next_id("trace"),
            name=name,
            project_name=project_name or self.project_name,
            input=input,
            output=output,
            metadata=metadata,
            tags=tags,
            feedback_scores=feedback_scores,
            attachments=attachments,
            store=self._store,
        )
        with self._lock:
            self._traces.append(trace)
        return trace

    def span(
        self,
        trace_id: str | None = None,
        project_name: str | None = None,
        **kwargs: Any,
    ) -> FallbackOpikSpan:
        """Create an in-memory span, attached to trace_id when given."""
        with self._lock:
            span = _new_span(
                self._store,
                trace_id=trace_id or _next_id("trace"),
                project_name=project_name or self.project_name,
                **kwargs,
            )
            parent = self.get_trace(trace_id) if trace_id else None
            if parent is not None and span not in parent.spans:
                parent.spans.append(span)
        return span

    def update_trace(self, trace_id: str, project_name: str | None = None, **kwargs: Any) -> None:
        trace = self.get_trace(trace_id)
        if trace is not None:
            trace.update(**kwargs)

    def update_span(
        self,
        id: str,
        trace_id: str | None = None,
        parent_span_id: str | None = None,
        project_name: str | None = None,
        **kwargs: Any,
    ) -> None:
        span = self.get_span(id)
        if span is not None:
            span.update(**kwargs)

    def _log_scores(self, scores: Any, entity: str) -> None:
        for score in scores or []:
            if not isinstance(score, Mapping):
                continue
            sid = str(score.get("id"))
            target: Any = self.get_trace(sid) if entity == "trace" else self.get_span(sid)
            entry = {
                "id": sid,
                "entity": entity,
                "name": score.get("name"),
                "value": float(score.get("value", 0.0)),
                "category_name": score.get("category_name"),
                "reason": score.get("reason"),
            }
            if target is not None:
                with target._lock:
                    target.feedback_scores.append(dict(entry))
            with self._lock:
                self._feedback.append(entry)

    def log_traces_feedback_scores(self, scores: Any, project_name: str | None = None) -> None:
        """Record feedback scores for traces."""
        self._log_scores(scores, "trace")

    def log_spans_feedback_scores(self, scores: Any, project_name: str | None = None) -> None:
        """Record feedback scores for spans."""
        self._log_scores(scores, "span")

    def flush(self, timeout: int | None = None) -> bool:
        with self._lock:
            self.flush_count += 1
        return True

    def end(self, timeout: int | None = None) -> None:
        self.flush()

    @property
    def traces(self) -> list[FallbackOpikTrace]:
        with self._lock:
            return list(self._traces)

    @property
    def spans(self) -> list[FallbackOpikSpan]:
        with self._lock:
            return list(self._spans)

    @property
    def feedback(self) -> list[dict[str, Any]]:
        with self._lock:
            return copy.deepcopy(self._feedback)

    def get_trace(self, trace_id: str | None) -> FallbackOpikTrace | None:
        with self._lock:
            for trace in self._traces:
                if trace.id == trace_id:
                    return trace
        return None

    def get_span(self, span_id: str | None) -> FallbackOpikSpan | None:
        with self._lock:
            for span in self._spans:
                if span.id == span_id:
                    return span
        return None

    def attachments(self) -> dict[str, dict[str, Any]]:
        """Return all attachments across traces and spans, keyed by '<id>/<file_name>'."""
        out: dict[str, dict[str, Any]] = {}
        with self._lock:
            for obs in [*self._traces, *self._spans]:
                for name, value in obs.attachments.items():
                    out[f"{obs.id}/{name}"] = copy.deepcopy(value)
        return out

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "project_name": self.project_name,
                "traces": [t.to_dict() for t in self._traces],
                "spans": [s.to_dict() for s in self._spans],
                "feedback": copy.deepcopy(self._feedback),
            }


def safe_call(obj: Any, method: str, /, *args: Any, **kwargs: Any) -> tuple[bool, Any]:
    """Call obj.method when it exists; return (called_ok, result)."""
    fn = getattr(obj, method, None)
    if not callable(fn):
        return False, None
    try:
        return True, fn(*args, **kwargs)
    except Exception:  # noqa: BLE001 - duck-typed target may fail in many ways
        return False, None


__all__ = [
    "OPIK_AVAILABLE",
    "FallbackOpikClient",
    "FallbackOpikSpan",
    "FallbackOpikTrace",
    "attachment_parts",
    "safe_call",
]
