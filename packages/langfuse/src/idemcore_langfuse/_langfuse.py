"""Duck-typed Langfuse helpers and an in-memory fallback client for offline use."""

from __future__ import annotations

import copy
import importlib.util
import itertools
import threading
from collections.abc import Mapping
from typing import Any

try:  # pragma: no cover - depends on the environment
    LANGFUSE_AVAILABLE = importlib.util.find_spec("langfuse") is not None
except (ImportError, ValueError):  # pragma: no cover
    LANGFUSE_AVAILABLE = False

_ids = itertools.count(1)
_ids_lock = threading.Lock()


def _next_id(prefix: str) -> str:
    with _ids_lock:
        return f"{prefix}-{next(_ids)}"


class FallbackObservation:
    """In-memory trace, generation, or span recorded by FallbackLangfuseClient."""

    def __init__(
        self,
        kind: str,
        client: FallbackLangfuseClient,
        *,
        trace_id: str | None = None,
        parent: FallbackObservation | None = None,
        **fields: Any,
    ) -> None:
        self.kind = kind
        self.id = str(fields.pop("id", None) or _next_id(kind))
        self.trace_id = trace_id or (self.id if kind == "trace" else None)
        self.parent = parent
        self._client = client
        self._lock = threading.Lock()
        self.fields: dict[str, Any] = {k: copy.deepcopy(v) for k, v in fields.items()}
        self.metadata: dict[str, Any] = {}
        initial = self.fields.pop("metadata", None)
        if isinstance(initial, Mapping):
            self.metadata.update(copy.deepcopy(dict(initial)))
        self.scores: list[dict[str, Any]] = []
        self.children: list[FallbackObservation] = []
        self.ended = False

    # ------------------------------------------------------------- children
    def _child(self, kind: str, **kwargs: Any) -> FallbackObservation:
        child = FallbackObservation(
            kind, self._client, trace_id=self.trace_id, parent=self, **kwargs
        )
        with self._lock:
            self.children.append(child)
        self._client._register(child)
        return child

    def generation(self, **kwargs: Any) -> FallbackObservation:
        """Create a child generation."""
        return self._child("generation", **kwargs)

    def span(self, **kwargs: Any) -> FallbackObservation:
        """Create a child span."""
        return self._child("span", **kwargs)

    # -------------------------------------------------------------- updates
    def update(self, **kwargs: Any) -> FallbackObservation:
        """Merge fields; ``metadata`` is merged key by key."""
        with self._lock:
            metadata = kwargs.pop("metadata", None)
            if isinstance(metadata, Mapping):
                self.metadata.update(copy.deepcopy(dict(metadata)))
            for key, value in kwargs.items():
                self.fields[key] = copy.deepcopy(value)
        return self

    def end(self, **kwargs: Any) -> FallbackObservation:
        """Update fields and mark the observation as ended."""
        if kwargs:
            self.update(**kwargs)
        with self._lock:
            self.ended = True
        return self

    def score(
        self,
        *,
        name: str,
        value: float,
        comment: str | None = None,
        data_type: str | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Attach a score to this observation."""
        entry: dict[str, Any] = {
            "id": _next_id("score"),
            "name": name,
            "value": value,
            "comment": comment,
            "data_type": data_type,
            "trace_id": self.trace_id,
            "observation_id": None if self.kind == "trace" else self.id,
        }
        entry.update(kwargs)
        with self._lock:
            self.scores.append(entry)
        self._client._register_score(entry)
        return entry

    def to_dict(self) -> dict[str, Any]:
        """Return a plain snapshot of this observation."""
        with self._lock:
            return {
                "id": self.id,
                "kind": self.kind,
                "trace_id": self.trace_id,
                "ended": self.ended,
                "metadata": copy.deepcopy(self.metadata),
                "scores": copy.deepcopy(self.scores),
                **copy.deepcopy(self.fields),
            }

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        fields = self.__dict__.get("fields", {})
        if name in fields:
            return fields[name]
        raise AttributeError(name)

    def __repr__(self) -> str:
        return f"FallbackObservation(kind={self.kind!r}, id={self.id!r})"


class FallbackLangfuseClient:
    """Small in-memory stand-in for a Langfuse client.

    Records traces, generations, spans, and scores in process memory so
    applications and tests can run without the ``langfuse`` package or network
    access. It implements the duck-typed subset used by this package:
    ``trace()``, ``generation()``, ``score()``, ``flush()``.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.traces: list[FallbackObservation] = []
        self.generations: list[FallbackObservation] = []
        self.spans: list[FallbackObservation] = []
        self.scores: list[dict[str, Any]] = []
        self.flush_count = 0

    def _register(self, observation: FallbackObservation) -> None:
        with self._lock:
            if observation.kind == "trace":
                self.traces.append(observation)
            elif observation.kind == "generation":
                self.generations.append(observation)
            else:
                self.spans.append(observation)

    def _register_score(self, entry: dict[str, Any]) -> None:
        with self._lock:
            self.scores.append(entry)

    def trace(self, **kwargs: Any) -> FallbackObservation:
        """Create a trace."""
        trace = FallbackObservation("trace", self, **kwargs)
        self._register(trace)
        return trace

    def generation(self, **kwargs: Any) -> FallbackObservation:
        """Create a top-level generation."""
        gen = FallbackObservation("generation", self, **kwargs)
        gen.trace_id = gen.trace_id or _next_id("trace")
        self._register(gen)
        return gen

    def score(
        self,
        *,
        name: str,
        value: float,
        trace_id: str | None = None,
        observation_id: str | None = None,
        comment: str | None = None,
        data_type: str | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Record a score at client level."""
        entry: dict[str, Any] = {
            "id": _next_id("score"),
            "name": name,
            "value": value,
            "comment": comment,
            "data_type": data_type,
            "trace_id": trace_id,
            "observation_id": observation_id,
        }
        entry.update(kwargs)
        self._register_score(entry)
        return entry

    def flush(self) -> None:
        """No-op flush that counts calls."""
        with self._lock:
            self.flush_count += 1

    def shutdown(self) -> None:
        """Flush and finish (no-op for the in-memory client)."""
        self.flush()

    def clear(self) -> None:
        """Drop all recorded traces, generations, spans, and scores."""
        with self._lock:
            self.traces.clear()
            self.generations.clear()
            self.spans.clear()
            self.scores.clear()


def safe_call(obj: Any, method: str, /, *args: Any, **kwargs: Any) -> Any:
    """Call ``obj.method`` when it exists and is callable; return None otherwise.

    ``TypeError`` from a duck-typed object with a different signature is retried
    with progressively fewer keyword arguments so older clients keep working.
    """
    fn = getattr(obj, method, None)
    if not callable(fn):
        return None
    try:
        return fn(*args, **kwargs)
    except TypeError:
        pass
    for drop in ("data_type", "comment", "model_parameters", "usage", "metadata", "level"):
        if drop in kwargs:
            kwargs = {k: v for k, v in kwargs.items() if k != drop}
            try:
                return fn(*args, **kwargs)
            except TypeError:
                continue
    return None


def observation_ids(observation: Any) -> tuple[str | None, str | None]:
    """Return ``(trace_id, observation_id)`` for a duck-typed Langfuse object."""
    if observation is None:
        return None, None
    obs_id = getattr(observation, "id", None)
    trace_id = getattr(observation, "trace_id", None)
    if trace_id is None and getattr(observation, "kind", None) == "trace":
        trace_id = obs_id
    return (
        str(trace_id) if trace_id is not None else None,
        str(obs_id) if obs_id is not None else None,
    )


__all__ = [
    "LANGFUSE_AVAILABLE",
    "FallbackLangfuseClient",
    "FallbackObservation",
    "observation_ids",
    "safe_call",
]
