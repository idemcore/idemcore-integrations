"""Duck-typed Datadog LLM Observability adapters for idemcore-datadog.

The package never imports ``ddtrace``. Targets are duck-typed:

- Datadog ``ddtrace.llmobs.LLMObs`` style objects exposing ``llm(...)`` (a
  context manager), ``annotate(...)``, and optionally
  ``submit_evaluation(...)`` / ``export_span(...)``.
- Plain ``ddtrace``-style spans exposing ``set_tag`` / ``set_tags``.
- The in-memory :class:`FallbackDatadogLLMObs` and :class:`NoOpDatadogLLMObs`.
"""

from __future__ import annotations

import copy
import threading
import uuid
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any

MODEL_PROVIDER = "idemcore"


class FallbackLLMSpan:
    """In-memory span that records tags like a plain ddtrace span."""

    def __init__(
        self,
        name: str = "idemcore.chat",
        *,
        model_name: str | None = None,
        model_provider: str = MODEL_PROVIDER,
        ml_app: str | None = None,
    ) -> None:
        self.name = name
        self.model_name = model_name
        self.model_provider = model_provider
        self.ml_app = ml_app
        self.span_id = uuid.uuid4().hex[:16]
        self.trace_id = uuid.uuid4().hex
        self.tags: dict[str, Any] = {}
        self.input_data: Any = None
        self.output_data: Any = None
        self.metadata: dict[str, Any] = {}
        self.metrics: dict[str, Any] = {}
        self.evaluations: list[dict[str, Any]] = []
        self.error: str | None = None
        self.finished = False

    def set_tag(self, key: str, value: Any = None) -> None:
        self.tags[str(key)] = value

    def set_tags(self, tags: Mapping[str, Any]) -> None:
        for key, value in dict(tags).items():
            self.set_tag(key, value)

    def get_tag(self, key: str) -> Any:
        return self.tags.get(str(key))

    def set_exc_info(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.error = getattr(exc_type, "__name__", str(exc_type))

    def finish(self) -> None:
        self.finished = True

    def to_dict(self) -> dict[str, Any]:
        return copy.deepcopy(
            {
                "name": self.name,
                "model_name": self.model_name,
                "model_provider": self.model_provider,
                "ml_app": self.ml_app,
                "span_id": self.span_id,
                "trace_id": self.trace_id,
                "tags": self.tags,
                "input_data": self.input_data,
                "output_data": self.output_data,
                "metadata": self.metadata,
                "metrics": self.metrics,
                "evaluations": self.evaluations,
                "error": self.error,
                "finished": self.finished,
            }
        )

    def __repr__(self) -> str:
        return f"FallbackLLMSpan(name={self.name!r}, model_name={self.model_name!r})"


class FallbackDatadogLLMObs:
    """In-memory, thread-safe stand-in for ``ddtrace.llmobs.LLMObs``."""

    def __init__(self, ml_app: str | None = None) -> None:
        self.ml_app = ml_app
        self.spans: list[FallbackLLMSpan] = []
        self.evaluations: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    @contextmanager
    def llm(
        self,
        model_name: str | None = None,
        name: str = "idemcore.chat",
        model_provider: str | None = MODEL_PROVIDER,
        session_id: str | None = None,
        ml_app: str | None = None,
        **_: Any,
    ) -> Iterator[FallbackLLMSpan]:
        span = FallbackLLMSpan(
            name,
            model_name=model_name,
            model_provider=model_provider or MODEL_PROVIDER,
            ml_app=ml_app if ml_app is not None else self.ml_app,
        )
        with self._lock:
            self.spans.append(span)
        try:
            yield span
        except BaseException as exc:
            span.error = type(exc).__name__
            raise
        finally:
            span.finish()

    def annotate(
        self,
        span: Any = None,
        prompt: Any = None,
        response: Any = None,
        input_data: Any = None,
        output_data: Any = None,
        metadata: Mapping[str, Any] | None = None,
        metrics: Mapping[str, Any] | None = None,
        tags: Mapping[str, Any] | None = None,
        **_: Any,
    ) -> None:
        target = span if isinstance(span, FallbackLLMSpan) else self._last_span()
        if target is None:
            return
        if input_data is not None:
            target.input_data = copy.deepcopy(input_data)
        if output_data is not None:
            target.output_data = copy.deepcopy(output_data)
        if metadata:
            target.metadata.update(copy.deepcopy(dict(metadata)))
        if metrics:
            target.metrics.update(dict(metrics))
        if tags:
            target.set_tags(tags)

    def submit_evaluation(
        self,
        span: Any = None,
        span_context: Any = None,
        ml_app: str | None = None,
        timestamp_ms: int | None = None,
        metric_type: str = "score",
        label: str = "",
        value: Any = None,
        tags: Mapping[str, Any] | None = None,
        **_: Any,
    ) -> None:
        target = span if isinstance(span, FallbackLLMSpan) else self._last_span()
        record = {
            "label": label,
            "metric_type": metric_type,
            "value": value,
            "tags": dict(tags) if tags else {},
            "span_id": getattr(target, "span_id", None),
        }
        with self._lock:
            self.evaluations.append(copy.deepcopy(record))
        if isinstance(target, FallbackLLMSpan):
            target.evaluations.append(copy.deepcopy(record))

    def export_span(self, span: Any = None) -> dict[str, str] | None:
        target = span if span is not None else self._last_span()
        if target is None:
            return None
        span_id = getattr(target, "span_id", None)
        trace_id = getattr(target, "trace_id", None)
        if span_id is None:
            return None
        return {"span_id": str(span_id), "trace_id": str(trace_id or "")}

    def _last_span(self) -> FallbackLLMSpan | None:
        with self._lock:
            return self.spans[-1] if self.spans else None

    @property
    def last_span(self) -> FallbackLLMSpan | None:
        return self._last_span()

    def clear(self) -> None:
        with self._lock:
            self.spans.clear()
            self.evaluations.clear()

    def __repr__(self) -> str:
        return f"FallbackDatadogLLMObs(spans={len(self.spans)})"


class _NoOpContext:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *exc: object) -> bool:
        return False


class NoOpDatadogLLMObs:
    """Disabled LLM Observability target: records and emits nothing."""

    enabled = False

    def llm(self, *args: Any, **kwargs: Any) -> _NoOpContext:
        return _NoOpContext()

    def annotate(self, *args: Any, **kwargs: Any) -> None:
        return None

    def submit_evaluation(self, *args: Any, **kwargs: Any) -> None:
        return None

    def export_span(self, *args: Any, **kwargs: Any) -> None:
        return None

    def __repr__(self) -> str:
        return "NoOpDatadogLLMObs()"


__all__ = [
    "MODEL_PROVIDER",
    "FallbackDatadogLLMObs",
    "FallbackLLMSpan",
    "NoOpDatadogLLMObs",
]
