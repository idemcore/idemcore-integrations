"""Duck-typed MLflow helpers and an in-memory fallback client for offline use."""

from __future__ import annotations

import contextvars
import copy
import importlib.util
import itertools
import threading
from collections.abc import Mapping
from typing import Any

try:  # pragma: no cover - depends on the environment
    MLFLOW_AVAILABLE = importlib.util.find_spec("mlflow") is not None
except (ImportError, ValueError):  # pragma: no cover
    MLFLOW_AVAILABLE = False

_ids = itertools.count(1)
_ids_lock = threading.Lock()


def _next_id(prefix: str) -> str:
    with _ids_lock:
        return f"{prefix}-{next(_ids)}"


class FallbackRun:
    """In-memory MLflow run recorded by FallbackMlflowClient."""

    def __init__(self, run_name: str | None = None, experiment_id: str | None = None) -> None:
        self.run_id = _next_id("run")
        self.run_name = run_name
        self.experiment_id = experiment_id or "0"
        self.status = "RUNNING"
        self.tags: dict[str, str] = {}
        self.metrics: list[dict[str, Any]] = []
        self.params: dict[str, str] = {}
        self.artifacts: dict[str, Any] = {}

    @property
    def info(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "run_name": self.run_name,
            "experiment_id": self.experiment_id,
            "status": self.status,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "info": self.info,
            "tags": copy.deepcopy(self.tags),
            "metrics": copy.deepcopy(self.metrics),
            "params": copy.deepcopy(self.params),
            "artifacts": copy.deepcopy(self.artifacts),
        }

    def __repr__(self) -> str:
        return f"FallbackRun(run_id={self.run_id!r}, status={self.status!r})"


class FallbackSpan:
    """In-memory MLflow trace span recorded by FallbackMlflowClient."""

    def __init__(
        self,
        name: str,
        *,
        parent: FallbackSpan | None = None,
        span_type: str | None = None,
        attributes: Mapping[str, Any] | None = None,
        inputs: Any = None,
    ) -> None:
        self.name = name
        self.span_id = _next_id("span")
        self.trace_id = parent.trace_id if parent is not None else _next_id("trace")
        self.parent_id = parent.span_id if parent is not None else None
        self.span_type = span_type
        self._lock = threading.Lock()
        self.attributes: dict[str, Any] = dict(attributes or {})
        self.inputs = copy.deepcopy(inputs)
        self.outputs: Any = None
        self.status = "UNSET"
        self.events: list[dict[str, Any]] = []

    def set_attribute(self, key: str, value: Any) -> None:
        with self._lock:
            self.attributes[str(key)] = copy.deepcopy(value)

    def set_attributes(self, attributes: Mapping[str, Any]) -> None:
        with self._lock:
            for key, value in dict(attributes).items():
                self.attributes[str(key)] = copy.deepcopy(value)

    def set_status(self, status: Any) -> None:
        with self._lock:
            self.status = str(getattr(status, "status_code", status))

    def set_inputs(self, inputs: Any) -> None:
        with self._lock:
            self.inputs = copy.deepcopy(inputs)

    def set_outputs(self, outputs: Any) -> None:
        with self._lock:
            self.outputs = copy.deepcopy(outputs)

    def add_event(self, event: Any) -> None:
        with self._lock:
            if isinstance(event, Mapping):
                self.events.append(dict(event))
            else:
                self.events.append(
                    {
                        "name": getattr(event, "name", str(event)),
                        "attributes": dict(getattr(event, "attributes", {}) or {}),
                    }
                )

    def end(
        self,
        outputs: Any = None,
        attributes: Mapping[str, Any] | None = None,
        status: Any = None,
    ) -> None:
        with self._lock:
            if outputs is not None:
                self.outputs = copy.deepcopy(outputs)
            if attributes:
                self.attributes.update(dict(attributes))
            if status is not None:
                self.status = str(getattr(status, "status_code", status))

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "name": self.name,
                "span_id": self.span_id,
                "trace_id": self.trace_id,
                "parent_id": self.parent_id,
                "span_type": self.span_type,
                "attributes": copy.deepcopy(self.attributes),
                "inputs": copy.deepcopy(self.inputs),
                "outputs": copy.deepcopy(self.outputs),
                "status": self.status,
                "events": copy.deepcopy(self.events),
            }

    def __repr__(self) -> str:
        return f"FallbackSpan(name={self.name!r}, span_id={self.span_id!r})"


class _RunContext:
    def __init__(self, client: FallbackMlflowClient, run: FallbackRun) -> None:
        self._client = client
        self.run = run

    def __enter__(self) -> FallbackRun:
        self._client._push_run(self.run)
        return self.run

    def __exit__(self, exc_type: object, exc: object, tb: object) -> bool:
        self.run.status = "FAILED" if exc_type is not None else "FINISHED"
        self._client._remove_run(self.run)
        return False


class _SpanContext:
    def __init__(self, client: FallbackMlflowClient, span: FallbackSpan) -> None:
        self._client = client
        self.span = span

    def __enter__(self) -> FallbackSpan:
        self._client._push_span(self.span)
        return self.span

    def __exit__(self, exc_type: object, exc: object, tb: object) -> bool:
        if exc_type is not None and self.span.status == "UNSET":
            self.span.set_status("ERROR")
        self.span.end()
        self._client._remove_span(self.span)
        return False


class FallbackMlflowClient:
    """Small in-memory stand-in for the mlflow module or an MlflowClient.

    Records runs, tags, metrics, artifacts, and trace spans in process memory so
    applications and tests can run without the mlflow package or network
    access. It implements the duck-typed subset used by this package:
    start_run(), active_run(), set_tag(), set_tags(), log_metric(),
    log_param(), log_dict(), log_text(), start_span(), and
    get_current_active_span().
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.runs: list[FallbackRun] = []
        self.spans: list[FallbackSpan] = []
        self._run_stack: contextvars.ContextVar[tuple[FallbackRun, ...]] = contextvars.ContextVar(
            f"idemcore_mlflow_runs_{id(self)}", default=()
        )
        self._span_stack: contextvars.ContextVar[tuple[FallbackSpan, ...]] = contextvars.ContextVar(
            f"idemcore_mlflow_spans_{id(self)}", default=()
        )
        # Tags, metrics, and artifacts recorded while no run is active.
        self.default_run = FallbackRun(run_name="default")

    # ------------------------------------------------------------------- runs
    def start_run(
        self,
        run_id: str | None = None,
        experiment_id: str | None = None,
        run_name: str | None = None,
        nested: bool = False,
        **kwargs: Any,
    ) -> _RunContext:
        """Start a run and return a context manager yielding a FallbackRun."""
        with self._lock:
            run = None
            if run_id is not None:
                run = next((r for r in self.runs if r.run_id == run_id), None)
            if run is None:
                run = FallbackRun(run_name=run_name, experiment_id=experiment_id)
                self.runs.append(run)
        return _RunContext(self, run)

    def _push_run(self, run: FallbackRun) -> None:
        self._run_stack.set((*self._run_stack.get(), run))

    def _remove_run(self, run: FallbackRun) -> None:
        self._run_stack.set(tuple(r for r in self._run_stack.get() if r is not run))

    def active_run(self) -> FallbackRun | None:
        """Return the innermost active run in this context, if any."""
        stack = self._run_stack.get()
        return stack[-1] if stack else None

    def end_run(self, status: str = "FINISHED") -> None:
        run = self.active_run()
        if run is not None:
            run.status = status
            self._remove_run(run)

    def _is_run_id(self, value: Any) -> bool:
        if not isinstance(value, str):
            return False
        if value.startswith("run-"):
            return True
        return any(r.run_id == value for r in [*self.runs, self.default_run])

    def _resolve_run(self, run_id: str | None) -> FallbackRun:
        if run_id is not None:
            with self._lock:
                for run in [*self.runs, self.default_run]:
                    if run.run_id == run_id:
                        return run
        active = self.active_run()
        return active if active is not None else self.default_run

    # -------------------------------------------------------------- tags etc.
    def set_tag(self, key: Any, value: Any = None, *args: Any, **kwargs: Any) -> None:
        """Set a tag (module style set_tag(key, value) or client style with run id)."""
        run_id = kwargs.get("run_id")
        if self._is_run_id(key):
            run_id, key, value = key, value, (args[0] if args else kwargs.get("value"))
        run = self._resolve_run(run_id)
        with self._lock:
            run.tags[str(key)] = "" if value is None else str(value)

    def set_tags(self, tags: Any, *args: Any, **kwargs: Any) -> None:
        """Set several tags (module style set_tags(tags) or client style with run id)."""
        run_id = kwargs.get("run_id")
        if isinstance(tags, str):
            run_id = tags
            tags = args[0] if args else kwargs.get("tags")
        run = self._resolve_run(run_id)
        with self._lock:
            for key, value in dict(tags or {}).items():
                run.tags[str(key)] = "" if value is None else str(value)

    def log_param(self, key: str, value: Any, **kwargs: Any) -> None:
        run = self._resolve_run(kwargs.get("run_id"))
        with self._lock:
            run.params[str(key)] = str(value)

    def log_metric(self, key: Any, value: Any = None, *args: Any, **kwargs: Any) -> None:
        """Log a metric (module style log_metric(key, value) or client style with run id)."""
        run_id = kwargs.get("run_id")
        step = kwargs.get("step")
        if self._is_run_id(key):
            run_id, key, value = key, value, (args[0] if args else kwargs.get("value"))
        run = self._resolve_run(run_id)
        with self._lock:
            run.metrics.append(
                {
                    "key": str(key),
                    "value": float(value) if value is not None else 0.0,
                    "step": step,
                }
            )

    def _store_artifact(
        self, first: Any, second: Any, rest: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> None:
        if self._is_run_id(first):  # MlflowClient style: (run_id, path, content)
            run_id, path, content = first, second, (rest[0] if rest else None)
        else:  # module style: (content, path)
            run_id, path, content = kwargs.get("run_id"), second, first
        run = self._resolve_run(run_id)
        with self._lock:
            run.artifacts[str(path)] = copy.deepcopy(content)

    def log_dict(
        self, dictionary: Any, artifact_file: Any = None, *args: Any, **kwargs: Any
    ) -> None:
        """Log a dictionary as a JSON artifact (module or MlflowClient signature)."""
        self._store_artifact(dictionary, artifact_file, args, kwargs)

    def log_text(self, text: Any, artifact_file: Any = None, *args: Any, **kwargs: Any) -> None:
        """Log text as an artifact (module or MlflowClient signature)."""
        self._store_artifact(text, artifact_file, args, kwargs)

    # ------------------------------------------------------------------ spans
    def start_span(
        self,
        name: str = "span",
        span_type: str | None = None,
        attributes: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> _SpanContext:
        """Start a span and return a context manager yielding a FallbackSpan."""
        span = FallbackSpan(
            name,
            parent=self.get_current_active_span(),
            span_type=span_type,
            attributes=attributes,
            inputs=kwargs.get("inputs"),
        )
        with self._lock:
            self.spans.append(span)
        return _SpanContext(self, span)

    def _push_span(self, span: FallbackSpan) -> None:
        self._span_stack.set((*self._span_stack.get(), span))

    def _remove_span(self, span: FallbackSpan) -> None:
        self._span_stack.set(tuple(s for s in self._span_stack.get() if s is not span))

    def get_current_active_span(self) -> FallbackSpan | None:
        stack = self._span_stack.get()
        return stack[-1] if stack else None

    # ----------------------------------------------------------------- access
    @property
    def current_run(self) -> FallbackRun:
        return self._resolve_run(None)

    @property
    def tags(self) -> dict[str, str]:
        """Tags of the active run, or of the default run when none is active."""
        return self.current_run.tags

    @property
    def metrics(self) -> list[dict[str, Any]]:
        return self.current_run.metrics

    @property
    def artifacts(self) -> dict[str, Any]:
        return self.current_run.artifacts

    def clear(self) -> None:
        """Drop all recorded runs and spans."""
        with self._lock:
            self.runs.clear()
            self.spans.clear()
            self.default_run = FallbackRun(run_name="default")


def safe_call(obj: Any, method: str, /, *args: Any, **kwargs: Any) -> Any:
    """Call obj.method when it exists and is callable; return None otherwise.

    Exceptions raised by the duck-typed target are swallowed so that tracking
    failures never break the chat call itself.
    """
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
    """Try obj.method with each (args, kwargs) variant; True on first success."""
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
    "MLFLOW_AVAILABLE",
    "FallbackMlflowClient",
    "FallbackRun",
    "FallbackSpan",
    "safe_call",
    "try_call",
]
