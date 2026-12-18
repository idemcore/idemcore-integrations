"""Duck-typed LangSmith helpers and an in-memory fallback client for offline use."""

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
    LANGSMITH_AVAILABLE = importlib.util.find_spec("langsmith") is not None
except (ImportError, ValueError):  # pragma: no cover
    LANGSMITH_AVAILABLE = False

_ids = itertools.count(1)
_ids_lock = threading.Lock()


def _next_id(prefix: str) -> str:
    with _ids_lock:
        return f"{prefix}-{next(_ids)}"


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat()


def _plain(value: Any) -> Any:
    """Deep-copy a recorded value, converting attachment tuples and bytes to plain data."""
    if isinstance(value, (bytes, bytearray)):
        return bytes(value).decode("utf-8", errors="replace")
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        if (
            len(value) == 2
            and isinstance(value[0], str)
            and isinstance(value[1], (bytes, bytearray, str))
            and "/" in value[0]
        ):
            return {"content_type": value[0], "data": _plain(value[1])}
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


def _copyable(value: Any) -> bool:
    try:
        copy.deepcopy(value)
    except Exception:  # noqa: BLE001
        return False
    return True


def _merge_extra(run: dict[str, Any], extra: Any) -> None:
    if not isinstance(extra, Mapping):
        return
    current = run.get("extra")
    if not isinstance(current, dict):
        current = {}
        run["extra"] = current
    for key, value in extra.items():
        if key == "metadata" and isinstance(value, Mapping):
            meta = current.get("metadata")
            if not isinstance(meta, dict):
                meta = {}
                current["metadata"] = meta
            meta.update(_plain(value))
        else:
            current[str(key)] = _plain(value)


def _merge_attachments(run: dict[str, Any], attachments: Any) -> None:
    if not attachments:
        return
    current = run.setdefault("attachments", {})
    if isinstance(attachments, Mapping):
        for name, value in attachments.items():
            current[str(name)] = _plain(value)
    elif isinstance(attachments, (list, tuple)):
        for item in attachments:
            if isinstance(item, (list, tuple)) and item:
                current[str(item[0])] = _plain(item[1] if len(item) > 1 else None)


class FallbackLangsmithClient:
    """In-memory replacement for `langsmith.Client`.

    Supports `create_run`, `update_run`, `create_feedback`, and `flush`, plus
    inspection helpers (`runs`, `feedback`, `attachments`, `get_run`,
    `run_metadata`) so unit tests run fully offline.
    """

    def __init__(self, project_name: str | None = None) -> None:
        self.project_name = project_name
        self._lock = threading.RLock()
        self._runs: dict[str, dict[str, Any]] = {}
        self._feedback: list[dict[str, Any]] = []
        self.flush_count = 0

    # ------------------------------------------------------------ runs
    def create_run(
        self,
        name: str,
        inputs: Mapping[str, Any] | None,
        run_type: str = "chain",
        *,
        project_name: str | None = None,
        id: Any = None,
        extra: Mapping[str, Any] | None = None,
        outputs: Mapping[str, Any] | None = None,
        attachments: Any = None,
        **kwargs: Any,
    ) -> str:
        run_id = str(id) if id is not None else str(uuid.uuid4())
        run: dict[str, Any] = {
            "id": run_id,
            "name": name,
            "run_type": run_type,
            "project_name": project_name or self.project_name,
            "inputs": _plain(dict(inputs)) if isinstance(inputs, Mapping) else {},
            "outputs": _plain(dict(outputs)) if isinstance(outputs, Mapping) else None,
            "extra": {},
            "attachments": {},
            "start_time": kwargs.get("start_time") and str(kwargs.get("start_time")) or _now(),
            "end_time": str(kwargs["end_time"]) if kwargs.get("end_time") else None,
        }
        _merge_extra(run, extra)
        _merge_attachments(run, attachments)
        with self._lock:
            self._runs[run_id] = run
        return run_id

    def update_run(
        self,
        run_id: Any,
        *,
        outputs: Mapping[str, Any] | None = None,
        extra: Mapping[str, Any] | None = None,
        attachments: Any = None,
        end_time: Any = None,
        error: str | None = None,
        inputs: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        key = str(run_id)
        with self._lock:
            run = self._runs.get(key)
            if run is None:
                run = {
                    "id": key,
                    "name": kwargs.get("name"),
                    "run_type": kwargs.get("run_type"),
                    "project_name": self.project_name,
                    "inputs": {},
                    "outputs": None,
                    "extra": {},
                    "attachments": {},
                    "start_time": _now(),
                    "end_time": None,
                }
                self._runs[key] = run
            if outputs is not None:
                current = run.get("outputs")
                if isinstance(current, dict) and isinstance(outputs, Mapping):
                    current.update(_plain(dict(outputs)))
                else:
                    run["outputs"] = _plain(dict(outputs)) if isinstance(outputs, Mapping) else None
            if inputs is not None and isinstance(inputs, Mapping):
                run["inputs"] = _plain(dict(inputs))
            if error is not None:
                run["error"] = str(error)
            _merge_extra(run, extra)
            _merge_attachments(run, attachments)
            run["end_time"] = str(end_time) if end_time is not None else _now()

    # -------------------------------------------------------- feedback
    def create_feedback(
        self,
        run_id: Any = None,
        key: str = "unnamed",
        *,
        score: float | bool | None = None,
        value: Any = None,
        comment: str | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        item = {
            "id": _next_id("feedback"),
            "run_id": str(run_id) if run_id is not None else None,
            "key": key,
            "score": score,
            "value": _plain(value),
            "comment": comment,
        }
        with self._lock:
            self._feedback.append(item)
        return copy.deepcopy(item)

    def flush(self) -> None:
        """Count a flush (nothing leaves memory)."""
        with self._lock:
            self.flush_count += 1

    # ------------------------------------------------------ inspection
    @property
    def runs(self) -> list[dict[str, Any]]:
        with self._lock:
            return [copy.deepcopy(r) for r in self._runs.values()]

    @property
    def feedback(self) -> list[dict[str, Any]]:
        with self._lock:
            return copy.deepcopy(self._feedback)

    def get_run(self, run_id: Any) -> dict[str, Any] | None:
        with self._lock:
            run = self._runs.get(str(run_id))
            return copy.deepcopy(run) if run is not None else None

    def run_metadata(self, run_id: Any) -> dict[str, Any]:
        run = self.get_run(run_id)
        if not run:
            return {}
        extra = run.get("extra")
        meta = extra.get("metadata") if isinstance(extra, Mapping) else None
        return dict(meta) if isinstance(meta, Mapping) else {}

    def attachments(self, run_id: Any = None) -> dict[str, Any]:
        """Return attachments of one run, or a mapping run_id -> attachments for all runs."""
        with self._lock:
            if run_id is not None:
                run = self._runs.get(str(run_id))
                return copy.deepcopy(run.get("attachments", {})) if run else {}
            return {
                rid: copy.deepcopy(run.get("attachments", {}))
                for rid, run in self._runs.items()
                if run.get("attachments")
            }

    def feedback_for(self, run_id: Any) -> list[dict[str, Any]]:
        key = str(run_id)
        return [f for f in self.feedback if f.get("run_id") == key]

    def clear(self) -> None:
        with self._lock:
            self._runs.clear()
            self._feedback.clear()
            self.flush_count = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "project_name": self.project_name,
            "runs": self.runs,
            "feedback": self.feedback,
        }

    def __repr__(self) -> str:
        return (
            f"FallbackLangsmithClient(project_name={self.project_name!r}, runs={len(self._runs)})"
        )


class FallbackRunTree:
    """In-memory replacement for `langsmith.RunTree` (add_metadata, end, attachments)."""

    def __init__(
        self,
        name: str = "idemcore.chat",
        *,
        run_type: str = "llm",
        inputs: Mapping[str, Any] | None = None,
        id: Any = None,
    ) -> None:
        self.id = str(id) if id is not None else str(uuid.uuid4())
        self.name = name
        self.run_type = run_type
        self.inputs: dict[str, Any] = dict(inputs) if isinstance(inputs, Mapping) else {}
        self.outputs: dict[str, Any] | None = None
        self.extra: dict[str, Any] = {}
        self.attachments: dict[str, Any] = {}
        self.feedback: list[dict[str, Any]] = []
        self.end_time: str | None = None
        self.error: str | None = None
        self.patched = 0
        self.posted = 0

    @property
    def metadata(self) -> dict[str, Any]:
        meta = self.extra.get("metadata")
        return meta if isinstance(meta, dict) else {}

    def add_metadata(self, metadata: Mapping[str, Any]) -> None:
        meta = self.extra.setdefault("metadata", {})
        meta.update(dict(metadata))

    def end(
        self,
        *,
        outputs: Mapping[str, Any] | None = None,
        error: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        self.end_time = _now()
        if outputs is not None:
            if self.outputs is None:
                self.outputs = dict(outputs)
            else:
                self.outputs.update(dict(outputs))
        if error is not None:
            self.error = error
        if metadata is not None:
            self.add_metadata(metadata)

    def post(self, *args: Any, **kwargs: Any) -> None:
        self.posted += 1

    def patch(self, *args: Any, **kwargs: Any) -> None:
        self.patched += 1

    def create_feedback(self, key: str, *, score: Any = None, comment: str | None = None) -> None:
        self.feedback.append({"run_id": self.id, "key": key, "score": score, "comment": comment})

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "run_type": self.run_type,
            "inputs": _plain(self.inputs),
            "outputs": _plain(self.outputs),
            "extra": _plain(self.extra),
            "attachments": _plain(self.attachments),
            "feedback": copy.deepcopy(self.feedback),
            "end_time": self.end_time,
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
    "LANGSMITH_AVAILABLE",
    "FallbackLangsmithClient",
    "FallbackRunTree",
    "safe_call",
]
