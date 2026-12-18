"""Duck-typed Weights & Biases helpers and an in-memory fallback client for offline use."""

from __future__ import annotations

import copy
import importlib.util
import io
import itertools
import json
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

try:  # pragma: no cover - depends on the environment
    WANDB_AVAILABLE = importlib.util.find_spec("wandb") is not None
except (ImportError, ValueError):  # pragma: no cover
    WANDB_AVAILABLE = False

_ids = itertools.count(1)
_ids_lock = threading.Lock()


def _next_id(prefix: str) -> str:
    with _ids_lock:
        return f"{prefix}-{next(_ids)}"


class _InMemoryArtifactFile(io.StringIO):
    """Writable file handle that saves text into a FallbackArtifact on close."""

    def __init__(self, artifact: FallbackArtifact, name: str) -> None:
        super().__init__()
        self._artifact = artifact
        self._name = name

    def close(self) -> None:
        if not self.closed:
            self._artifact._store_text(self._name, self.getvalue())
        super().close()

    def __exit__(self, *exc: object) -> None:
        self.close()


class FallbackArtifact:
    """In-memory replacement for wandb.Artifact."""

    def __init__(
        self,
        name: str,
        type: str = "dataset",
        description: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        self.name = name
        self.type = type
        self.description = description
        self.metadata: dict[str, Any] = dict(metadata or {})
        self.files: dict[str, Any] = {}
        self.aliases: list[str] = []

    def _store_text(self, name: str, text: str) -> None:
        try:
            self.files[name] = json.loads(text)
        except json.JSONDecodeError:
            self.files[name] = text

    def new_file(self, name: str, mode: str = "w", encoding: str | None = "utf-8") -> Any:
        """Open an in-memory file inside the artifact."""
        del mode, encoding
        return _InMemoryArtifactFile(self, name)

    def add_file(self, local_path: str | Path, name: str | None = None) -> None:
        """Read a local file into the in-memory artifact."""
        path = Path(local_path)
        target_name = name or path.name
        text = path.read_text(encoding="utf-8")
        self._store_text(target_name, text)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "type": self.type,
            "description": self.description,
            "metadata": copy.deepcopy(self.metadata),
            "files": copy.deepcopy(self.files),
            "aliases": list(self.aliases),
        }

    def __repr__(self) -> str:
        return f"FallbackArtifact(name={self.name!r}, type={self.type!r})"


class FallbackTable:
    """In-memory replacement for wandb.Table."""

    def __init__(
        self,
        columns: Sequence[str] | None = None,
        data: Sequence[Sequence[Any]] | None = None,
    ) -> None:
        self.columns: list[str] = list(columns or [])
        self.data: list[list[Any]] = [list(row) for row in (data or [])]

    def add_data(self, *args: Any) -> None:
        """Append a row to the table."""
        self.data.append(list(args))

    def to_dict(self) -> dict[str, Any]:
        return {
            "columns": list(self.columns),
            "data": copy.deepcopy(self.data),
        }

    def __repr__(self) -> str:
        return f"FallbackTable(columns={self.columns!r}, rows={len(self.data)})"


class FallbackConfig(dict[str, Any]):
    """In-memory replacement for wandb.Run.config."""

    def update(self, other: Any = (), /, allow_val_change: bool = True, **kwargs: Any) -> None:
        del allow_val_change
        if isinstance(other, Mapping):
            super().update(other)
        elif other:
            super().update(dict(other))
        if kwargs:
            super().update(kwargs)


class FallbackSummary(dict[str, Any]):
    """In-memory replacement for wandb.Run.summary."""

    def update(self, other: Any = (), /, **kwargs: Any) -> None:
        if isinstance(other, Mapping):
            super().update(other)
        elif other:
            super().update(dict(other))
        if kwargs:
            super().update(kwargs)


class FallbackRun:
    """In-memory replacement for wandb.Run."""

    def __init__(
        self,
        *,
        project: str | None = None,
        name: str | None = None,
        entity: str | None = None,
        config: Mapping[str, Any] | None = None,
    ) -> None:
        self.id = _next_id("run")
        self.name = name or self.id
        self.project = project or "idemcore"
        self.entity = entity
        self.config = FallbackConfig(dict(config or {}))
        self.summary = FallbackSummary()
        self.logs: list[dict[str, Any]] = []
        self.artifacts: list[FallbackArtifact] = []
        self.artifact_files: dict[str, Any] = {}
        self.tables: dict[str, FallbackTable] = {}
        self.finished = False
        self._lock = threading.Lock()

    def log(
        self,
        data: Mapping[str, Any],
        step: int | None = None,
        commit: bool | None = None,
    ) -> None:
        """Record metrics, metadata, and tables for a step."""
        with self._lock:
            entry_data: dict[str, Any] = {}
            for key, value in data.items():
                if isinstance(value, FallbackTable):
                    self.tables[key] = value
                    entry_data[key] = value.to_dict()
                else:
                    entry_data[key] = copy.deepcopy(value)
                    if isinstance(value, (int, float, bool, str)):
                        self.summary[key] = value
            self.logs.append({"data": entry_data, "step": step, "commit": commit})

    def log_artifact(
        self,
        artifact_or_path: Any,
        name: str | None = None,
        type: str | None = None,
        aliases: Sequence[str] | None = None,
    ) -> FallbackArtifact:
        """Record an artifact on this run."""
        if isinstance(artifact_or_path, FallbackArtifact):
            art = artifact_or_path
        elif isinstance(artifact_or_path, (str, Path)):
            art = FallbackArtifact(name=name or Path(artifact_or_path).stem, type=type or "file")
            art.add_file(artifact_or_path)
        else:
            art = FallbackArtifact(
                name=getattr(artifact_or_path, "name", name or _next_id("artifact")),
                type=getattr(artifact_or_path, "type", type or "artifact"),
                metadata=getattr(artifact_or_path, "metadata", None),
            )
        if aliases:
            art.aliases = list(aliases)
        with self._lock:
            self.artifacts.append(art)
            for path, content in art.files.items():
                self.artifact_files[path] = copy.deepcopy(content)
        return art

    def finish(self) -> None:
        """Mark the run finished."""
        self.finished = True

    def __enter__(self) -> FallbackRun:  # noqa: PYI034
        return self

    def __exit__(self, *exc: object) -> None:
        self.finish()

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "project": self.project,
            "entity": self.entity,
            "finished": self.finished,
            "config": copy.deepcopy(dict(self.config)),
            "summary": copy.deepcopy(dict(self.summary)),
            "logs": copy.deepcopy(self.logs),
            "tables": {k: v.to_dict() for k, v in self.tables.items()},
            "artifacts": [a.to_dict() for a in self.artifacts],
        }

    def __repr__(self) -> str:
        return f"FallbackRun(id={self.id!r}, project={self.project!r}, finished={self.finished!r})"


class FallbackWandbClient:
    """In-memory duck-typed Weights & Biases client for offline testing and inspection."""

    Artifact = FallbackArtifact
    Table = FallbackTable

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.runs: list[FallbackRun] = []
        self._active_run: FallbackRun | None = None
        self.default_run = FallbackRun(name="default")

    def init(
        self,
        *,
        project: str | None = None,
        name: str | None = None,
        entity: str | None = None,
        config: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> FallbackRun:
        """Start a new active in-memory run."""
        del kwargs
        run = FallbackRun(project=project, name=name, entity=entity, config=config)
        with self._lock:
            self.runs.append(run)
            self._active_run = run
        return run

    @property
    def run(self) -> FallbackRun | None:
        """Return the active run, if one has been initialized and not finished."""
        with self._lock:
            if self._active_run is not None and not self._active_run.finished:
                return self._active_run
            return None

    @property
    def current_run(self) -> FallbackRun:
        """Return the active run, or the default run when init() was not called."""
        active = self.run
        return active if active is not None else self.default_run

    @property
    def config(self) -> FallbackConfig:
        return self.current_run.config

    @property
    def summary(self) -> FallbackSummary:
        return self.current_run.summary

    @property
    def logs(self) -> list[dict[str, Any]]:
        return self.current_run.logs

    @property
    def artifacts(self) -> list[FallbackArtifact]:
        return self.current_run.artifacts

    @property
    def artifact_files(self) -> dict[str, Any]:
        return self.current_run.artifact_files

    @property
    def tables(self) -> dict[str, FallbackTable]:
        return self.current_run.tables

    def log(
        self,
        data: Mapping[str, Any],
        step: int | None = None,
        commit: bool | None = None,
    ) -> None:
        """Log metrics, metadata, or tables to the current run."""
        self.current_run.log(data, step=step, commit=commit)

    def log_artifact(
        self,
        artifact_or_path: Any,
        name: str | None = None,
        type: str | None = None,
        aliases: Sequence[str] | None = None,
    ) -> FallbackArtifact:
        """Log an artifact to the current run."""
        return self.current_run.log_artifact(
            artifact_or_path, name=name, type=type, aliases=aliases
        )

    def finish(self) -> None:
        """Finish the active run if one is active."""
        with self._lock:
            if self._active_run is not None:
                self._active_run.finish()
                self._active_run = None

    def clear(self) -> None:
        """Reset all recorded runs and data."""
        with self._lock:
            self.runs.clear()
            self._active_run = None
            self.default_run = FallbackRun(name="default")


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
    "WANDB_AVAILABLE",
    "FallbackArtifact",
    "FallbackConfig",
    "FallbackRun",
    "FallbackSummary",
    "FallbackTable",
    "FallbackWandbClient",
    "safe_call",
    "try_call",
]
