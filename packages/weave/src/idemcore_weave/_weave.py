"""Duck-typed W&B Weave helpers and in-memory fallback objects for offline use."""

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
    WEAVE_AVAILABLE = importlib.util.find_spec("weave") is not None
except (ImportError, ValueError):  # pragma: no cover
    WEAVE_AVAILABLE = False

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
    if isinstance(value, (_dt.datetime, uuid.UUID)):
        return str(value)
    return copy.deepcopy(value) if _copyable(value) else str(value)


def safe_call(obj: Any, method: str, /, *args: Any, **kwargs: Any) -> tuple[bool, Any]:
    """Call obj.method when it exists; return (called_ok, result)."""
    fn = getattr(obj, method, None)
    if not callable(fn):
        return False, None
    try:
        return True, fn(*args, **kwargs)
    except Exception:  # noqa: BLE001 - duck-typed target may fail in many ways
        return False, None


class FallbackWeaveFeedback:
    """In-memory replacement for the Weave call feedback query (call.feedback)."""

    def __init__(self, call: FallbackWeaveCall) -> None:
        self._call = call

    def add(
        self,
        feedback_type: str,
        payload: dict[str, Any] | None = None,
        creator: str | None = None,
        **kwargs: Any,
    ) -> str:
        """Record a feedback entry on the owning call and return its id."""
        body: dict[str, Any] = {}
        body.update(plain(payload or {}))
        body.update(plain(kwargs))
        entry = {
            "id": _next_id("feedback"),
            "feedback_type": str(feedback_type),
            "payload": body,
            "creator": creator,
        }
        self._call._add_feedback(entry)
        return str(entry["id"])

    def add_note(self, note: str, creator: str | None = None) -> str:
        """Record a note on the owning call and return its id."""
        entry = {
            "id": _next_id("feedback"),
            "feedback_type": "wandb.note",
            "payload": {"note": str(note)},
            "creator": creator,
        }
        self._call._add_feedback(entry)
        return str(entry["id"])

    def __iter__(self) -> Any:
        return iter(self._call.feedback_entries)


class FallbackWeaveCall:
    """In-memory replacement for a Weave Call.

    Mirrors the Weave Call fields used by this package: id, trace_id, op_name,
    inputs, output, attributes, summary, ended_at, and feedback (with add and
    add_note). payloads holds optional redacted receipt payloads keyed by
    receipts/<sha256>.json.
    """

    def __init__(
        self,
        *,
        op: Any = None,
        inputs: Any = None,
        attributes: Any = None,
        display_name: Any = None,
        parent: Any = None,
        id: str | None = None,
        client: Any = None,
    ) -> None:
        self.id = id or _next_id("call")
        parent_trace = getattr(parent, "trace_id", None)
        self.trace_id = parent_trace or _next_id("trace")
        self.parent_id = getattr(parent, "id", None)
        self.op_name = op if isinstance(op, str) else getattr(op, "name", None) or str(op or "")
        self.display_name = display_name if isinstance(display_name, str) else None
        self.inputs: dict[str, Any] = dict(plain(inputs)) if isinstance(inputs, Mapping) else {}
        self.output: Any = None
        self.exception: str | None = None
        self.attributes: dict[str, Any] = (
            dict(plain(attributes)) if isinstance(attributes, Mapping) else {}
        )
        self.summary: dict[str, Any] = {}
        self.payloads: dict[str, Any] = {}
        self.started_at = _now()
        self.ended_at: str | None = None
        self._client = client
        self._feedback_entries: list[dict[str, Any]] = []
        self._feedback = FallbackWeaveFeedback(self)
        self._lock = threading.RLock()

    @property
    def feedback(self) -> FallbackWeaveFeedback:
        return self._feedback

    def _add_feedback(self, entry: dict[str, Any]) -> None:
        with self._lock:
            self._feedback_entries.append(entry)

    @property
    def feedback_entries(self) -> list[dict[str, Any]]:
        with self._lock:
            return copy.deepcopy(self._feedback_entries)

    def finish(self, output: Any = None, exception: Any = None) -> None:
        """Mark the call as finished with an optional output."""
        with self._lock:
            if output is not None:
                self.output = plain(output)
            if exception is not None:
                self.exception = str(exception)
            self.ended_at = _now()

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "id": self.id,
                "trace_id": self.trace_id,
                "parent_id": self.parent_id,
                "op_name": self.op_name,
                "display_name": self.display_name,
                "inputs": plain(self.inputs),
                "output": plain(self.output),
                "exception": self.exception,
                "attributes": plain(self.attributes),
                "summary": plain(self.summary),
                "payloads": plain(self.payloads),
                "feedback": copy.deepcopy(self._feedback_entries),
                "started_at": self.started_at,
                "ended_at": self.ended_at,
            }


class FallbackWeaveClient:
    """In-memory replacement for a Weave client (weave.init(...) result).

    Supports create_call and finish_call with the Weave client signatures, plus
    inspection helpers (calls, feedback, payloads, get_call, to_dict) so unit
    tests run offline without the weave SDK.
    """

    def __init__(self, project: str | None = None) -> None:
        self.project = project
        self._calls: list[FallbackWeaveCall] = []
        self._lock = threading.RLock()

    def create_call(
        self,
        op: Any,
        inputs: dict[str, Any] | None = None,
        parent: Any = None,
        attributes: dict[str, Any] | None = None,
        display_name: Any = None,
        **kwargs: Any,
    ) -> FallbackWeaveCall:
        """Create and store an in-memory call."""
        call = FallbackWeaveCall(
            op=op,
            inputs=inputs,
            attributes=attributes,
            display_name=display_name,
            parent=parent,
            client=self,
        )
        with self._lock:
            self._calls.append(call)
        return call

    def finish_call(
        self,
        call: Any,
        output: Any = None,
        exception: Any = None,
        **kwargs: Any,
    ) -> None:
        """Finish an in-memory call."""
        finisher = getattr(call, "finish", None)
        if callable(finisher):
            finisher(output=output, exception=exception)
        else:  # pragma: no cover - duck-typed foreign call
            try:
                call.output = plain(output)
            except Exception:  # noqa: BLE001, S110
                pass

    @property
    def calls(self) -> list[FallbackWeaveCall]:
        with self._lock:
            return list(self._calls)

    @property
    def feedback(self) -> list[dict[str, Any]]:
        with self._lock:
            return [entry for call in self._calls for entry in call.feedback_entries]

    def payloads(self) -> dict[str, Any]:
        """Return all stored payloads keyed by '<call id>/<path>'."""
        out: dict[str, Any] = {}
        with self._lock:
            for call in self._calls:
                for name, value in call.payloads.items():
                    out[f"{call.id}/{name}"] = plain(value)
        return out

    def get_call(self, call_id: str | None) -> FallbackWeaveCall | None:
        with self._lock:
            for call in self._calls:
                if call.id == call_id:
                    return call
        return None

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            return {"project": self.project, "calls": [c.to_dict() for c in self._calls]}


__all__ = [
    "WEAVE_AVAILABLE",
    "FallbackWeaveCall",
    "FallbackWeaveClient",
    "FallbackWeaveFeedback",
    "plain",
    "safe_call",
]
