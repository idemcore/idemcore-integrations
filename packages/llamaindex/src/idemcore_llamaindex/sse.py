# SPDX-License-Identifier: Apache-2.0
"""Server-Sent Events (SSE) parser for OpenAI-compatible streaming responses."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from typing import Any

from .errors import IdemcoreAPIError


def iter_sse_json(lines: Iterable[str]) -> Iterator[dict[str, Any]]:
    """Yield decoded JSON objects from an SSE line stream until [DONE].

    Supports multi-line data: events and ignores comments and keep-alive lines.
    """
    data_lines: list[str] = []

    def _flush() -> dict[str, Any] | None:
        if not data_lines:
            return None
        raw = "\n".join(data_lines).strip()
        data_lines.clear()
        if not raw or raw == "[DONE]":
            return None
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise IdemcoreAPIError(f"Malformed JSON in Idemcore SSE stream: {exc}") from exc
        if not isinstance(parsed, dict):
            raise IdemcoreAPIError("Expected JSON object in Idemcore SSE stream.")
        return parsed

    for line in lines:
        stripped = line.rstrip("\r\n")
        if not stripped:
            event = _flush()
            if event is not None:
                yield event
            continue
        if stripped.startswith(":"):
            continue
        if stripped.startswith("data:"):
            payload = stripped[5:].lstrip(" ")
            if payload == "[DONE]":
                data_lines.clear()
                return
            data_lines.append(payload)

    tail = _flush()
    if tail is not None:
        yield tail
