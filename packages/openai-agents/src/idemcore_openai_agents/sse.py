# SPDX-License-Identifier: Apache-2.0
"""Minimal async Server-Sent Events (SSE) JSON parser for chat completion streams."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

from .errors import IdemcoreAPIError


async def aiter_sse_json(lines: AsyncIterator[str]) -> AsyncIterator[dict[str, Any]]:
    """Yield parsed JSON objects from an async SSE text line stream."""
    data_lines: list[str] = []

    def _flush(buf: list[str]) -> dict[str, Any] | None:
        if not buf:
            return None
        payload = "\n".join(buf).strip()
        buf.clear()
        if not payload or payload == "[DONE]":
            return None
        try:
            parsed = json.loads(payload)
        except json.JSONDecodeError as exc:
            raise IdemcoreAPIError(f"Malformed JSON in SSE stream: {exc}") from exc
        if not isinstance(parsed, dict):
            raise IdemcoreAPIError("Expected a JSON object in SSE stream event.")
        return parsed

    async for raw_line in lines:
        line = raw_line.rstrip("\r\n")
        if line == "":
            item = _flush(data_lines)
            if item is not None:
                yield item
            continue
        if line.startswith(":"):
            continue
        if line.startswith("data:"):
            data_lines.append(line[5:].lstrip(" "))

    tail = _flush(data_lines)
    if tail is not None:
        yield tail
