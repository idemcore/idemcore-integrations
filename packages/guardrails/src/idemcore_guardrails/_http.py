"""Standard-library HTTP transport for idemcore-guardrails.

Sync requests use urllib.request. Async requests run the same transport in
asyncio.to_thread unless an async transport callable is injected. No
third-party HTTP library is required.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any


@dataclass
class HttpResponse:
    """Minimal HTTP response: status code, lower-cased headers, and body bytes."""

    status_code: int
    headers: dict[str, str] = field(default_factory=dict)
    content: bytes = b""

    @property
    def text(self) -> str:
        return self.content.decode("utf-8", errors="replace")

    def json(self) -> Any:
        return json.loads(self.content.decode("utf-8"))

    def header(self, name: str) -> str | None:
        value = self.headers.get(name.lower())
        return value if value is None else str(value)


class TransportError(OSError):
    """Raised when a request cannot be sent (network or protocol failure)."""


Transport = Callable[[str, str, Mapping[str, str], bytes | None, float], Any]
"""Sync transport signature: (method, url, headers, body, timeout) -> HttpResponse."""


def _lower_headers(headers: Any) -> dict[str, str]:
    out: dict[str, str] = {}
    if headers is None:
        return out
    items = headers.items() if hasattr(headers, "items") else headers
    for key, value in items:
        out[str(key).lower()] = str(value)
    return out


def coerce_response(value: Any) -> HttpResponse:
    """Normalize a transport return value into an HttpResponse."""
    if isinstance(value, HttpResponse):
        value.headers = _lower_headers(value.headers)
        return value
    if isinstance(value, tuple) and len(value) == 3:
        status, headers, body = value
        if isinstance(body, str):
            body = body.encode("utf-8")
        elif not isinstance(body, (bytes, bytearray)):
            body = json.dumps(body).encode("utf-8")
        return HttpResponse(int(status), _lower_headers(headers), bytes(body))
    raise TransportError("Transport returned an unsupported response type.")


def urllib_transport(
    method: str,
    url: str,
    headers: Mapping[str, str],
    body: bytes | None,
    timeout: float,
) -> HttpResponse:
    """Send a request with urllib.request and return an HttpResponse."""
    request = urllib.request.Request(url, data=body, headers=dict(headers), method=method)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return HttpResponse(
                int(response.status), _lower_headers(response.headers), response.read()
            )
    except urllib.error.HTTPError as exc:
        try:
            data = exc.read()
        except Exception:  # noqa: BLE001
            data = b""
        return HttpResponse(int(exc.code), _lower_headers(exc.headers), data)
    except (urllib.error.URLError, OSError, ValueError) as exc:
        raise TransportError(f"HTTP request failed: {type(exc).__name__}") from exc


def encode_json(payload: Any) -> bytes:
    return json.dumps(payload, separators=(",", ":"), ensure_ascii=False, default=str).encode(
        "utf-8"
    )


__all__ = [
    "HttpResponse",
    "Transport",
    "TransportError",
    "coerce_response",
    "encode_json",
    "urllib_transport",
]
