# SPDX-License-Identifier: Apache-2.0
"""Exception types for idemcore-openai-agents."""

from __future__ import annotations

from typing import Any


class IdemcoreError(Exception):
    """Base exception raised by idemcore-openai-agents."""


class IdemcoreAPIError(IdemcoreError):
    """Raised when the Idemcore HTTP API returns an error or invalid payload."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        response_body: Any = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.response_body = response_body


class IdemcoreReceiptError(IdemcoreError):
    """Raised when receipt extraction or offline verification fails."""
