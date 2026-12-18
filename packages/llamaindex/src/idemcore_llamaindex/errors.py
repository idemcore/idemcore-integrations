# SPDX-License-Identifier: Apache-2.0
"""Error types raised by idemcore-llamaindex."""

from __future__ import annotations


class IdemcoreAPIError(RuntimeError):
    """Raised when the Idemcore API returns an HTTP error, network failure, or malformed payload."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        body: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.body = body


class IdemcoreReceiptError(ValueError):
    """Raised when an Idemcore receipt is missing or fails offline verification."""
