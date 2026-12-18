# SPDX-License-Identifier: Apache-2.0
"""Haystack chat generator for the Idemcore API with signed receipt verification."""

from .chat_generator import (
    DEFAULT_API_BASE_URL,
    LIVE_MODELS,
    IdemcoreAPIError,
    IdemcoreChatGenerator,
)
from .receipt import (
    IdemcoreReceiptError,
    ReceiptVerification,
    extract_receipt_payload,
    verify_haystack_receipt,
)

__version__ = "0.1.0"

__all__ = [
    "DEFAULT_API_BASE_URL",
    "LIVE_MODELS",
    "IdemcoreAPIError",
    "IdemcoreChatGenerator",
    "IdemcoreReceiptError",
    "ReceiptVerification",
    "__version__",
    "extract_receipt_payload",
    "verify_haystack_receipt",
]
