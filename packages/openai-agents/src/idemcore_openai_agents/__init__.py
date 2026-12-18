# SPDX-License-Identifier: Apache-2.0
"""OpenAI Agents SDK provider for the Idemcore OpenAI-compatible API."""

from .errors import IdemcoreAPIError, IdemcoreError, IdemcoreReceiptError
from .model import (
    DEFAULT_API_BASE_URL,
    DEFAULT_MODEL,
    LIVE_MODELS,
    IdemcoreModel,
    IdemcoreModelProvider,
)
from .receipt import (
    ReceiptEntry,
    ReceiptLedger,
    ReceiptVerification,
    canonical_json_bytes,
    compute_receipt_sha256,
    extract_receipt,
    extract_receipt_fields,
    verify_receipt,
)

__version__ = "0.1.0"

__all__ = [
    "DEFAULT_API_BASE_URL",
    "DEFAULT_MODEL",
    "LIVE_MODELS",
    "IdemcoreAPIError",
    "IdemcoreError",
    "IdemcoreModel",
    "IdemcoreModelProvider",
    "IdemcoreReceiptError",
    "ReceiptEntry",
    "ReceiptLedger",
    "ReceiptVerification",
    "__version__",
    "canonical_json_bytes",
    "compute_receipt_sha256",
    "extract_receipt",
    "extract_receipt_fields",
    "verify_receipt",
]
