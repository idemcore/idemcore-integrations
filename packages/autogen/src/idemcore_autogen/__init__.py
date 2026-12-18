# SPDX-License-Identifier: Apache-2.0
"""idemcore-autogen: Microsoft AutoGen ChatCompletionClient wrapper for Idemcore."""

from .client import (
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    MODEL_CONTEXT_WINDOWS,
    SUPPORTED_MODELS,
    IdemcoreChatCompletionClient,
)
from .errors import IdemcoreAPIError, IdemcoreError, IdemcoreReceiptError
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
    "DEFAULT_BASE_URL",
    "DEFAULT_MODEL",
    "MODEL_CONTEXT_WINDOWS",
    "SUPPORTED_MODELS",
    "IdemcoreAPIError",
    "IdemcoreChatCompletionClient",
    "IdemcoreError",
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
