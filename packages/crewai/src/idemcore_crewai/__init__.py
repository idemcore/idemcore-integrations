# SPDX-License-Identifier: Apache-2.0
"""CrewAI BaseLLM wrapper for the Idemcore OpenAI-compatible API."""

from .errors import IdemcoreAPIError, IdemcoreError, IdemcoreReceiptError
from .llm import (
    DEFAULT_API_BASE_URL,
    DEFAULT_MODEL,
    LIVE_MODELS,
    MODEL_CONTEXT_WINDOWS,
    IdemcoreLLM,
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
    "MODEL_CONTEXT_WINDOWS",
    "IdemcoreAPIError",
    "IdemcoreError",
    "IdemcoreLLM",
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
