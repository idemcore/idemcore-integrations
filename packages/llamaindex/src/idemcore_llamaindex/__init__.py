# SPDX-License-Identifier: Apache-2.0
"""LlamaIndex CustomLLM wrapper for the Idemcore API with offline receipt verification."""

from .errors import IdemcoreAPIError, IdemcoreReceiptError
from .llm import DEFAULT_API_BASE_URL, DEFAULT_MODEL, LIVE_MODELS, IdemcoreLLM
from .receipt import (
    ReceiptVerification,
    canonical_json_bytes,
    compute_receipt_sha256,
    extract_receipt,
    verify_receipt,
)

__version__ = "0.1.0"

__all__ = [
    "DEFAULT_API_BASE_URL",
    "DEFAULT_MODEL",
    "LIVE_MODELS",
    "IdemcoreAPIError",
    "IdemcoreLLM",
    "IdemcoreReceiptError",
    "ReceiptVerification",
    "__version__",
    "canonical_json_bytes",
    "compute_receipt_sha256",
    "extract_receipt",
    "verify_receipt",
]
