"""Strands Agents Model provider for Idemcore deterministic inference."""

from .model import (
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    DETERMINISTIC_TEMPERATURE,
    IDEMCORE_ENV_KEY,
    SUPPORTED_MODELS,
    IdemcoreAPIError,
    IdemcoreConfigError,
    IdemcoreError,
    IdemcoreModel,
    IdemcoreStructuredOutputError,
    aiter_sse_events,
    messages_to_openai,
    tool_choice_to_openai,
    tools_to_openai,
)
from .receipts import (
    ReceiptEntry,
    ReceiptLedger,
    ReceiptVerificationResult,
    canonical_receipt_bytes,
    compute_receipt_sha256,
    extract_receipt,
    verify_receipt,
)

__version__ = "0.1.0"

__all__ = [
    "DEFAULT_BASE_URL",
    "DEFAULT_MODEL",
    "DETERMINISTIC_TEMPERATURE",
    "IDEMCORE_ENV_KEY",
    "SUPPORTED_MODELS",
    "IdemcoreAPIError",
    "IdemcoreConfigError",
    "IdemcoreError",
    "IdemcoreModel",
    "IdemcoreStructuredOutputError",
    "ReceiptEntry",
    "ReceiptLedger",
    "ReceiptVerificationResult",
    "__version__",
    "aiter_sse_events",
    "canonical_receipt_bytes",
    "compute_receipt_sha256",
    "extract_receipt",
    "messages_to_openai",
    "tool_choice_to_openai",
    "tools_to_openai",
    "verify_receipt",
]
