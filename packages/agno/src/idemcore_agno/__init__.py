"""idemcore-agno: Agno Model provider for Idemcore."""

from .model import (
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    DETERMINISTIC_TEMPERATURE,
    IDEMCORE_ENV_BASE_URL,
    IDEMCORE_ENV_KEY,
    RECEIPT_PROVIDER_KEY,
    SUPPORTED_MODELS,
    IdemcoreConfigError,
    IdemcoreError,
    IdemcoreModel,
    merge_stream_tool_calls,
    message_to_openai,
    messages_to_openai,
    response_format_to_openai,
    tools_to_openai,
    usage_to_metrics,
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
    "IDEMCORE_ENV_BASE_URL",
    "IDEMCORE_ENV_KEY",
    "RECEIPT_PROVIDER_KEY",
    "SUPPORTED_MODELS",
    "IdemcoreConfigError",
    "IdemcoreError",
    "IdemcoreModel",
    "ReceiptEntry",
    "ReceiptLedger",
    "ReceiptVerificationResult",
    "__version__",
    "canonical_receipt_bytes",
    "compute_receipt_sha256",
    "extract_receipt",
    "merge_stream_tool_calls",
    "message_to_openai",
    "messages_to_openai",
    "response_format_to_openai",
    "tools_to_openai",
    "usage_to_metrics",
    "verify_receipt",
]
