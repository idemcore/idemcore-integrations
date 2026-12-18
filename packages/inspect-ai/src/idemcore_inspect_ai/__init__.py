"""idemcore-inspect-ai: Inspect AI ModelAPI provider for Idemcore."""

from .provider import (
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    DETERMINISTIC_TEMPERATURE,
    IDEMCORE_ENV_BASE_URL,
    IDEMCORE_ENV_KEY,
    RECEIPT_METADATA_KEY,
    SUPPORTED_MODELS,
    IdemcoreAPI,
    IdemcoreAPIError,
    IdemcoreConfigError,
    IdemcoreError,
    map_stop_reason,
    messages_to_openai,
    tool_choice_to_openai,
    tools_to_openai,
    usage_from_openai,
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
    "RECEIPT_METADATA_KEY",
    "SUPPORTED_MODELS",
    "IdemcoreAPI",
    "IdemcoreAPIError",
    "IdemcoreConfigError",
    "IdemcoreError",
    "ReceiptEntry",
    "ReceiptLedger",
    "ReceiptVerificationResult",
    "__version__",
    "canonical_receipt_bytes",
    "compute_receipt_sha256",
    "extract_receipt",
    "map_stop_reason",
    "messages_to_openai",
    "tool_choice_to_openai",
    "tools_to_openai",
    "usage_from_openai",
    "verify_receipt",
]
