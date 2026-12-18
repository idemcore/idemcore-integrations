"""smolagents Model provider for Idemcore deterministic inference."""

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
    iter_sse_events,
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
    "ReceiptEntry",
    "ReceiptLedger",
    "ReceiptVerificationResult",
    "__version__",
    "canonical_receipt_bytes",
    "compute_receipt_sha256",
    "extract_receipt",
    "iter_sse_events",
    "verify_receipt",
]
