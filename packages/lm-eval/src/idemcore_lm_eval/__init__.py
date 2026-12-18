"""idemcore-lm-eval: EleutherAI lm-evaluation-harness LM provider for Idemcore.

Importing this package registers the provider under the name ``"idemcore"`` in the
lm-eval model registry.
"""

from .model import (
    DEFAULT_BASE_URL,
    DEFAULT_MAX_GEN_TOKS,
    DEFAULT_MODEL,
    DETERMINISTIC_TEMPERATURE,
    IDEMCORE_ENV_BASE_URL,
    IDEMCORE_ENV_KEY,
    SUPPORTED_MODELS,
    IdemcoreAPIError,
    IdemcoreConfigError,
    IdemcoreError,
    IdemcoreLM,
    context_to_messages,
    normalise_until,
    truncate_at_stop,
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
    "DEFAULT_MAX_GEN_TOKS",
    "DEFAULT_MODEL",
    "DETERMINISTIC_TEMPERATURE",
    "IDEMCORE_ENV_BASE_URL",
    "IDEMCORE_ENV_KEY",
    "SUPPORTED_MODELS",
    "IdemcoreAPIError",
    "IdemcoreConfigError",
    "IdemcoreError",
    "IdemcoreLM",
    "ReceiptEntry",
    "ReceiptLedger",
    "ReceiptVerificationResult",
    "__version__",
    "canonical_receipt_bytes",
    "compute_receipt_sha256",
    "context_to_messages",
    "extract_receipt",
    "normalise_until",
    "truncate_at_stop",
    "verify_receipt",
]
