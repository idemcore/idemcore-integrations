"""idemcore-ragas: Ragas LLM for Idemcore with signed verifiable receipts."""

from ._compat import LANGCHAIN_OUTPUTS_AVAILABLE, RAGAS_AVAILABLE, RAGAS_METRIC_AVAILABLE
from .llm import (
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    DETERMINISTIC_TEMPERATURE,
    IDEMCORE_ENV_BASE_URL,
    IDEMCORE_ENV_KEY,
    SUPPORTED_MODELS,
    IdemcoreAPIError,
    IdemcoreConfigError,
    IdemcoreError,
    IdemcoreRagasLLM,
    prompt_to_messages,
)
from .metrics import ReceiptVerificationMetric, assert_valid_receipt, check_receipt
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
    "LANGCHAIN_OUTPUTS_AVAILABLE",
    "RAGAS_AVAILABLE",
    "RAGAS_METRIC_AVAILABLE",
    "SUPPORTED_MODELS",
    "IdemcoreAPIError",
    "IdemcoreConfigError",
    "IdemcoreError",
    "IdemcoreRagasLLM",
    "ReceiptEntry",
    "ReceiptLedger",
    "ReceiptVerificationMetric",
    "ReceiptVerificationResult",
    "__version__",
    "assert_valid_receipt",
    "canonical_receipt_bytes",
    "check_receipt",
    "compute_receipt_sha256",
    "extract_receipt",
    "prompt_to_messages",
    "verify_receipt",
]
