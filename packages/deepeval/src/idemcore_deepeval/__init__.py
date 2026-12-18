"""idemcore-deepeval: DeepEval judge model for Idemcore with signed verifiable receipts."""

from ._compat import DEEPEVAL_LLM_AVAILABLE, DEEPEVAL_METRIC_AVAILABLE
from .llm import (
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    DETERMINISTIC_TEMPERATURE,
    IDEMCORE_ENV_BASE_URL,
    IDEMCORE_ENV_KEY,
    SUPPORTED_MODELS,
    IdemcoreAPIError,
    IdemcoreConfigError,
    IdemcoreDeepEvalLLM,
    IdemcoreError,
    IdemcoreSchemaError,
)
from .metrics import ReceiptMetric, assert_valid_receipt, check_receipt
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
    "DEEPEVAL_LLM_AVAILABLE",
    "DEEPEVAL_METRIC_AVAILABLE",
    "DEFAULT_BASE_URL",
    "DEFAULT_MODEL",
    "DETERMINISTIC_TEMPERATURE",
    "IDEMCORE_ENV_BASE_URL",
    "IDEMCORE_ENV_KEY",
    "SUPPORTED_MODELS",
    "IdemcoreAPIError",
    "IdemcoreConfigError",
    "IdemcoreDeepEvalLLM",
    "IdemcoreError",
    "IdemcoreSchemaError",
    "ReceiptEntry",
    "ReceiptLedger",
    "ReceiptMetric",
    "ReceiptVerificationResult",
    "__version__",
    "assert_valid_receipt",
    "canonical_receipt_bytes",
    "check_receipt",
    "compute_receipt_sha256",
    "extract_receipt",
    "verify_receipt",
]
