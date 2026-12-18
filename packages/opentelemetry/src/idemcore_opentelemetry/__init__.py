"""idemcore-opentelemetry: OpenTelemetry GenAI tracing for Idemcore with signed receipts."""

from ._otel import (
    OTEL_AVAILABLE,
    FallbackSpan,
    FallbackTracer,
    get_tracer,
)
from .client import (
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    DETERMINISTIC_TEMPERATURE,
    IDEMCORE_ENV_BASE_URL,
    IDEMCORE_ENV_KEY,
    SUPPORTED_MODELS,
    IdemcoreAPIError,
    IdemcoreConfigError,
    IdemcoreError,
    IdemcoreReceiptError,
    IdemcoreTracedClient,
    TracedChatResult,
    instrument_idemcore,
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
from .tracing import (
    EVENT_RECEIPT_VERIFICATION_FAILED,
    GEN_AI_ATTRIBUTES,
    GEN_AI_SYSTEM,
    RECEIPT_ATTRIBUTES,
    record_receipt_on_span,
    set_request_attributes,
    set_response_attributes,
)

__version__ = "0.1.0"

__all__ = [
    "DEFAULT_BASE_URL",
    "DEFAULT_MODEL",
    "DETERMINISTIC_TEMPERATURE",
    "EVENT_RECEIPT_VERIFICATION_FAILED",
    "GEN_AI_ATTRIBUTES",
    "GEN_AI_SYSTEM",
    "IDEMCORE_ENV_BASE_URL",
    "IDEMCORE_ENV_KEY",
    "OTEL_AVAILABLE",
    "RECEIPT_ATTRIBUTES",
    "SUPPORTED_MODELS",
    "FallbackSpan",
    "FallbackTracer",
    "IdemcoreAPIError",
    "IdemcoreConfigError",
    "IdemcoreError",
    "IdemcoreReceiptError",
    "IdemcoreTracedClient",
    "ReceiptEntry",
    "ReceiptLedger",
    "ReceiptVerificationResult",
    "TracedChatResult",
    "__version__",
    "canonical_receipt_bytes",
    "compute_receipt_sha256",
    "extract_receipt",
    "get_tracer",
    "instrument_idemcore",
    "record_receipt_on_span",
    "set_request_attributes",
    "set_response_attributes",
    "verify_receipt",
]
