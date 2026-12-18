# SPDX-License-Identifier: Apache-2.0
"""LangChain integration for the Idemcore API."""

from .callback import IdemcoreReceiptHandler
from .chat_models import DEFAULT_BASE_URL, LIVE_MODELS, ChatIdemcore
from .verify import VerificationBundle, verify_langchain_receipt

__version__ = "0.2.0"
__all__ = [
    "DEFAULT_BASE_URL",
    "LIVE_MODELS",
    "ChatIdemcore",
    "IdemcoreReceiptHandler",
    "VerificationBundle",
    "__version__",
    "verify_langchain_receipt",
]
