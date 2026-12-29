"""DeepEval-compatible receipt metric and assertion helper.

`ReceiptMetric` and `assert_valid_receipt` check an Idemcore receipt offline
(Ed25519 signature + canonical SHA-256) and fail closed when the receipt is
missing, malformed, or tampered with.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from ._compat import DeepEvalMetricBase
from .receipts import ReceiptLedger, ReceiptVerificationResult, verify_receipt

RECEIPT_KEY = "idemcore_receipt"
SHA_KEYS = ("idemcore_receipt_sha256", "receipt_sha256")

PublicKey = bytes | str | Ed25519PublicKey


class _Resolved:
    __slots__ = ("expected_sha256", "found", "receipt", "source")

    def __init__(
        self,
        found: bool,
        receipt: Any = None,
        expected_sha256: str | None = None,
        source: str = "none",
    ) -> None:
        self.found = found
        self.receipt = receipt
        self.expected_sha256 = expected_sha256
        self.source = source


def _digest_from(mapping: Mapping[str, Any]) -> str | None:
    for key in SHA_KEYS:
        value = mapping.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip().lower()
    return None


def _looks_like_receipt(mapping: Mapping[str, Any]) -> bool:
    return any(key in mapping for key in ("signature", "sig", "receipt_version")) or (
        "public_key" in mapping and "model" in mapping
    )


def _from_metadata(meta: Any, source: str) -> _Resolved | None:
    if isinstance(meta, Mapping) and RECEIPT_KEY in meta:
        return _Resolved(True, meta.get(RECEIPT_KEY), _digest_from(meta), source)
    return None


def _from_ledger_like(obj: Any, source: str) -> _Resolved | None:
    if obj is None:
        return None
    if isinstance(obj, ReceiptLedger):
        return _Resolved(True, obj.last_receipt, None, source)
    ledger = getattr(obj, "ledger", None)
    if isinstance(ledger, ReceiptLedger):
        return _Resolved(True, ledger.last_receipt, None, source)
    if hasattr(obj, "last_receipt"):
        return _Resolved(True, obj.last_receipt, None, source)
    return None


def resolve_receipt(
    target: Any,
    *,
    llm: Any = None,
    ledger: ReceiptLedger | None = None,
) -> _Resolved:
    """Find the receipt attached to a test case, mapping, receipt, model, or ledger."""
    if target is None:
        pass
    elif isinstance(target, Mapping):
        meta = _from_metadata(target, "mapping")
        if meta is not None:
            return meta
        for key in ("additional_metadata", "metadata"):
            nested = _from_metadata(target.get(key), f"mapping.{key}")
            if nested is not None:
                return nested
        if _looks_like_receipt(target):
            return _Resolved(True, target, None, "receipt")
        for key in ("additional_metadata", "metadata"):
            if isinstance(target.get(key), Mapping):
                return _Resolved(False, source=f"mapping.{key}")
        return _Resolved(False, source="mapping")
    else:
        for attr in ("additional_metadata", "metadata"):
            meta = getattr(target, attr, None)
            nested = _from_metadata(meta, attr)
            if nested is not None:
                return nested
        for attr in ("additional_metadata", "metadata"):
            meta = getattr(target, attr, None)
            if isinstance(meta, Mapping):
                return _Resolved(False, source=attr)
        own = _from_ledger_like(target, "target")
        if own is not None:
            return own
        attached = _from_ledger_like(getattr(target, "llm", None), "target.llm")
        if attached is not None:
            return attached

    attached = _from_ledger_like(llm, "llm")
    if attached is not None:
        return attached
    if ledger is not None:
        return _Resolved(True, ledger.last_receipt, None, "ledger")
    return _Resolved(False)


def check_receipt(
    target: Any,
    public_key: PublicKey | None = None,
    *,
    llm: Any = None,
    ledger: ReceiptLedger | None = None,
    expected_sha256: str | None = None,
) -> ReceiptVerificationResult:
    """Resolve and verify a receipt offline. Never raises; invalid means `valid=False`."""
    resolved = resolve_receipt(target, llm=llm, ledger=ledger)
    if not resolved.found or resolved.receipt is None:
        return ReceiptVerificationResult(valid=False, reason="missing_receipt")
    if not isinstance(resolved.receipt, Mapping):
        return ReceiptVerificationResult(valid=False, reason="malformed_receipt")
    expected = expected_sha256 if expected_sha256 is not None else resolved.expected_sha256
    return verify_receipt(
        resolved.receipt,
        public_key=public_key,
        expected_sha256=expected,
    )


def assert_valid_receipt(
    target: Any,
    public_key: PublicKey | None = None,
    *,
    llm: Any = None,
    ledger: ReceiptLedger | None = None,
    expected_sha256: str | None = None,
) -> ReceiptVerificationResult:
    """Return the verification result when the receipt is valid, else raise AssertionError.

    `target` may be a receipt mapping, a DeepEval test case (receipt read from
    `additional_metadata["idemcore_receipt"]` or `metadata`), a mapping, or an
    `IdemcoreDeepEvalLLM` / `ReceiptLedger` whose `last_receipt` is checked.
    """
    result = check_receipt(
        target,
        public_key,
        llm=llm,
        ledger=ledger,
        expected_sha256=expected_sha256,
    )
    if not result.valid:
        raise AssertionError(f"Idemcore receipt verification failed: {result.reason}")
    return result


class ReceiptMetric(DeepEvalMetricBase):
    """DeepEval metric that passes when the test case carries a valid signed receipt.

    The metric scores `1.0` when the receipt verifies offline and `0.0` otherwise.
    Missing, malformed, or tampered receipts fail closed (`success=False`).
    """

    threshold: float = 1.0

    def __init__(
        self,
        public_key: PublicKey | None = None,
        *,
        llm: Any = None,
        ledger: ReceiptLedger | None = None,
        threshold: float = 1.0,
        async_mode: bool = True,
        strict_mode: bool = False,
        verbose_mode: bool = False,
    ) -> None:
        self.public_key = public_key
        self.llm = llm
        self.ledger = ledger
        self.threshold = float(threshold)
        self.async_mode = async_mode
        self.strict_mode = strict_mode
        self.verbose_mode = verbose_mode
        self.score: float | None = None
        self.success: bool | None = None
        self.reason: str | None = None
        self.error: str | None = None
        self.verification: ReceiptVerificationResult | None = None
        self.evaluation_model = None

    def _apply(self, result: ReceiptVerificationResult) -> float:
        self.verification = result
        self.error = None
        if result.valid:
            self.score = 1.0
            self.reason = "Idemcore receipt verified (Ed25519 signature and canonical SHA-256)."
        else:
            self.score = 0.0
            self.reason = f"Idemcore receipt verification failed: {result.reason}"
        self.success = self.score >= self.threshold
        return self.score

    def measure(self, test_case: Any, *args: Any, **kwargs: Any) -> float:
        result = check_receipt(test_case, self.public_key, llm=self.llm, ledger=self.ledger)
        return self._apply(result)

    async def a_measure(self, test_case: Any, *args: Any, **kwargs: Any) -> float:
        return self.measure(test_case, *args, **kwargs)

    def is_successful(self) -> bool:
        if self.error is not None or self.score is None:
            self.success = False
        else:
            self.success = self.score >= self.threshold
        return bool(self.success)

    @property
    def __name__(self) -> str:
        return "Idemcore Receipt"


__all__ = [
    "RECEIPT_KEY",
    "ReceiptMetric",
    "assert_valid_receipt",
    "check_receipt",
    "resolve_receipt",
]
