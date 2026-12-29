"""Ragas-compatible receipt metric and assertion helper.

`ReceiptVerificationMetric` and `assert_valid_receipt` check an Idemcore receipt
offline (Ed25519 signature + canonical SHA-256) and fail closed when the receipt is
missing, malformed, or tampered with.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from ._compat import SingleTurnMetricBase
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


def _unwrap(value: Any) -> tuple[Any, str | None]:
    """Accept either a raw receipt or the {"receipt": ..., "receipt_sha256": ...} envelope."""
    if isinstance(value, Mapping) and "receipt" in value and not _looks_like_receipt(value):
        inner = value.get("receipt")
        digest = value.get("receipt_sha256")
        return inner, digest.strip().lower() if isinstance(digest, str) and digest.strip() else None
    return value, None


def _looks_like_receipt(mapping: Mapping[str, Any]) -> bool:
    return any(key in mapping for key in ("signature", "sig", "receipt_version")) or (
        "public_key" in mapping and "model" in mapping
    )


def _from_container(container: Any, source: str) -> _Resolved | None:
    if not isinstance(container, Mapping):
        return
    if RECEIPT_KEY in container:
        receipt, digest = _unwrap(container.get(RECEIPT_KEY))
        return _Resolved(True, receipt, digest or _digest_from(container), source)
    llm_output = container.get("llm_output")
    if isinstance(llm_output, Mapping) and RECEIPT_KEY in llm_output:
        receipt, digest = _unwrap(llm_output.get(RECEIPT_KEY))
        return _Resolved(True, receipt, digest, f"{source}.llm_output")
    return None


def _from_ledger_like(obj: Any, source: str) -> _Resolved | None:
    if obj is None:
        return
    if isinstance(obj, ReceiptLedger):
        return _Resolved(True, obj.last_receipt, None, source)
    ledger = getattr(obj, "ledger", None)
    if isinstance(ledger, ReceiptLedger):
        return _Resolved(True, ledger.last_receipt, None, source)
    if hasattr(obj, "last_receipt"):
        return _Resolved(True, obj.last_receipt, None, source)
    return None


def _mapping_view(target: Any) -> Mapping[str, Any] | None:
    if isinstance(target, Mapping):
        return target
    to_dict = getattr(target, "to_dict", None)
    if callable(to_dict):
        try:
            data = to_dict()
        except Exception:  # noqa: BLE001 - defensive
            return None
        if isinstance(data, Mapping):
            return data
    return None


def resolve_receipt(
    target: Any,
    *,
    llm: Any = None,
    ledger: ReceiptLedger | None = None,
) -> _Resolved:
    """Find the receipt attached to a sample, row, LLMResult, receipt, model, or ledger."""
    if target is None:
        pass
    else:
        llm_output = getattr(target, "llm_output", None)
        if isinstance(llm_output, Mapping):
            found = _from_container({"llm_output": llm_output}, "llm_result")
            if found is not None:
                return found
        view = _mapping_view(target)
        if view is not None:
            found = _from_container(view, "mapping")
            if found is not None:
                return found
            for key in ("metadata", "additional_metadata"):
                nested = _from_container(view.get(key), f"mapping.{key}")
                if nested is not None:
                    return nested
            if isinstance(target, Mapping) and _looks_like_receipt(target):
                return _Resolved(True, target, None, "receipt")
        if not isinstance(target, Mapping):
            for attr in ("metadata", "additional_metadata"):
                nested = _from_container(getattr(target, attr, None), attr)
                if nested is not None:
                    return nested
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
    try:
        resolved = resolve_receipt(target, llm=llm, ledger=ledger)
    except Exception:  # noqa: BLE001 - defensive, fail closed
        return ReceiptVerificationResult(valid=False, reason="malformed_receipt")
    if not resolved.found or resolved.receipt is None:
        return ReceiptVerificationResult(valid=False, reason="missing_receipt")
    if not isinstance(resolved.receipt, Mapping):
        return ReceiptVerificationResult(valid=False, reason="malformed_receipt")
    expected = expected_sha256 if expected_sha256 is not None else resolved.expected_sha256
    try:
        return verify_receipt(resolved.receipt, public_key=public_key, expected_sha256=expected)
    except Exception:  # noqa: BLE001 - defensive, fail closed
        return ReceiptVerificationResult(valid=False, reason="malformed_receipt")


def assert_valid_receipt(
    target: Any,
    public_key: PublicKey | None = None,
    *,
    llm: Any = None,
    ledger: ReceiptLedger | None = None,
    expected_sha256: str | None = None,
) -> ReceiptVerificationResult:
    """Return the verification result when the receipt is valid, else raise AssertionError.

    `target` may be a receipt mapping, the `{"receipt": ..., "receipt_sha256": ...}`
    envelope, an `LLMResult`, a Ragas sample or row carrying
    `metadata["idemcore_receipt"]` (or `idemcore_receipt`), or an
    `IdemcoreRagasLLM` / `ReceiptLedger` whose `last_receipt` is checked.
    """
    result = check_receipt(
        target, public_key, llm=llm, ledger=ledger, expected_sha256=expected_sha256
    )
    if not result.valid:
        raise AssertionError(f"Idemcore receipt verification failed: {result.reason}")
    return result


class ReceiptVerificationMetric(SingleTurnMetricBase):
    """Ragas-compatible metric that scores a sample on its signed Idemcore receipt.

    Returns `1.0` when the receipt verifies offline and `0.0` otherwise. Missing,
    malformed, or tampered receipts fail closed. The reason for the latest score is
    stored in `last_reason`.
    """

    def __init__(
        self,
        public_key: PublicKey | None = None,
        *,
        llm: Any = None,
        ledger: ReceiptLedger | None = None,
        name: str = "idemcore_receipt_verification",
    ) -> None:
        self.public_key = public_key
        self.llm = llm
        self.ledger = ledger
        self.name = name
        self.last_reason: str | None = None
        self.verification: ReceiptVerificationResult | None = None
        if not hasattr(self, "_required_columns"):
            self._required_columns: dict[Any, Any] = {}

    def _apply(self, result: ReceiptVerificationResult) -> float:
        self.verification = result
        if result.valid:
            self.last_reason = (
                "Idemcore receipt verified (Ed25519 signature and canonical SHA-256)."
            )
            return 1.0
        self.last_reason = f"Idemcore receipt verification failed: {result.reason}"
        return 0.0

    def init(self, run_config: Any) -> None:
        """Ragas metric hook; offline verification needs no setup."""
        return

    def score(self, sample: Any) -> float:
        result = check_receipt(sample, self.public_key, llm=self.llm, ledger=self.ledger)
        return self._apply(result)

    async def ascore(self, sample: Any) -> float:
        return self.score(sample)

    def single_turn_score(self, sample: Any, callbacks: Any = None) -> float:
        return self.score(sample)

    async def single_turn_ascore(
        self, sample: Any, callbacks: Any = None, timeout: Any = None
    ) -> float:
        return self.score(sample)

    async def _single_turn_ascore(self, sample: Any, callbacks: Any = None) -> float:
        return self.score(sample)


__all__ = [
    "RECEIPT_KEY",
    "ReceiptVerificationMetric",
    "assert_valid_receipt",
    "check_receipt",
    "resolve_receipt",
]
