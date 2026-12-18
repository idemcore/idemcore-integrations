"""Weave-compatible evaluation scorer for Idemcore signed receipts."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from .receipts import ReceiptVerificationResult, compute_receipt_sha256, verify_receipt
from .recording import (
    KEY_RECEIPT_KEY_ID,
    KEY_RECEIPT_PRESENT,
    KEY_RECEIPT_REASON,
    KEY_RECEIPT_SHA256,
    KEY_RECEIPT_VERIFIED,
    SCORE_RECEIPT_VERIFIED,
    _sanitize_str,
    _secret_scrubber,
    sanitize_metadata,
)

_RECEIPT_KEYS = ("idemcore_receipt", "receipt")


def _receipt_from(value: Any) -> dict[str, Any] | None:
    """Find a receipt inside a model output, a result object, or a receipt mapping."""
    if value is None:
        return None
    for attr in ("receipt",):
        candidate = getattr(value, attr, None)
        if isinstance(candidate, Mapping):
            return dict(candidate)
    if not isinstance(value, Mapping):
        return None
    for key in _RECEIPT_KEYS:
        candidate = value.get(key)
        if isinstance(candidate, Mapping):
            return dict(candidate)
    nested = value.get("idemcore")
    if isinstance(nested, Mapping) and isinstance(nested.get("receipt"), Mapping):
        return dict(nested["receipt"])
    if "signature" in value or "sig" in value:
        return dict(value)
    return None


class IdemcoreReceiptScorer:
    """Weave-compatible evaluation scorer for Idemcore signed receipts.

    Works offline without the weave SDK and follows the Weave Scorer convention:
    score(*, output, **kwargs) returns a dict with idemcore_receipt_verified set
    to 1.0 when the receipt verifies and 0.0 when it is missing, malformed, or
    tampered, plus non-sensitive receipt fields. Calling the scorer directly
    forwards to score(). summarize(score_rows) aggregates score rows.
    """

    def __init__(
        self,
        *,
        public_key: Any = None,
        receipt_key: str | None = None,
        name: str = SCORE_RECEIPT_VERIFIED,
    ) -> None:
        self.public_key = public_key
        self.receipt_key = receipt_key
        self.name = name

    def _find(
        self,
        output: Any,
        model_output: Any,
        kwargs: Mapping[str, Any],
    ) -> dict[str, Any] | None:
        candidates: list[Any] = []
        if self.receipt_key:
            for source in (kwargs, output, model_output):
                if isinstance(source, Mapping) and self.receipt_key in source:
                    candidates.append(
                        {
                            self.receipt_key: source[self.receipt_key],
                            "receipt": source[self.receipt_key],
                        }
                    )
        candidates.extend([kwargs.get("receipt"), output, model_output])
        for candidate in candidates:
            found = _receipt_from(candidate)
            if found is not None:
                return found
            if isinstance(candidate, Mapping) and self.receipt_key:
                inner = candidate.get(self.receipt_key)
                if isinstance(inner, Mapping):
                    return dict(inner)
        return None

    def score(
        self,
        *,
        output: Any = None,
        target: Any = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Score one model output and return idemcore_receipt_verified (1.0 or 0.0)."""
        receipt = self._find(output, kwargs.get("model_output"), kwargs)
        expected = None
        for source in (kwargs, output):
            if isinstance(source, Mapping):
                value = source.get("receipt_sha256")
                if isinstance(value, str) and value.strip():
                    expected = value.strip().lower()
                    break
        if receipt is None and isinstance(output, Mapping):
            value = output.get("receipt_sha256")
            if isinstance(value, str) and value.strip() and expected is None:
                expected = value.strip().lower()
        ver: ReceiptVerificationResult = verify_receipt(
            receipt,
            public_key=self.public_key,
            expected_sha256=expected if receipt else None,
        )
        present = isinstance(receipt, Mapping) and bool(receipt)
        scrub = _secret_scrubber(receipt)
        digest = ver.receipt_sha256
        if digest is None and present:
            digest = compute_receipt_sha256(receipt)  # type: ignore[arg-type]
        result: dict[str, Any] = {
            SCORE_RECEIPT_VERIFIED: 1.0 if ver.valid else 0.0,
            KEY_RECEIPT_PRESENT: present,
            KEY_RECEIPT_SHA256: _sanitize_str(str(digest), scrub) if present and digest else "",
            KEY_RECEIPT_VERIFIED: bool(ver.valid),
            KEY_RECEIPT_KEY_ID: (
                _sanitize_str(str(ver.key_id), scrub) if present and ver.key_id else ""
            ),
        }
        if not ver.valid:
            result[KEY_RECEIPT_REASON] = _sanitize_str(str(ver.reason), scrub)
        cleaned = sanitize_metadata(result, drop_signature=True, scrub=scrub)
        return cleaned if isinstance(cleaned, dict) else result

    def __call__(self, output: Any = None, **kwargs: Any) -> dict[str, Any]:
        """Allow the scorer to be used as a plain callable."""
        if "output" in kwargs and output is None:
            output = kwargs.pop("output")
        return self.score(output=output, **kwargs)

    @staticmethod
    def summarize(score_rows: Iterable[Mapping[str, Any]] | None) -> dict[str, Any]:
        """Summarize score rows into verified count, total count, and mean score."""
        rows = [row for row in (score_rows or []) if isinstance(row, Mapping)]
        values: list[float] = []
        for row in rows:
            value = row.get(SCORE_RECEIPT_VERIFIED)
            if isinstance(value, Mapping):
                value = value.get("mean")
            if isinstance(value, bool):
                values.append(1.0 if value else 0.0)
            elif isinstance(value, (int, float)):
                values.append(float(value))
        total = len(values)
        verified = sum(1 for v in values if v >= 1.0)
        return {
            SCORE_RECEIPT_VERIFIED: {
                "mean": (sum(values) / total) if total else 0.0,
                "verified": verified,
                "total": total,
            }
        }


__all__ = ["IdemcoreReceiptScorer"]
