# SPDX-License-Identifier: Apache-2.0
"""Pure analysis helpers for multi-pass reproducibility scoring (no model calls).

A *pass* is one recorded model answer for one prompt. For each prompt the eval
records `passes` answers and compares them byte for byte through their SHA-256
digests. Receipt checks reuse the public `inspect-idemcore` verifier (which in
turn uses the public `idemcore` SDK verifier), so this package does not
re-implement any signature or hash rule.
"""
from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

SUITE_VERSION = "v1"
DEFAULT_PASSES = 5
MIN_PASSES = 2
RECEIPT_POLICIES = ("auto", "required", "off")

# Receipt status values recorded per pass.
R_VERIFIED = "verified"
R_INVALID = "invalid"
R_MISSING = "missing"
R_UNVERIFIABLE = "unverifiable"  # a receipt is present but no verifier is installed
R_NOT_APPLICABLE = "not_applicable"  # receipt checks disabled, or provider returned no receipts


def sha256_text(text: str) -> str:
    """SHA-256 hex digest of the UTF-8 bytes of `text`, with no normalisation."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def divergence_offset(a: bytes, b: bytes) -> int:
    """Index of the earliest differing byte; if one is a prefix of the other, the shorter length."""
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


@dataclass
class PassRecord:
    index: int
    completion: str
    digest: str
    stop_reason: str | None = None
    receipt: dict[str, Any] | None = None
    receipt_id: str | None = None
    disclosure: dict[str, Any] | None = None
    receipt_status: str = R_NOT_APPLICABLE
    receipt_errors: list[str] = field(default_factory=list)

    def to_json(self, include_text: bool = True) -> dict[str, Any]:
        out: dict[str, Any] = {
            "pass": self.index,
            "sha256": self.digest,
            "bytes": len(self.completion.encode("utf-8")),
            "stop_reason": self.stop_reason,
            "receipt_id": self.receipt_id,
            "receipt_status": self.receipt_status,
        }
        if self.receipt_errors:
            out["receipt_errors"] = list(self.receipt_errors)
        if include_text:
            out["completion"] = self.completion
        return out


def extract_receipt(metadata: Mapping[str, Any] | None) -> tuple[dict[str, Any] | None, str | None, dict[str, Any] | None]:
    """Read the receipt that `inspect-idemcore` attaches at `ModelOutput.metadata["idemcore"]`.

    Returns (receipt, receipt_id, disclosure). Any element is None when absent.
    """
    if not isinstance(metadata, Mapping):
        return None, None, None
    block = metadata.get("idemcore")
    if not isinstance(block, Mapping):
        return None, None, None
    receipt = block.get("receipt")
    rid = block.get("receipt_id")
    disc = block.get("disclosure")
    return (
        dict(receipt) if isinstance(receipt, Mapping) else None,
        str(rid) if rid is not None else (str(receipt.get("receipt_id")) if isinstance(receipt, Mapping) and receipt.get("receipt_id") else None),
        dict(disc) if isinstance(disc, Mapping) else None,
    )


Verifier = Callable[[Mapping[str, Any]], tuple[bool, list[str]]]


def default_verifier(keys: Any = None, check_disclosure: bool = False) -> Verifier | None:
    """Return a verifier backed by `inspect_idemcore.verify_record`, or None if not installed."""
    try:
        from inspect_idemcore import verify_record  # type: ignore
    except ImportError:  # pragma: no cover - depends on the environment
        return None

    def _verify(record: Mapping[str, Any]) -> tuple[bool, list[str]]:
        outcome = verify_record(record, keys=keys)
        return bool(outcome.ok), list(outcome.errors)

    _verify.check_disclosure = check_disclosure  # type: ignore[attr-defined]
    return _verify


def classify_receipts(
    records: Sequence[PassRecord],
    *,
    policy: str = "auto",
    verifier: Verifier | None = None,
    messages: Sequence[Mapping[str, Any]] | None = None,
    check_disclosure: bool = False,
) -> str:
    """Set `receipt_status` on every pass and return the receipt mode for the sample.

    Modes: `checked` (receipts are scored), `not_applicable` (no receipts and policy
    `auto`, or policy `off`).
    """
    if policy not in RECEIPT_POLICIES:
        raise ValueError(f"receipt_policy must be one of {RECEIPT_POLICIES}, got {policy!r}")
    any_receipt = any(r.receipt is not None for r in records)
    if policy == "off" or (policy == "auto" and not any_receipt):
        for r in records:
            r.receipt_status = R_NOT_APPLICABLE
        return "not_applicable"

    for r in records:
        if r.receipt is None:
            r.receipt_status = R_MISSING
            r.receipt_errors = ["no receipt returned for this pass"]
            continue
        if verifier is None:
            r.receipt_status = R_UNVERIFIABLE
            r.receipt_errors = ["receipt present but no verifier installed (install inspect-idemcore)"]
            continue
        rec: dict[str, Any] = {"receipt_id": r.receipt_id, "receipt": r.receipt}
        if check_disclosure and r.disclosure is not None and messages is not None:
            rec["disclosure"] = {
                "messages": list(messages),
                "salt": r.disclosure.get("salt"),
                "output_token_ids": r.disclosure.get("output_token_ids"),
                "output_text": r.completion,
            }
        try:
            ok, errors = verifier(rec)
        except Exception as e:  # noqa: BLE001 - a malformed receipt must be reported, not crash the eval
            ok, errors = False, [f"verifier error: {type(e).__name__}: {e}"]
        r.receipt_status = R_VERIFIED if ok else R_INVALID
        r.receipt_errors = [] if ok else list(errors)
    return "checked"


def analyse_sample(records: Sequence[PassRecord], receipt_mode: str) -> dict[str, Any]:
    """Per-sample result: bit-exact verdict, digest table and divergence diagnostics."""
    if len(records) < MIN_PASSES:
        raise ValueError(f"need at least {MIN_PASSES} passes, got {len(records)}")
    ref = records[0]
    ref_bytes = ref.completion.encode("utf-8")
    digests = [r.digest for r in records]
    bit_exact = all(r.completion == ref.completion for r in records)
    divergences = []
    for r in records[1:]:
        if r.completion != ref.completion:
            b = r.completion.encode("utf-8")
            divergences.append({
                "pass": r.index,
                "reference_pass": ref.index,
                "diff_byte_offset": divergence_offset(ref_bytes, b),
                "reference_bytes": len(ref_bytes),
                "pass_bytes": len(b),
                "reference_sha256": ref.digest,
                "pass_sha256": r.digest,
            })
    statuses = [r.receipt_status for r in records]
    if receipt_mode == "checked":
        receipts_ok: bool | None = all(s == R_VERIFIED for s in statuses)
    else:
        receipts_ok = None
    return {
        "passes": len(records),
        "bit_exact": bit_exact,
        "distinct_digests": len(set(digests)),
        "reference_sha256": ref.digest,
        "digest_table": [r.to_json() for r in records],
        "divergences": divergences,
        "receipt_mode": receipt_mode,
        "receipts_all_verified": receipts_ok,
        "receipt_status_counts": {s: statuses.count(s) for s in sorted(set(statuses))},
    }
