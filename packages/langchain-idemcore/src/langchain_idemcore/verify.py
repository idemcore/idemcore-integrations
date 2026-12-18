"""Verify receipts attached to LangChain results.

Full receipt checks (signature, token-log chain when a log is provided, and
prompt/answer commitments) use ``idemcore.verify_receipt``. When a format v2
public token log is supplied and the open ``idemcore-verify`` 0.4.0 or later is
installed (``pip install "langchain-idemcore[verify]"``), the log is also checked
on its own (``parse_log`` + ``check_log``).
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from idemcore import VerificationResult, verify_receipt

from ._receipt import extract_receipt_payload


@dataclass
class VerificationBundle:
    """Combined result of receipt verification and an optional public-log check."""

    ok: bool
    receipt: dict[str, Any]
    receipt_id: str
    verification: VerificationResult
    log_ok: bool | None = None
    log_errors: list[str] = field(default_factory=list)
    log_details: dict[str, Any] = field(default_factory=dict)

    def __bool__(self) -> bool:
        return self.ok


def verify_langchain_receipt(
    source: Any,
    *,
    log_text: str | None = None,
    messages: Sequence[Mapping[str, Any]] | None = None,
    salt: str | None = None,
    output_text: str | None = None,
    output_token_ids: Sequence[int] | None = None,
    keys: Any = None,
    check_signature: bool = True,
    check_public_log: bool = True,
) -> VerificationBundle:
    """Verify a receipt taken from a LangChain message, ChatResult, or payload dict.

    Parameters
    ----------
    source:
        An ``AIMessage``, LangChain ``ChatResult`` / ``LLMResult``, an Idemcore
        ``ChatResult``, or a mapping that contains ``receipt`` / ``receipt_id``.
    log_text:
        Public token log text. Enables the L2 chain check inside
        ``idemcore.verify_receipt`` and, when ``check_public_log`` is true, a
        standalone ``idemcore-verify`` log check.
    messages, salt, output_text, output_token_ids:
        Disclosure values used to confirm the receipt commits to this prompt
        and answer. When omitted, values stored on ``source`` are used if present.
    """
    payload = extract_receipt_payload(source)
    if not payload or not payload.get("receipt"):
        raise ValueError("No Idemcore receipt found on the given object.")
    receipt = dict(payload["receipt"])
    receipt_id = payload.get("receipt_id") or receipt.get("receipt_id") or ""
    if salt is None:
        salt = payload.get("salt")
    if output_text is None and not getattr(source, "tool_calls", None):
        # A tool-call answer commits to the raw model output, not to the
        # parsed content; it is checked through output_token_ids instead.
        content = getattr(source, "content", None)
        if isinstance(content, str) and content:
            output_text = content
    if messages is None and payload.get("prompt_messages"):
        # Requests sent with tools: the receipt commits to the rendered prompt.
        messages = list(payload["prompt_messages"])
    if messages is None:
        # ChatResult (SDK) keeps the exact messages that were sent.
        maybe = getattr(source, "messages", None)
        if maybe:
            messages = list(maybe)
    if output_token_ids is None and payload.get("output_token_ids") is not None:
        output_token_ids = list(payload["output_token_ids"])

    verification = verify_receipt(
        receipt,
        keys=keys,
        log_text=log_text,
        messages=messages,
        salt=salt,
        output_token_ids=output_token_ids,
        output_text=output_text,
        check_signature=check_signature,
    )

    log_ok: bool | None = None
    log_errors: list[str] = []
    log_details: dict[str, Any] = {}
    if log_text and check_public_log:
        log_ok, log_errors, log_details = _open_log_check(log_text)

    ok = bool(verification.ok) and (log_ok is not False)
    return VerificationBundle(
        ok=ok,
        receipt=receipt,
        receipt_id=receipt_id,
        verification=verification,
        log_ok=log_ok,
        log_errors=log_errors,
        log_details=log_details,
    )


def _open_log_check(log_text: str):
    """Standalone check of a format v2 log (``FORMAT idemcore-log/v2``) with the open
    verifier ``idemcore-verify`` 0.4.0 or later, when it is installed (optional extra
    ``[verify]``). Logs in the earlier format are checked by ``idemcore.verify_receipt``
    (L2, SHA-256 chain digest) only."""
    first = next((ln.strip() for ln in log_text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")), "")
    if not first.startswith("FORMAT idemcore-log/v2"):
        return None, [], {"skipped": "earlier log format: checked by idemcore.verify_receipt (L2)"}
    try:
        from idemcore_verify.core import check_log, parse_log
    except ImportError:
        return None, [], {"skipped": "install idemcore-verify>=0.4.0 to check format v2 logs"}
    parsed = parse_log("<memory>", lines=log_text.splitlines())
    checked = check_log(parsed)
    ok = bool(checked.ok) and not parsed.errors
    errors = list(dict.fromkeys(list(parsed.errors) + list(checked.errors)))
    details = {"n_positions": checked.n_positions, "chain_claimed": checked.chain_claimed,
               "chain_recomputed": checked.chain_recomputed}
    return ok, errors, details
