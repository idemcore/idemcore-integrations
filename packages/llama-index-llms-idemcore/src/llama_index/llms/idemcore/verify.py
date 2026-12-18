"""Verify receipts attached to LlamaIndex responses.

Uses ``idemcore.verify_receipt`` for the signed receipt. When a format v2 public
token log is supplied and the open ``idemcore-verify`` 0.4.0 or later is installed
(``pip install "llama-index-llms-idemcore[verify]"``), the log is also checked on
its own (``parse_log`` + ``check_log``).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence

from idemcore import VerificationResult, verify_receipt

from .receipt import extract_receipt_payload


@dataclass
class VerificationBundle:
    ok: bool
    receipt: Dict[str, Any]
    receipt_id: str
    verification: VerificationResult
    log_ok: Optional[bool] = None
    log_errors: List[str] = field(default_factory=list)
    log_details: Dict[str, Any] = field(default_factory=dict)

    def __bool__(self) -> bool:
        return self.ok


def verify_llamaindex_receipt(
    source: Any,
    *,
    log_text: Optional[str] = None,
    messages: Optional[Sequence[Mapping[str, Any]]] = None,
    salt: Optional[str] = None,
    output_text: Optional[str] = None,
    output_token_ids: Optional[Sequence[int]] = None,
    keys: Any = None,
    check_signature: bool = True,
    check_public_log: bool = True,
) -> VerificationBundle:
    """Verify a receipt taken from a LlamaIndex ChatResponse, CompletionResponse, or payload."""
    payload = extract_receipt_payload(source)
    if not payload or not payload.get("receipt"):
        raise ValueError("No Idemcore receipt found on the given object.")
    receipt = dict(payload["receipt"])
    receipt_id = payload.get("receipt_id") or receipt.get("receipt_id") or ""
    if salt is None:
        salt = payload.get("salt")
    if messages is None and payload.get("prompt_messages"):
        # Requests sent with tools: the receipt commits to the rendered prompt.
        messages = list(payload["prompt_messages"])
    if output_token_ids is None and payload.get("output_token_ids") is not None:
        output_token_ids = list(payload["output_token_ids"])
    message = getattr(source, "message", None)
    has_tool_calls = bool((getattr(message, "additional_kwargs", None) or {}).get("tool_calls"))
    if output_text is None and not has_tool_calls:
        # A tool-call answer commits to the raw model output, not to the parsed
        # content; it is checked through output_token_ids instead.
        text = getattr(source, "text", None)
        if isinstance(text, str) and text:
            output_text = text
        else:
            message = getattr(source, "message", None)
            content = getattr(message, "content", None)
            if isinstance(content, str) and content:
                output_text = content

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

    log_ok: Optional[bool] = None
    log_errors: List[str] = []
    log_details: Dict[str, Any] = {}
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
