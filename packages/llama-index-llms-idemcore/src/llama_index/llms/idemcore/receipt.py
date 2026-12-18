"""Build a JSON-serializable receipt payload from an Idemcore ChatResult."""
from __future__ import annotations

from typing import Any, Dict, Optional

from idemcore import ChatResult


def receipt_payload(result: ChatResult, tool_result: Any = None) -> Dict[str, Any]:
    """Receipt fields for ``additional_kwargs``.

    For requests sent with tools, ``prompt_messages`` (the exact prompt the
    model saw, including the tool definitions) and ``output_token_ids`` are
    added so the receipt can be checked offline.
    """
    usage = dict(result.usage) if result.usage else {}
    payload = {
        "receipt_id": result.receipt_id,
        "receipt": result.receipt,
        "salt": result.salt,
        "privacy": result.privacy,
        "model": result.model,
        "finish_reason": result.finish_reason,
        "id": result.id,
        "usage": usage,
    }
    if tool_result is not None:
        if tool_result.prompt_messages:
            payload["prompt_messages"] = tool_result.prompt_messages
        if tool_result.output_token_ids is not None:
            payload["output_token_ids"] = tool_result.output_token_ids
    return payload


def _extras(source: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if source.get("prompt_messages"):
        out["prompt_messages"] = source["prompt_messages"]
    if source.get("output_token_ids") is not None:
        out["output_token_ids"] = source["output_token_ids"]
    return out


def extract_receipt_payload(source: Any) -> Optional[Dict[str, Any]]:
    if source is None:
        return None
    if isinstance(source, ChatResult):
        return receipt_payload(source)
    if isinstance(source, dict):
        if "receipt" in source and isinstance(source["receipt"], dict):
            return {
                "receipt_id": source.get("receipt_id") or source["receipt"].get("receipt_id"),
                "receipt": dict(source["receipt"]),
                "salt": source.get("salt"),
                "privacy": source.get("privacy"),
                "model": source.get("model"),
                "finish_reason": source.get("finish_reason"),
                "id": source.get("id"),
                "usage": source.get("usage") or {},
                **_extras(source),
            }
        inner = source.get("idemcore")
        if inner:
            return extract_receipt_payload(inner)
        return None
    additional = getattr(source, "additional_kwargs", None)
    if additional:
        found = extract_receipt_payload(additional)
        if found:
            return found
    message = getattr(source, "message", None)
    if message is not None:
        found = extract_receipt_payload(message)
        if found:
            return found
        found = extract_receipt_payload(getattr(message, "additional_kwargs", None))
        if found:
            return found
    raw = getattr(source, "raw", None)
    if isinstance(raw, dict) and "idemcore_receipt" in raw:
        receipt = raw["idemcore_receipt"]
        return {
            "receipt_id": receipt.get("receipt_id"),
            "receipt": dict(receipt),
            "salt": raw.get("idemcore_salt"),
            "privacy": receipt.get("privacy"),
            "model": raw.get("model"),
            "finish_reason": None,
            "id": raw.get("id"),
            "usage": raw.get("usage") or {},
            **_extras({"prompt_messages": (raw.get("idemcore") or {}).get("prompt_messages"),
                       "output_token_ids": ((raw.get("idemcore") or {}).get("disclosure") or {}).get("output_token_ids")}),
        }
    return None
