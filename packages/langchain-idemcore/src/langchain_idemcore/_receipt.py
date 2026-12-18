"""Build a JSON-serializable receipt payload from an Idemcore ChatResult."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from idemcore import ChatResult


def receipt_payload(result: ChatResult, tool_result: Any = None) -> dict[str, Any]:
    """Fields stored on LangChain ``response_metadata`` / ``llm_output``.

    For requests sent with tools, ``prompt_messages`` (the exact prompt the
    model saw, including the tool definitions) and ``output_token_ids`` are
    added so the receipt can be checked offline.
    """
    usage = dict(result.usage) if result.usage else {}
    payload = {
        "receipt_id": result.receipt_id,
        "receipt": result.receipt,
        "idemcore_receipt": result.receipt,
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


def extract_receipt_payload(source: Any) -> dict[str, Any] | None:
    """Pull a receipt payload out of a LangChain or Idemcore object."""
    if source is None:
        return None
    if isinstance(source, ChatResult):
        return receipt_payload(source)
    if isinstance(source, Mapping):
        if "receipt" in source and "receipt_id" in source:
            return dict(source)
        if "receipt_id" in source and "receipt_version" in source:
            return {"receipt_id": source["receipt_id"], "receipt": dict(source)}
        meta = source.get("response_metadata") or source.get("llm_output") or source.get("idemcore")
        if meta:
            return extract_receipt_payload(meta)
        inner = source.get("receipt") or source.get("idemcore_receipt")
        if isinstance(inner, Mapping):
            return {
                "receipt_id": source.get("receipt_id") or inner.get("receipt_id"),
                "receipt": dict(inner),
                "salt": source.get("salt"),
                "privacy": source.get("privacy") or inner.get("privacy"),
                "model": source.get("model") or inner.get("model_id"),
                "finish_reason": source.get("finish_reason"),
                "id": source.get("id"),
                "usage": source.get("usage") or {},
                **({"prompt_messages": source["prompt_messages"]} if source.get("prompt_messages") else {}),
                **({"output_token_ids": source["output_token_ids"]} if source.get("output_token_ids") is not None else {}),
            }
        return None
    meta = getattr(source, "response_metadata", None)
    if meta:
        found = extract_receipt_payload(meta)
        if found:
            return found
    llm_output = getattr(source, "llm_output", None)
    if llm_output:
        found = extract_receipt_payload(llm_output)
        if found:
            return found
    generations = getattr(source, "generations", None)
    if generations:
        lead = generations[0]
        # ChatResult.generations is list[ChatGeneration] or list[list[...]]
        candidate = lead[0] if isinstance(lead, list) and lead else lead
        message = getattr(candidate, "message", None)
        if message is not None:
            return extract_receipt_payload(message)
        info = getattr(candidate, "generation_info", None)
        if info:
            return extract_receipt_payload(info)
    return None
