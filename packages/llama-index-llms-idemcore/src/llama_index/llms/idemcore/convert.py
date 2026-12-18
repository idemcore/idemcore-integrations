"""Convert LlamaIndex chat messages to the Idemcore message list."""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Sequence

from llama_index.core.base.llms.types import ChatMessage, MessageRole, TextBlock


class UnsupportedMessageError(ValueError):
    """Raised when a message cannot be sent to the Idemcore chat API."""


_ROLE_MAP = {
    MessageRole.SYSTEM: "system",
    MessageRole.DEVELOPER: "system",
    MessageRole.USER: "user",
    MessageRole.ASSISTANT: "assistant",
    MessageRole.CHATBOT: "assistant",
    MessageRole.MODEL: "assistant",
}


def _text_of(message: ChatMessage) -> str:
    if message.content is not None and isinstance(message.content, str):
        # Prefer the concatenated text when it is already a string.
        content = message.content
        if content:
            return content
    parts: List[str] = []
    for block in message.blocks or []:
        btype = getattr(block, "block_type", None)
        if isinstance(block, TextBlock) or btype == "text":
            parts.append(getattr(block, "text", "") or "")
        elif btype == "tool_call":
            continue  # sent as tool_calls, see _tool_calls_of
        else:
            raise UnsupportedMessageError(
                "Idemcore chat accepts text messages only; multimodal content is not supported."
            )
    return "".join(parts)


def _openai_call(call_id: Optional[str], name: str, args: Any) -> Dict[str, Any]:
    arguments = args if isinstance(args, str) else json.dumps(args or {}, ensure_ascii=False, separators=(",", ":"))
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}


def _tool_calls_of(message: ChatMessage) -> List[Dict[str, Any]]:
    raw = (message.additional_kwargs or {}).get("tool_calls") or []
    calls: List[Dict[str, Any]] = []
    for c in raw:
        if isinstance(c, dict):
            fn = c.get("function") or {}
            calls.append(_openai_call(c.get("id"), fn.get("name") or "", fn.get("arguments")))
        else:  # OpenAI SDK objects
            fn = getattr(c, "function", None)
            calls.append(_openai_call(getattr(c, "id", None), getattr(fn, "name", ""), getattr(fn, "arguments", "")))
    if not calls:
        for block in message.blocks or []:
            if getattr(block, "block_type", None) == "tool_call":
                calls.append(_openai_call(block.tool_call_id, block.tool_name, block.tool_kwargs))
    return calls


def messages_to_idemcore(messages: Sequence[ChatMessage]) -> List[dict]:
    """Map LlamaIndex messages to Idemcore chat messages.

    Assistant messages keep their tool calls (``additional_kwargs["tool_calls"]``
    or tool-call blocks) in the OpenAI format, and ``MessageRole.TOOL`` messages
    become ``{role: "tool", tool_call_id, content}``.
    """
    out: List[dict] = []
    for msg in messages:
        role = msg.role if isinstance(msg.role, MessageRole) else MessageRole(str(msg.role))
        if role == MessageRole.TOOL:
            tool_call_id = (msg.additional_kwargs or {}).get("tool_call_id")
            if not tool_call_id:
                raise UnsupportedMessageError("Tool messages need additional_kwargs['tool_call_id'].")
            out.append({"role": "tool", "tool_call_id": tool_call_id, "content": _text_of(msg)})
            continue
        mapped = _ROLE_MAP.get(role)
        if mapped is None:
            raise UnsupportedMessageError(
                f"Idemcore chat does not accept {role} messages (function roles are not supported)."
            )
        text = _text_of(msg)
        calls = _tool_calls_of(msg) if mapped == "assistant" else []
        if calls:
            out.append({"role": "assistant", "content": text or None, "tool_calls": calls})
            continue
        out.append({"role": mapped, "content": text})
    if not (1 <= len(out) <= 64):
        raise ValueError("Idemcore chat requires between 1 and 64 messages.")
    return out


def needs_tool_transport(messages: Sequence[dict]) -> bool:
    """True when the message list uses tool roles or assistant tool calls."""
    return any(m.get("role") == "tool" or m.get("tool_calls") for m in messages)
