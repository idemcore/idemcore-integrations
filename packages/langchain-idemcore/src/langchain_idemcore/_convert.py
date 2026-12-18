"""Convert LangChain messages to the Idemcore chat message list."""
from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)


class UnsupportedMessageError(ValueError):
    """Raised when a message cannot be sent to the Idemcore chat API."""


def _content_to_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                btype = block.get("type")
                if btype in (None, "text") and "text" in block:
                    parts.append(str(block["text"]))
                elif btype in ("image", "image_url", "file", "audio", "video", "media"):
                    raise UnsupportedMessageError(
                        "Idemcore chat accepts text messages only; multimodal content is not supported."
                    )
                else:
                    raise UnsupportedMessageError(
                        f"Unsupported LangChain content block type: {btype!r}."
                    )
            else:
                text = getattr(block, "text", None)
                if isinstance(text, str):
                    parts.append(text)
                else:
                    raise UnsupportedMessageError(
                        "Idemcore chat accepts text messages only."
                    )
        return "".join(parts)
    return str(content)


def _tool_call_to_openai(call: Any) -> dict[str, Any]:
    args = call.get("args") if isinstance(call, dict) else getattr(call, "args", None)
    name = call.get("name") if isinstance(call, dict) else getattr(call, "name", None)
    cid = call.get("id") if isinstance(call, dict) else getattr(call, "id", None)
    if isinstance(args, str):
        arguments = args
    else:
        arguments = json.dumps(args or {}, ensure_ascii=False, separators=(",", ":"))
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": arguments}}


def messages_to_idemcore(messages: Sequence[BaseMessage]) -> list[dict]:
    """Map LangChain messages to Idemcore chat messages.

    ``system``, ``user`` and ``assistant`` text messages map to
    ``{role, content}``. An ``AIMessage`` with ``tool_calls`` keeps them in the
    OpenAI format, and a ``ToolMessage`` becomes ``{role: "tool",
    tool_call_id, content}``.
    """
    out: list[dict] = []
    for msg in messages:
        typ = getattr(msg, "type", None)
        if isinstance(msg, ToolMessage) or typ == "tool":
            tool_call_id = getattr(msg, "tool_call_id", None)
            if not tool_call_id:
                raise UnsupportedMessageError("ToolMessage needs a tool_call_id.")
            content = msg.content
            if not isinstance(content, str):
                try:
                    content = _content_to_text(content)
                except UnsupportedMessageError:
                    content = json.dumps(content, ensure_ascii=False)
            out.append({"role": "tool", "tool_call_id": tool_call_id, "content": content})
            continue
        if isinstance(msg, SystemMessage) or typ == "system":
            role = "system"
        elif isinstance(msg, HumanMessage) or typ == "human":
            role = "user"
        elif isinstance(msg, AIMessage) or typ == "ai":
            role = "assistant"
        else:
            raise UnsupportedMessageError(
                f"Idemcore chat does not accept {type(msg).__name__} messages "
                "(function/multimodal roles are not supported)."
            )
        text = _content_to_text(msg.content)
        tool_calls = getattr(msg, "tool_calls", None) if role == "assistant" else None
        if tool_calls:
            out.append({
                "role": "assistant",
                "content": text or None,
                "tool_calls": [_tool_call_to_openai(c) for c in tool_calls],
            })
            continue
        out.append({"role": role, "content": text})
    if not (1 <= len(out) <= 64):
        raise ValueError("Idemcore chat requires between 1 and 64 messages.")
    return out


def needs_tool_transport(messages: Sequence[dict]) -> bool:
    """True when the message list uses tool roles or assistant tool calls."""
    return any(m.get("role") == "tool" or m.get("tool_calls") for m in messages)
