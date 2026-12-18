"""Tool-calling transport for the Idemcore chat API.

The public ``idemcore`` SDK (0.3.x) sends text-only ``{role, content}``
messages. Tool calling needs ``tools`` / ``tool_choice`` in the request,
assistant messages with ``tool_calls`` and ``role: "tool"`` messages, so this
module builds that request itself and reuses the SDK transport (auth, error
mapping, SSE parsing and the typed :class:`idemcore.ChatResult`). Requests
without tools still go through the plain SDK ``chat`` / ``chat_stream`` calls.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence

from idemcore import ChatResult, InvalidRequestError
from idemcore.client import ChatStream, _chat_body, _chat_result

_ROLES = ("system", "user", "assistant", "tool")


def normalize_tool_choice(tool_choice: Any) -> Any:
    """Map common spellings to the OpenAI-standard ``tool_choice`` value."""
    if tool_choice is None:
        return None
    if tool_choice is True or tool_choice == "any":
        return "required"
    if isinstance(tool_choice, str):
        if tool_choice in ("auto", "none", "required"):
            return tool_choice
        return {"type": "function", "function": {"name": tool_choice}}
    if isinstance(tool_choice, Mapping):
        if tool_choice.get("type") == "function" and isinstance(tool_choice.get("function"), Mapping):
            return {"type": "function", "function": {"name": tool_choice["function"]["name"]}}
        if "name" in tool_choice:
            return {"type": "function", "function": {"name": tool_choice["name"]}}
    raise InvalidRequestError(
        f"Unsupported tool_choice {tool_choice!r}: use 'auto', 'none', 'required' or a function name.",
        type="invalid_request_error",
    )


def build_body(
    messages: List[Dict[str, Any]],
    *,
    tools: Optional[Sequence[Mapping[str, Any]]] = None,
    tool_choice: Any = None,
    model: Optional[str] = None,
    max_tokens: Optional[int] = None,
    privacy: Optional[str] = None,
    temperature: Optional[float] = None,
    stream: bool = False,
) -> Dict[str, Any]:
    for m in messages:
        if m.get("role") not in _ROLES:
            raise InvalidRequestError(f"Unsupported message role {m.get('role')!r}.", type="invalid_request_error")
    # The SDK validates model, max_tokens, privacy, temperature and the message count.
    body = _chat_body(messages, model=model, max_tokens=max_tokens, privacy=privacy,  # type: ignore[arg-type]
                      temperature=temperature, stream=stream)
    if tools:
        body["tools"] = [dict(t) for t in tools]
    choice = normalize_tool_choice(tool_choice)
    if choice is not None:
        body["tool_choice"] = choice
    return body


def _disclosure(raw: Mapping[str, Any]) -> Dict[str, Any]:
    idem = raw.get("idemcore") or {}
    disc = idem.get("disclosure") or {}
    out: Dict[str, Any] = {}
    if idem.get("prompt_messages"):
        out["prompt_messages"] = list(idem["prompt_messages"])
    if disc.get("output_token_ids") is not None:
        out["output_token_ids"] = list(disc["output_token_ids"])
    return out


@dataclass
class ToolChatResult:
    """A :class:`idemcore.ChatResult` plus the tool calls and disclosure data."""

    result: ChatResult
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    prompt_messages: Optional[List[Dict[str, Any]]] = None
    output_token_ids: Optional[List[int]] = None

    @property
    def finish_reason(self) -> Optional[str]:
        return self.result.finish_reason


def _from_response(data: Dict[str, Any], messages: List[Dict[str, Any]], headers: Mapping[str, str]) -> ToolChatResult:
    result = _chat_result(data, messages, headers)  # type: ignore[arg-type]
    choice = (data.get("choices") or [{}])[0]
    calls = list(((choice.get("message") or {}).get("tool_calls")) or [])
    disc = _disclosure(data)
    return ToolChatResult(result, calls, disc.get("prompt_messages"), disc.get("output_token_ids"))


def tool_chat(client: Any, messages: List[Dict[str, Any]], **kw: Any) -> ToolChatResult:
    """Non-streaming ``POST /v1/chat/completions`` with tools."""
    body = build_body(messages, stream=False, **kw)
    data, headers = client._request("POST", "/v1/chat/completions", body=body)
    return _from_response(data, messages, headers)


class ToolChatStream:
    """Iterate ``("text", str)`` and ``("tool_call", dict)`` events.

    Each ``tool_call`` event is an OpenAI delta: ``{index, id?, name?, arguments?}``.
    After the iterator ends, :attr:`result` holds the final :class:`ToolChatResult`
    with the signed receipt and the merged tool calls.
    """

    def __init__(self, stream: ChatStream, messages: List[Dict[str, Any]]):
        self._stream = stream
        self._messages = messages
        self._calls: Dict[int, Dict[str, Any]] = {}
        self.result: Optional[ToolChatResult] = None

    def close(self) -> None:
        self._stream.close()

    def __iter__(self) -> Iterator[tuple]:
        for chunk in self._stream:
            if chunk.delta:
                yield ("text", chunk.delta)
            choices = (chunk.raw or {}).get("choices") or []
            delta = (choices[0].get("delta") if choices else None) or {}
            for tc in delta.get("tool_calls") or []:
                idx = int(tc.get("index", len(self._calls)))
                fn = tc.get("function") or {}
                ev = {"index": idx, "id": tc.get("id"), "name": fn.get("name"), "arguments": fn.get("arguments") or ""}
                slot = self._calls.setdefault(idx, {"id": None, "type": "function", "function": {"name": "", "arguments": ""}})
                if ev["id"]:
                    slot["id"] = ev["id"]
                if ev["name"]:
                    slot["function"]["name"] += ev["name"]
                slot["function"]["arguments"] += ev["arguments"]
                yield ("tool_call", ev)
        res = self._stream.result
        if res is None:
            raise RuntimeError("Idemcore stream ended without a signed receipt.")
        disc = _disclosure(res.raw or {})
        calls = [self._calls[i] for i in sorted(self._calls)]
        self.result = ToolChatResult(res, calls, disc.get("prompt_messages"), disc.get("output_token_ids"))


def tool_chat_stream(client: Any, messages: List[Dict[str, Any]], **kw: Any) -> ToolChatStream:
    """Streaming ``POST /v1/chat/completions`` with tools."""
    body = build_body(messages, stream=True, **kw)
    resp, headers = client._request("POST", "/v1/chat/completions", body=body, stream=True)
    return ToolChatStream(ChatStream(resp, messages, headers), messages)  # type: ignore[arg-type]


def parse_arguments(arguments: Any) -> Any:
    """Parse a tool call's JSON ``arguments`` string; raise ``ValueError`` if invalid."""
    if isinstance(arguments, Mapping):
        return dict(arguments)
    if arguments in (None, ""):
        return {}
    value = json.loads(arguments)
    if not isinstance(value, dict):
        raise ValueError("tool call arguments must be a JSON object")
    return value
