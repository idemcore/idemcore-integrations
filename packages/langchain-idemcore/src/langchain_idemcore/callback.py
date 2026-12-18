"""Collect signed receipts produced during a LangChain run."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult

from ._receipt import extract_receipt_payload


class IdemcoreReceiptHandler(BaseCallbackHandler):
    """Callback that records every Idemcore receipt attached to an LLM result.

    Use ``receipts`` / ``to_list()`` for in-memory access, or ``to_jsonl()`` /
    ``dump_jsonl(path)`` to persist one JSON object per receipt.
    """

    def __init__(self) -> None:
        super().__init__()
        self.receipts: list[dict[str, Any]] = []

    def on_llm_end(
        self,
        response: LLMResult,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        payload = extract_receipt_payload(response)
        if payload is None:
            # Fall back to scanning each generation in case only some are Idemcore.
            for group in response.generations or []:
                items = group if isinstance(group, list) else [group]
                for gen in items:
                    found = extract_receipt_payload(gen) or extract_receipt_payload(
                        getattr(gen, "message", None)
                    )
                    if found:
                        payload = found
                        break
                if payload:
                    break
        if payload is not None:
            record = dict(payload)
            record["run_id"] = str(run_id)
            if parent_run_id is not None:
                record["parent_run_id"] = str(parent_run_id)
            self.receipts.append(record)

    def to_list(self) -> list[dict[str, Any]]:
        return list(self.receipts)

    def to_jsonl(self) -> str:
        if not self.receipts:
            return ""
        return "\n".join(json.dumps(r, ensure_ascii=False, default=str) for r in self.receipts) + "\n"

    def dump_jsonl(self, path: str | Path) -> None:
        Path(path).write_text(self.to_jsonl(), encoding="utf-8")

    def clear(self) -> None:
        self.receipts.clear()
