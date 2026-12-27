# SPDX-License-Identifier: Apache-2.0
"""Shared fixtures: Inspect mock models and a local fake of the public Idemcore API."""
from __future__ import annotations

import hashlib
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from inspect_ai.model import ModelOutput, get_model

sys.path.insert(0, str(Path(__file__).parent))


def mock_model(fn: Callable[..., ModelOutput]):
    return get_model("mockllm/model", custom_outputs=fn, memoize=False)


def out(text: str, metadata: dict[str, Any] | None = None) -> ModelOutput:
    o = ModelOutput.from_content(model="mockllm", content=text)
    if metadata is not None:
        o.metadata = metadata
    return o


def prompt_key(messages) -> str:
    return hashlib.sha256(messages[-1].text.encode()).hexdigest()[:10]


@pytest.fixture(autouse=True)
def _offline(monkeypatch, tmp_path):
    # no live keys, no network caches
    for k in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "IDEMCORE_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("INSPECT_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
