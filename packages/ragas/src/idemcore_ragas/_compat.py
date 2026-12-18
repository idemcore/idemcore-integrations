"""Optional Ragas base classes with lightweight fallbacks.

When `ragas` is installed, `IdemcoreRagasLLM` subclasses `ragas.llms.BaseRagasLLM`
and results use `langchain_core.outputs.LLMResult` / `Generation` when those are
available. When the optional dependencies are missing, small local classes with the
same attributes are used, so the package imports and runs offline.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

try:  # pragma: no cover - exercised when the optional extra is installed
    from ragas.llms import BaseRagasLLM as _BaseRagasLLM

    RAGAS_AVAILABLE = True
except ImportError:  # pragma: no cover - depends on the environment
    RAGAS_AVAILABLE = False

    class _FallbackBaseRagasLLM(ABC):
        """Minimal stand-in for `ragas.llms.BaseRagasLLM`."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.run_config: Any = kwargs.get("run_config")
            self.multiple_completion_supported: bool = False
            self.cache: Any = kwargs.get("cache")

        def set_run_config(self, run_config: Any) -> None:
            self.run_config = run_config

        def get_temperature(self, n: int) -> float:
            return 0.0

        @abstractmethod
        def generate_text(self, *args: Any, **kwargs: Any) -> Any:
            """Generate text synchronously."""

        @abstractmethod
        async def agenerate_text(self, *args: Any, **kwargs: Any) -> Any:
            """Generate text asynchronously."""

        @abstractmethod
        def is_finished(self, response: Any) -> bool:
            """Return whether the response finished cleanly."""

    _BaseRagasLLM = _FallbackBaseRagasLLM  # type: ignore[assignment,misc]


try:  # pragma: no cover - exercised when langchain-core is installed
    from langchain_core.outputs import Generation as _Generation
    from langchain_core.outputs import LLMResult as _LLMResult

    LANGCHAIN_OUTPUTS_AVAILABLE = True
except ImportError:  # pragma: no cover - depends on the environment
    LANGCHAIN_OUTPUTS_AVAILABLE = False

    @dataclass
    class _FallbackGeneration:
        """Minimal stand-in for `langchain_core.outputs.Generation`."""

        text: str
        generation_info: dict[str, Any] | None = None
        type: str = "Generation"

    @dataclass
    class _FallbackLLMResult:
        """Minimal stand-in for `langchain_core.outputs.LLMResult`."""

        generations: list[list[Any]]
        llm_output: dict[str, Any] | None = None
        run: list[Any] | None = None

        def flatten(self) -> list[_FallbackLLMResult]:
            return [
                _FallbackLLMResult(generations=[batch], llm_output=self.llm_output)
                for batch in self.generations
            ]

    _Generation = _FallbackGeneration  # type: ignore[assignment,misc]
    _LLMResult = _FallbackLLMResult  # type: ignore[assignment,misc]


try:  # pragma: no cover - exercised when the optional extra is installed
    from ragas.metrics.base import SingleTurnMetric as _SingleTurnMetric

    RAGAS_METRIC_AVAILABLE = True
except Exception:  # noqa: BLE001 - optional dependency may fail to import
    RAGAS_METRIC_AVAILABLE = False

    class _FallbackSingleTurnMetric:
        """Minimal stand-in for `ragas.metrics.base.SingleTurnMetric`."""

        name: str = ""

    _SingleTurnMetric = _FallbackSingleTurnMetric  # type: ignore[assignment,misc]


RagasLLMBase: Any = _BaseRagasLLM
SingleTurnMetricBase: Any = _SingleTurnMetric
Generation: Any = _Generation
LLMResult: Any = _LLMResult


__all__ = [
    "LANGCHAIN_OUTPUTS_AVAILABLE",
    "RAGAS_AVAILABLE",
    "RAGAS_METRIC_AVAILABLE",
    "Generation",
    "LLMResult",
    "RagasLLMBase",
    "SingleTurnMetricBase",
]
