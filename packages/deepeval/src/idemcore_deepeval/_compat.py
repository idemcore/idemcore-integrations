"""Optional DeepEval base classes with lightweight fallbacks.

When `deepeval` is installed, `IdemcoreDeepEvalLLM` subclasses
`deepeval.models.DeepEvalBaseLLM` and `ReceiptMetric` subclasses
`deepeval.metrics.BaseMetric`. When it is not installed, small local base
classes with the same method names are used, so the package imports and runs
without the optional dependency.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

try:  # pragma: no cover - exercised when the optional extra is installed
    from deepeval.models import DeepEvalBaseLLM as _DeepEvalBaseLLM

    DEEPEVAL_LLM_AVAILABLE = True
except ImportError:  # pragma: no cover - depends on the environment
    DEEPEVAL_LLM_AVAILABLE = False

    class _FallbackDeepEvalBaseLLM(ABC):
        """Minimal stand-in for `deepeval.models.DeepEvalBaseLLM`."""

        def __init__(self, model: str | None = None, *args: Any, **kwargs: Any) -> None:
            self.name = model
            self.model = self.load_model()

        @abstractmethod
        def load_model(self, *args: Any, **kwargs: Any) -> Any:
            """Load and return the underlying model object."""

        @abstractmethod
        def generate(self, *args: Any, **kwargs: Any) -> Any:
            """Generate a response for a prompt."""

        @abstractmethod
        async def a_generate(self, *args: Any, **kwargs: Any) -> Any:
            """Generate a response for a prompt asynchronously."""

        @abstractmethod
        def get_model_name(self, *args: Any, **kwargs: Any) -> str:
            """Return the model name."""

        def generate_with_schema(self, *args: Any, schema: Any = None, **kwargs: Any) -> Any:
            if schema is not None:
                try:
                    return self.generate(*args, schema=schema, **kwargs)
                except TypeError:
                    pass
            return self.generate(*args, **kwargs)

        async def a_generate_with_schema(
            self, *args: Any, schema: Any = None, **kwargs: Any
        ) -> Any:
            if schema is not None:
                try:
                    return await self.a_generate(*args, schema=schema, **kwargs)
                except TypeError:
                    pass
            return await self.a_generate(*args, **kwargs)

    _DeepEvalBaseLLM = _FallbackDeepEvalBaseLLM  # type: ignore[assignment,misc]


try:  # pragma: no cover - exercised when the optional extra is installed
    from deepeval.metrics import BaseMetric as _DeepEvalBaseMetric

    DEEPEVAL_METRIC_AVAILABLE = True
except ImportError:  # pragma: no cover - depends on the environment
    DEEPEVAL_METRIC_AVAILABLE = False

    class _FallbackBaseMetric:
        """Minimal stand-in for `deepeval.metrics.BaseMetric`."""

        threshold: float | None = None
        score: float | None = None
        reason: str | None = None
        success: bool | None = None
        evaluation_model: str | None = None
        strict_mode: bool = False
        async_mode: bool = True
        verbose_mode: bool = True
        error: str | None = None

        def measure(self, test_case: Any, *args: Any, **kwargs: Any) -> float:
            raise NotImplementedError

        async def a_measure(self, test_case: Any, *args: Any, **kwargs: Any) -> float:
            raise NotImplementedError

        def is_successful(self) -> bool | None:
            if self.error is not None:
                self.success = False
            elif self.score is None or self.threshold is None:
                self.success = None
            else:
                self.success = self.score >= self.threshold
            return self.success

        @property
        def __name__(self) -> str:
            return type(self).__name__

    _DeepEvalBaseMetric = _FallbackBaseMetric  # type: ignore[assignment,misc]


DeepEvalLLMBase: Any = _DeepEvalBaseLLM
DeepEvalMetricBase: Any = _DeepEvalBaseMetric

__all__ = [
    "DEEPEVAL_LLM_AVAILABLE",
    "DEEPEVAL_METRIC_AVAILABLE",
    "DeepEvalLLMBase",
    "DeepEvalMetricBase",
]
