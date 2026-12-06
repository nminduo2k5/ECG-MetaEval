"""Metric interface + registry."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class ScoreResult:
    score: float | None
    raw: Any = None
    meta: dict[str, Any] = field(default_factory=dict)


class Metric:
    """Subclasses implement score_batch. `name` is the output directory under outputs/raw/.
    `reconstruction=True` metrics are always labelled "bản tái tạo" in tables and figures."""

    name: str = "metric"
    family: str = "text"
    reconstruction: bool = False
    uses_llm: bool = False
    uses_backbone: bool = False  # LLM judge on a served backbone: takes backbone / base_url / run
    in_process_vllm: bool = False  # loads its own model with vLLM: takes dtype / tensor_parallel_size

    def config(self) -> dict[str, Any]:
        """Everything that defines the metric's behaviour (logged with each run)."""
        return {}

    def score_batch(self, candidates: list[str], references: list[str]) -> list[ScoreResult]:
        return [self.score_one(c, r) for c, r in zip(candidates, references)]

    def score_one(self, candidate: str, reference: str) -> ScoreResult:  # pragma: no cover
        raise NotImplementedError

    def score(self, candidate: str, reference: str) -> float:
        return self.score_batch([candidate], [reference])[0].score

    @property
    def display_name(self) -> str:
        return f"{self.name} (bản tái tạo)" if self.reconstruction else self.name


REGISTRY: dict[str, Callable[..., Metric]] = {}


def register(name: str):
    def deco(factory):
        REGISTRY[name] = factory
        return factory

    return deco


def get_metric(name: str, **kwargs) -> Metric:
    from . import all_metrics  # noqa: F401  (populates REGISTRY)

    if name not in REGISTRY:
        raise KeyError(f"unknown metric {name}; known: {sorted(REGISTRY)}")
    return REGISTRY[name](**kwargs)
