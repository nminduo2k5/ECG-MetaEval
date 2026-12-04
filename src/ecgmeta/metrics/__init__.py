"""Every metric: score(candidate, reference) -> float, higher = better (mục 6.1)."""
from .base import REGISTRY, Metric, ScoreResult, get_metric, register  # noqa: F401
