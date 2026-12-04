"""Metrics transferred from chest X-ray report evaluation (mục 6.1 #13-15).

GREEN     : public GREEN model (StanfordAIMI). Wrapper around the official `green_score` package.
RaTEScore : authors' public code (`RaTEScore` package).
CRIMSON   : original code if public; otherwise the LLM reconstruction in judges/rubrics.py
            (metric name `crimson_repro`, always labelled "bản tái tạo").
The package APIs below follow the authors' READMEs; check them against the installed version
(TODO 05/12) and record the version in outputs/runs.csv.
"""
from __future__ import annotations

from ..config import PATHS, models
from .base import Metric, ScoreResult, register


@register("green")
class GREENMetric(Metric):
    name, family = "green", "transfer"
    uses_llm = True

    def __init__(self, batch_size: int = 16) -> None:
        self.model_name = models()["transfer_metrics"]["green"]["hf_id"]
        self.batch_size = batch_size
        self._m = None

    def config(self):
        return {"hf_id": self.model_name, "revision": models()["transfer_metrics"]["green"].get("revision"),
                "package": "green_score"}

    def score_batch(self, candidates, references):
        if self._m is None:
            from green_score import GREEN  # type: ignore

            from ..hf_pin import local_snapshot

            out_dir = PATHS.raw_dir / "green" / "_pkg"
            out_dir.mkdir(parents=True, exist_ok=True)
            # GREEN loads with from_pretrained(model_name): a local snapshot of the pinned commit works the same
            rev = models()["transfer_metrics"]["green"].get("revision")
            self._m = GREEN(local_snapshot(self.model_name, rev), output_dir=str(out_dir))
        res = self._m(list(references), list(candidates))
        # README: mean, std, green_score_list, summary, result_df = green_scorer(refs, hyps)
        scores = res[2]
        df = res[4] if len(res) > 4 else None
        raws = df.to_dict(orient="records") if df is not None else [None] * len(scores)
        return [ScoreResult(float(s) if s is not None else None, {"green_analysis": r}) for s, r in zip(scores, raws)]


@register("ratescore")
class RaTEScoreMetric(Metric):
    name, family = "ratescore", "transfer"

    def __init__(self) -> None:
        self._m = None

    def config(self):
        try:
            import importlib.metadata as md

            ver = md.version("RaTEScore")
        except Exception:
            ver = "unknown"
        return {"package": "RaTEScore", "version": ver}

    def score_batch(self, candidates, references):
        if self._m is None:
            from RaTEScore import RaTEScore  # type: ignore

            self._m = RaTEScore()
        scores = self._m.compute_score(list(candidates), list(references))
        return [ScoreResult(float(s)) for s in scores]
