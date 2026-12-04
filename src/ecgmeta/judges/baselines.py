"""The four ECGJudge baselines (mục 8.2). Struct-Rule lives in metrics/struct_rule.py; the ablation
scores come from the ECGJudge run itself (ecgjudge.py). Here:

  single_same_info    ONE prompt with the instructions of agents 1-6, same error JSON, same aggregation code
  single_with_tool    LLM extracts numbers -> Python compares -> LLM concludes (2 calls)
  single_same_budget  same_info called N times (N = ECGJudge calls per pair = 6), same max_tokens,
                      temperature 0.7 with N different seeds; score = median over the N calls
"""
from __future__ import annotations

import json
import statistics

from ..config import experiments
from ..io_utils import pair_key
from ..metrics.base import ScoreResult, register
from . import schemas
from .aggregate import aggregate, measurement_errors
from .ecgjudge import LLM_AGENTS, _JudgeBase, _valid_errors
from .prompts import fill, prompt_hash


def _same_info_prompt(c: str, r: str) -> str:
    return fill("single_judge/same_info.txt", REFERENCE=r, CANDIDATE=c)


def _same_info_score(obj: dict | None) -> tuple[float, dict]:
    errs, bad = _valid_errors(obj, schemas.all_types())
    agg = aggregate(errs)
    return agg["score"], {"errors": agg["errors"], "explanation": agg["explanation"], "failed": obj is None,
                          "invalid_error_items": bad}


@register("single_same_info")
class SingleSameInfo(_JudgeBase):
    name, family = "single_same_info", "single_judge"

    def config(self):
        return {**super().config(), "prompt_sha": prompt_hash("single_judge/same_info.txt")}

    def score_batch(self, candidates, references):
        pks = [pair_key(c, r) for c, r in zip(candidates, references)]
        schema = schemas.errors_schema(schemas.all_types(), with_measurement_fields=True)
        res = self._run_stage({f"{pk}|s": (_same_info_prompt(c, r), schema) for pk, c, r in zip(pks, candidates, references)},
                              "single_same_info")
        out = []
        for pk in pks:
            sc, raw = _same_info_score(res.get(f"{pk}|s"))
            calls, tin, tout = self._usage([f"{pk}|s"])
            out.append(ScoreResult(sc, raw, {"calls": calls, "prompt_tokens": tin, "completion_tokens": tout}))
        return out


@register("single_with_tool")
class SingleWithTool(_JudgeBase):
    name, family = "single_with_tool", "single_judge"

    def config(self):
        return {**super().config(), "prompt_sha": [prompt_hash("single_judge/with_tool_measure.txt"),
                                                   prompt_hash("single_judge/with_tool_final.txt")]}

    def score_batch(self, candidates, references):
        pks = [pair_key(c, r) for c, r in zip(candidates, references)]
        m = self._run_stage({f"{pk}|m": (fill("single_judge/with_tool_measure.txt", REFERENCE=r, CANDIDATE=c),
                                         schemas.measurements_schema())
                             for pk, c, r in zip(pks, candidates, references)}, "with_tool step1")
        tool = {pk: measurement_errors((m.get(f"{pk}|m") or {}).get("reference") or {},
                                       (m.get(f"{pk}|m") or {}).get("candidate") or {}) for pk in pks}
        schema = schemas.errors_schema(schemas.non_measurement_types())
        f = self._run_stage({f"{pk}|f": (fill("single_judge/with_tool_final.txt", REFERENCE=r, CANDIDATE=c,
                                              TOOL_RESULT=json.dumps(tool[pk], ensure_ascii=False) if tool[pk] else "no measurement error"),
                                         schema)
                             for pk, c, r in zip(pks, candidates, references)}, "with_tool step2")
        out = []
        for pk in pks:
            errs, bad = _valid_errors(f.get(f"{pk}|f"), schemas.non_measurement_types())
            agg = aggregate(tool[pk] + errs)
            calls, tin, tout = self._usage([f"{pk}|m", f"{pk}|f"])
            out.append(ScoreResult(agg["score"], {"errors": agg["errors"], "explanation": agg["explanation"],
                                                  "failed": [s for s, k in (("m", f"{pk}|m"), ("f", f"{pk}|f"))
                                                             if (m if s == "m" else f).get(k) is None]},
                                   {"calls": calls, "prompt_tokens": tin, "completion_tokens": tout}))
        return out


@register("single_same_budget")
class SingleSameBudget(_JudgeBase):
    name, family = "single_same_budget", "single_judge"

    def __init__(self, n_calls: int | None = None, **kw) -> None:
        super().__init__(**kw)
        cfg = experiments()["ecgjudge"]
        self.seeds = list(cfg["same_budget_seeds"])[: (n_calls or len(LLM_AGENTS))]
        self.temperature = float(cfg["same_budget_temperature"])

    def config(self):
        return {**super().config(), "n_calls": len(self.seeds), "seeds": self.seeds, "aggregate": "median",
                "prompt_sha": prompt_hash("single_judge/same_info.txt")}

    def score_batch(self, candidates, references):
        pks = [pair_key(c, r) for c, r in zip(candidates, references)]
        schema = schemas.errors_schema(schemas.all_types(), with_measurement_fields=True)
        per_seed = {}
        for sd in self.seeds:
            per_seed[sd] = self._run_stage({f"{pk}|b{sd}": (_same_info_prompt(c, r), schema)
                                            for pk, c, r in zip(pks, candidates, references)},
                                           f"same_budget seed {sd}", seed=sd, temperature=self.temperature)
        out = []
        for pk in pks:
            scores, raws = [], []
            for sd in self.seeds:
                sc, raw = _same_info_score(per_seed[sd].get(f"{pk}|b{sd}"))
                scores.append(sc)
                raws.append({"seed": sd, "score": sc, "n_errors": len(raw["errors"]), "failed": raw["failed"]})
            calls, tin, tout = self._usage([f"{pk}|b{sd}" for sd in self.seeds])
            out.append(ScoreResult(statistics.median(scores), {"per_call": raws},
                                   {"calls": calls, "prompt_tokens": tin, "completion_tokens": tout}))
        return out
