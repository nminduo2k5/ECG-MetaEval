"""LLM-judge rubric metrics (mục 6.1 #8-12, #14 reconstruction). One backbone serves every rubric in
one server session; long rubric instructions come FIRST and the reports LAST so vLLM prefix caching
reuses the instruction prefix (mục 6.2)."""
from __future__ import annotations

import statistics
from pathlib import Path
from typing import Any

from ..config import PATHS, experiments, models
from ..io_utils import pair_key, text_key
from ..metrics.base import Metric, ScoreResult, register
from ..metrics.label_f1 import set_f1
from .client import LLMClient, Request, client_for, parse_json, run_collect
from .prompts import fill, prompt_hash


class LLMMetric(Metric):
    uses_llm = True
    family = "llm_judge"
    prompt_file = ""
    json_schema: dict | None = None

    def __init__(self, backbone: str = "main", base_url: str = "http://localhost:8000/v1", run: int = 0,
                 temperature: float | None = None, seed: int | None = None, client: LLMClient | None = None,
                 max_tokens: int | None = None) -> None:
        cfg = experiments()["rubrics"]
        self.backbone = backbone
        self.base_url = base_url
        self.run = run
        self.temperature = cfg["temperature"] if temperature is None else temperature
        self.seed = run if seed is None else seed
        self.max_tokens = max_tokens or cfg["max_tokens"]
        self._client = client

    @property
    def client(self) -> LLMClient:
        if self._client is None:
            self._client = client_for(self.backbone, base_url=self.base_url)
        return self._client

    @property
    def variant(self) -> str:
        return f"{self.backbone}/run{self.run}"

    def log_dir(self) -> Path:
        return PATHS.raw_dir / self.name / self.variant / "_calls"

    def config(self) -> dict[str, Any]:
        j = models()["judges"][self.backbone]
        return {"backbone": self.backbone, "hf_id": j["hf_id"], "revision": j.get("revision"),
                "quantization": j.get("quantization"), "temperature": self.temperature, "seed": self.seed,
                "max_tokens": self.max_tokens, "prompt": self.prompt_file, "prompt_sha": prompt_hash(self.prompt_file),
                "reconstruction": self.reconstruction}

    # -- subclass hooks
    def build_prompt(self, candidate: str, reference: str) -> str:
        return fill(self.prompt_file, REFERENCE=reference, CANDIDATE=candidate)

    def parse_score(self, obj: dict) -> tuple[float | None, dict]:  # pragma: no cover
        raise NotImplementedError

    # -- batch
    def _requests(self, cands, refs, suffix: str = "", extra_msg: str | None = None) -> list[Request]:
        reqs = []
        for c, r in zip(cands, refs):
            msgs = [{"role": "user", "content": self.build_prompt(c, r)}]
            if extra_msg:
                msgs.append({"role": "user", "content": extra_msg})
            reqs.append(Request(key=pair_key(c, r) + suffix, messages=msgs, temperature=self.temperature,
                                max_tokens=self.max_tokens, seed=self.seed, json_schema=self.json_schema))
        return reqs

    def score_batch(self, candidates, references):
        cands, refs = list(candidates), list(references)
        logged = run_collect(self.client, self._requests(cands, refs), self.log_dir(), f"{self.name}[{self.variant}]")
        retry_idx = []
        out: list[ScoreResult | None] = []
        for i, (c, r) in enumerate(zip(cands, refs)):
            row = logged.get(pair_key(c, r))
            obj = parse_json(row["output"]) if row else None
            sc, raw = self.parse_score(obj) if obj is not None else (None, {})
            if sc is None:
                retry_idx.append(i)
                out.append(None)
            else:
                out.append(ScoreResult(sc, raw, {"tokens": (row["prompt_tokens"], row["completion_tokens"])}))
        if retry_idx:
            rc, rr = [cands[i] for i in retry_idx], [refs[i] for i in retry_idx]
            logged.update(run_collect(self.client, self._requests(rc, rr, suffix="|retry",
                                                                  extra_msg="Return only valid JSON with the requested keys."),
                                      self.log_dir(), f"{self.name}[retry]"))
            for i in retry_idx:
                row = logged.get(pair_key(cands[i], refs[i]) + "|retry")
                obj = parse_json(row["output"]) if row else None
                sc, raw = self.parse_score(obj) if obj is not None else (None, {})
                out[i] = ScoreResult(sc, {**raw, "retried": True, "failed": sc is None})
        return out


def _num(x, lo=None, hi=None):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    if lo is not None and v < lo or hi is not None and v > hi:
        return None
    return v


@register("report_score")
class ReportScore(LLMMetric):
    name, prompt_file, reconstruction = "report_score", "rubrics/report_score.txt", True

    def parse_score(self, obj):
        s = _num(obj.get("score"), 0, 100)
        return (None if s is None else s / 100.0), obj


@register("gem_grounded")
class GEMGrounded(LLMMetric):
    name, prompt_file, reconstruction = "gem_grounded", "rubrics/gem_grounded.txt", True
    CRITERIA = ["diagnosis_accuracy", "analysis_completeness", "analysis_relevance", "feature_grounding", "clinical_fidelity"]

    def parse_score(self, obj):
        vals = [_num(obj.get(k), 0, 10) for k in self.CRITERIA]
        if any(v is None for v in vals):
            return None, obj
        return sum(vals) / (10.0 * len(vals)), obj


@register("ecg_llm")
class ECGLLMRubric(LLMMetric):
    name, prompt_file, reconstruction = "ecg_llm", "rubrics/ecg_llm.txt", True

    def parse_score(self, obj):
        vals = [_num(obj.get(k), 0, 2) for k in ("correctness", "completeness", "specificity")]
        if any(v is None for v in vals):
            return None, obj
        return sum(vals) / 6.0, obj


@register("deepecgtok")
class DeepECGTokJudge(LLMMetric):
    """identified / (identified + missed + hallucinated); numbers compared in Python with DeepECG-Tok's
    own tolerances (HR ±5 bpm, PR and QT/QTc ±20 ms). Out-of-tolerance value -> missed; value only in the
    candidate -> hallucinated."""

    name, prompt_file, reconstruction = "deepecgtok", "rubrics/deepecgtok.txt", True
    TOL = {"HR": 5, "PR": 20, "QT": 20, "QTc": 20}

    def parse_score(self, obj):
        try:
            I, M, H = len(obj.get("identified") or []), len(obj.get("missed") or []), len(obj.get("hallucinated") or [])
        except TypeError:
            return None, obj
        rv, cv = obj.get("reference_values") or {}, obj.get("candidate_values") or {}
        for f, tol in self.TOL.items():
            a, b = _num(rv.get(f)), _num(cv.get(f))
            if a is not None and b is not None:
                if abs(a - b) <= tol:
                    I += 1
                else:
                    M += 1
            elif a is not None:
                M += 1
            elif b is not None:
                H += 1
        tot = I + M + H
        return (1.0 if tot == 0 else I / tot), {**obj, "I": I, "M": M, "H": H}


@register("crimson_repro")
class CrimsonRepro(LLMMetric):
    name, prompt_file, reconstruction = "crimson_repro", "rubrics/crimson.txt", True
    family = "transfer"
    W = {"critical": 3, "significant": 2, "minor": 1, "none": 0}

    def parse_score(self, obj):
        m = _num(obj.get("matched"), 0)
        errs = obj.get("errors")
        if m is None or not isinstance(errs, list):
            return None, obj
        w = sum(self.W.get(str(e.get("severity", "minor")).lower(), 1) for e in errs if isinstance(e, dict))
        return (1.0 if m + w == 0 else m / (m + w)), obj


@register("ce_f1")
class CEF1(LLMMetric):
    """ECG-Chat-style clinical-efficacy F1 (reproduction): the LLM labels each report ONCE (cached by
    text), then F1 per group (disease / form / rhythm), averaged."""

    name, prompt_file, reconstruction = "ce_f1", "rubrics/ce_f1_labels.txt", True
    family = "label"
    GROUPS = ("disease", "form", "rhythm")

    def _label_requests(self, texts: list[str], suffix: str = "", extra: str | None = None) -> list[Request]:
        reqs = []
        for t in texts:
            msgs = [{"role": "user", "content": fill(self.prompt_file, REPORT=t)}]
            if extra:
                msgs.append({"role": "user", "content": extra})
            reqs.append(Request(key=text_key("ce", t) + suffix, messages=msgs, temperature=self.temperature,
                                max_tokens=self.max_tokens, seed=self.seed))
        return reqs

    def score_batch(self, candidates, references):
        texts = sorted(set(candidates) | set(references))
        logged = run_collect(self.client, self._label_requests(texts), self.log_dir(), "ce_f1 labels")

        def labels(t: str) -> dict[str, set[str]] | None:
            for suf in ("", "|retry"):
                row = logged.get(text_key("ce", t) + suf)
                obj = parse_json(row["output"]) if row else None
                if isinstance(obj, dict):
                    return {g: set(map(str, obj.get(g) or [])) for g in self.GROUPS}
            return None

        missing = [t for t in texts if labels(t) is None]
        if missing:
            logged.update(run_collect(self.client, self._label_requests(missing, "|retry", "Return only valid JSON."),
                                      self.log_dir(), "ce_f1 retry"))
        out = []
        for c, r in zip(candidates, references):
            lc, lr = labels(c), labels(r)
            if lc is None or lr is None:
                out.append(ScoreResult(None, {"failed": True}))
                continue
            per = {g: set_f1(lc[g], lr[g]) for g in self.GROUPS}
            out.append(ScoreResult(statistics.mean(per.values()), {"per_group": per}))
        return out


RUBRIC_METRICS = ["report_score", "gem_grounded", "deepecgtok", "ecg_llm", "ce_f1"]
