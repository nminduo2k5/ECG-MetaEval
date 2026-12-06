"""ECGJudge (mục 8.1): 7 agents on ONE backbone, different prompts, no debate.

  1 Extraction        R and candidate -> findings (SCP code, location, certainty, negation) + raw measurements
  2 Rhythm            rhythm findings + HR of both lists            -> rhythm errors
  3 Measurements/axis LLM only normalises units and matches fields; Python compares (tolerance, threshold)
  4 Conduction        BBB / fascicular / AV block findings          -> errors
  5 Ischemia/MI/other infarction, injury, ischemia, ST-T, hypertrophy, other morphology -> errors
  6 Consistency       candidate only                                -> internal contradictions
  7 Aggregation       deterministic code: RULES.md weights -> score + explanation

Agents 2-6 depend only on agent 1's output, so the five ablations (minus agent k) are recomputed from
the same run without new GPU calls. Every pair costs exactly 6 LLM calls (+ JSON retries).
JSON failure: retry once; if it fails again the agent contributes "no error" (rate recorded).

Recorded choices (RULES.md §14.7):
- Heart rate is compared by Python after agent 3 (type "hr", agent "a3"); agent 2 compares the rhythm only.
  In the ablation, hr errors therefore belong to agent 3, not agent 2 (METR-12).
- Agent 5 does not compare the stage of an infarction (acute / recent / old / age undetermined): the
  extraction schema has no stage field (METR-13; open question for the advisor)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..config import PATHS, experiments, models, taxonomy
from ..io_utils import pair_key
from ..metrics.base import Metric, ScoreResult, register
from . import schemas
from .aggregate import aggregate, measurement_errors
from .client import LLMClient, Request, client_for, parse_json, run_collect, with_reminder
from .prompts import fill, prompt_hash

AGENTS = ["a1_extract", "a2_rhythm", "a3_measure", "a4_conduction", "a5_ischemia", "a6_consistency"]
LLM_AGENTS = AGENTS  # 6 LLM calls per pair (agent 7 is code)


def _groups() -> dict[str, set[str]]:
    g = taxonomy()["code_groups"]
    return {"rhythm": set(g["rhythm"]),
            "conduction": set(g["bbb"]) | set(g["avb"]) | set(g["fascicular"]) | {"IVCD", "WPW", "LPR"}}


def route(findings: list[dict]) -> dict[str, list[dict]]:
    g = _groups()
    out = {"a2_rhythm": [], "a4_conduction": [], "a5_ischemia": []}
    for f in findings or []:
        c = f.get("code", "OTHER")
        if c in g["rhythm"]:
            out["a2_rhythm"].append(f)
        elif c in g["conduction"]:
            out["a4_conduction"].append(f)
        else:
            out["a5_ischemia"].append(f)
    return out


def _fmt_findings(fs: list[dict]) -> str:
    if not fs:
        return "(none)"
    return "\n".join(json.dumps({k: f.get(k) for k in ("statement", "code", "location", "certainty", "negated")},
                                ensure_ascii=False) for f in fs)


def _fmt_meas(ms: list[dict], fields: tuple[str, ...] | None = None) -> str:
    ms = [m for m in (ms or []) if fields is None or m.get("field") in fields]
    return "\n".join(f"{m.get('field')}: {m.get('raw')}" for m in ms) or "(none)"


class _JudgeBase(Metric):
    uses_llm = True
    uses_backbone = True

    def __init__(self, backbone: str = "main", base_url: str = "http://localhost:8000/v1", run: int = 0,
                 client: LLMClient | None = None, temperature: float | None = None, seed: int | None = None) -> None:
        cfg = experiments()["ecgjudge"]
        self.backbone, self.base_url, self.run = backbone, base_url, run
        self.temperature = cfg["temperature"] if temperature is None else temperature
        self.seed = run if seed is None else seed
        self.max_tokens = cfg["max_tokens"]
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

    def _req(self, key: str, prompt: str, schema: dict | None, retry: bool = False, seed: int | None = None,
             temperature: float | None = None) -> Request:
        msgs = [{"role": "user", "content": prompt}]
        if retry:  # same turn, not a new one (with_reminder)
            msgs = with_reminder(msgs, "Your previous answer was not valid JSON. Return only valid JSON.")
        return Request(key=key + ("|retry" if retry else ""), messages=msgs,
                       temperature=self.temperature if temperature is None else temperature,
                       max_tokens=self.max_tokens, seed=self.seed if seed is None else seed, json_schema=schema)

    def _run_stage(self, reqs: dict[str, tuple[str, dict | None]], desc: str, **kw) -> dict[str, dict | None]:
        """reqs: key -> (prompt, schema). Returns key -> parsed JSON (None on failure after one retry)."""
        logged = run_collect(self.client, [self._req(k, p, s, **kw) for k, (p, s) in reqs.items()], self.log_dir(), desc)
        res, retry = {}, {}
        for k, (p, s) in reqs.items():
            obj = parse_json(logged[k]["output"]) if k in logged else None
            res[k] = obj
            if obj is None:
                retry[k] = (p, s)
        if retry:
            logged.update(run_collect(self.client, [self._req(k, p, s, retry=True, **kw) for k, (p, s) in retry.items()],
                                      self.log_dir(), desc + "[retry]"))
            for k in retry:
                row = logged.get(k + "|retry")
                res[k] = parse_json(row["output"]) if row else None
        if not hasattr(self, "_logged"):
            self._logged = {}
        self._logged.update(logged)
        return res

    def _usage(self, keys: list[str]) -> tuple[int, int, int]:
        calls = tok_in = tok_out = 0
        for k in keys:
            for kk in (k, k + "|retry"):
                row = self._logged.get(kk)
                if row:
                    calls += 1
                    tok_in += row.get("prompt_tokens", 0)
                    tok_out += row.get("completion_tokens", 0)
        return calls, tok_in, tok_out

    def config(self) -> dict[str, Any]:
        j = models()["judges"][self.backbone]
        return {"backbone": self.backbone, "hf_id": j["hf_id"], "revision": j.get("revision"),
                "quantization": j.get("quantization"), "temperature": self.temperature, "seed": self.seed,
                "max_tokens": self.max_tokens}


def _valid_errors(obj: dict | None, allowed: list[str]) -> tuple[list[dict], int]:
    if not isinstance(obj, dict):
        return [], 0
    out, bad = [], 0
    for e in obj.get("errors") or []:
        if isinstance(e, dict) and e.get("type") in allowed:
            out.append(e)
        else:
            bad += 1
    return out, bad


@register("ecgjudge")
class ECGJudge(_JudgeBase):
    name, family = "ecgjudge", "multi_agent"

    def config(self):
        return {**super().config(), "prompts": {a: prompt_hash(f"ecgjudge/{a}.txt") for a in AGENTS}}

    def score_batch(self, candidates, references):
        cands, refs = list(candidates), list(references)
        pks = [pair_key(c, r) for c, r in zip(cands, refs)]
        # ---- stage 1: extraction
        s1 = {f"{pk}|a1": (fill("ecgjudge/a1_extract.txt", REFERENCE=r, CANDIDATE=c), schemas.extraction_schema())
              for pk, c, r in zip(pks, cands, refs)}
        ext = self._run_stage(s1, "ecgjudge a1")
        # ---- stage 2: agents 2-6
        s2: dict[str, tuple[str, dict | None]] = {}
        for pk, c in zip(pks, cands):
            e = ext.get(f"{pk}|a1") or {}
            ref, cand = e.get("reference") or {}, e.get("candidate") or {}
            rr, cr = route(ref.get("findings")), route(cand.get("findings"))
            hr_r, hr_c = _fmt_meas(ref.get("measurements"), ("HR",)), _fmt_meas(cand.get("measurements"), ("HR",))
            s2[f"{pk}|a2"] = (fill("ecgjudge/a2_rhythm.txt",
                                   REFERENCE_FINDINGS=_fmt_findings(rr["a2_rhythm"]) + f"\nHeart rate: {hr_r}",
                                   CANDIDATE_FINDINGS=_fmt_findings(cr["a2_rhythm"]) + f"\nHeart rate: {hr_c}"),
                              schemas.errors_schema(schemas.AGENT_TYPES["a2_rhythm"]))
            s2[f"{pk}|a3"] = (fill("ecgjudge/a3_measure.txt", REFERENCE_FINDINGS=_fmt_meas(ref.get("measurements")),
                                   CANDIDATE_FINDINGS=_fmt_meas(cand.get("measurements"))), schemas.measurements_schema())
            s2[f"{pk}|a4"] = (fill("ecgjudge/a4_conduction.txt", REFERENCE_FINDINGS=_fmt_findings(rr["a4_conduction"]),
                                   CANDIDATE_FINDINGS=_fmt_findings(cr["a4_conduction"])),
                              schemas.errors_schema(schemas.AGENT_TYPES["a4_conduction"]))
            s2[f"{pk}|a5"] = (fill("ecgjudge/a5_ischemia.txt", REFERENCE_FINDINGS=_fmt_findings(rr["a5_ischemia"]),
                                   CANDIDATE_FINDINGS=_fmt_findings(cr["a5_ischemia"])),
                              schemas.errors_schema(schemas.AGENT_TYPES["a5_ischemia"]))
            s2[f"{pk}|a6"] = (fill("ecgjudge/a6_consistency.txt", CANDIDATE=c,
                                   CANDIDATE_FINDINGS=_fmt_findings(cand.get("findings")) + "\n" + _fmt_meas(cand.get("measurements"))),
                              schemas.contradictions_schema())
        out2 = self._run_stage(s2, "ecgjudge a2-a6")
        # ---- stage 3: deterministic aggregation (+ ablations from the same outputs)
        results = []
        for pk in pks:
            per_agent: dict[str, list[dict]] = {}
            failed = [a for a, k in (("a1", f"{pk}|a1"),) if ext.get(k) is None]
            invalid = 0
            for a in ("a2_rhythm", "a4_conduction", "a5_ischemia"):
                obj = out2.get(f"{pk}|{a[:2]}")
                if obj is None:
                    failed.append(a[:2])
                errs, bad = _valid_errors(obj, schemas.AGENT_TYPES[a])
                invalid += bad
                per_agent[a[:2]] = [{**x, "agent": a[:2]} for x in errs]
            m = out2.get(f"{pk}|a3")
            if m is None:
                failed.append("a3")
                per_agent["a3"] = []
            else:
                per_agent["a3"] = [{**x, "agent": "a3"} for x in measurement_errors(m.get("reference") or {}, m.get("candidate") or {})]
            ctr = out2.get(f"{pk}|a6")
            if ctr is None:
                failed.append("a6")
            per_agent["a6"] = [{"type": "contradiction", "agent": "a6", "explanation": x.get("explanation", ""),
                                "candidate_statement": " / ".join(x.get("statements") or [])}
                               for x in ((ctr or {}).get("contradictions") or []) if isinstance(x, dict)]
            all_errs = [e for a in ("a2", "a3", "a4", "a5", "a6") for e in per_agent[a]]
            agg = aggregate(all_errs)
            abl = {f"minus_{k}": aggregate([e for e in all_errs if e["agent"] != k])["score"]
                   for k in ("a2", "a3", "a4", "a5", "a6")}
            keys = [f"{pk}|{a}" for a in ("a1", "a2", "a3", "a4", "a5", "a6")]
            calls, tin, tout = self._usage(keys)
            results.append(ScoreResult(agg["score"], {
                "errors": agg["errors"], "explanation": agg["explanation"], "ablation": abl,
                "extraction": ext.get(f"{pk}|a1"), "measurements_norm": m,
                "failed_agents": failed, "invalid_error_items": invalid,
            }, {"calls": calls, "prompt_tokens": tin, "completion_tokens": tout}))
        return results
