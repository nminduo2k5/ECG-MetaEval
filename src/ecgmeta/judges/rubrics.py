"""LLM-judge rubric metrics (mục 6.1 #8-12). One backbone serves every rubric in one server session (mục 6.2).

Original prompts, sent exactly as published. Verbatim copies, provenance and sha256 are in
prompts/rubrics/original/SOURCES.md:
  report_score  PULSE / ECG-Bench Report Score. Uses `report_eval_prompt` and the input wrapper of
                eval_report.py, in JSON mode. Per report: mean of the aspect scores x 10 (0-100), as in
                eval_report.compute_score. Returned here / 100.
  gem_grounded  GEM grounded-interpretation rubric; criteria 1-3 are word for word the same in ECG-R1. The
                whole prompt is sent. The score is DiagnosisAccuracy (share of diagnosis items scored > 0),
                the only criterion that compares the two reports on a normalised scale (RULES.md decision 21).
                All 8 criteria are kept in raw, aggregated as in GEM's process_grounding_scores.ipynb.
  ecg_llm       ECG-LLM judge (arXiv 2607.16323 Suppl. 15). System + user prompt, without the block marked
                "#Added only for PTB-XL evaluation". Score = (correctness + completeness + specificity) / 6.
Reconstructions (no original published; always labelled "bản tái tạo"):
  deepecgtok    identified / (identified + missed + hallucinated), numeric fields with DeepECG-Tok tolerances
  ce_f1         ECG-Chat CE. An LLM labels each report with PTB-XL codes; F1 per group
                (Disease 40 / Form 19 / Rhythm 12), averaged.
CRIMSON runs with the authors' own code and model: metrics/transfer.py.
"""
from __future__ import annotations

import ast
import hashlib
import json
import re
import statistics
from functools import lru_cache
from pathlib import Path
from typing import Any

from ..config import PATHS, experiments, models
from ..ecgerr.lexicon import get_lexicon
from ..io_utils import pair_key, text_key
from ..metrics.base import Metric, ScoreResult, register
from ..metrics.label_f1 import set_f1
from .client import LLMClient, Request, client_for, parse_json, run_collect, strip_reasoning, with_reminder
from .prompts import fill, load

ORIG = "rubrics/original"
# sha256 of the verbatim files (prompts/rubrics/original/SOURCES.md). A mismatch blocks freezing the rules.
ORIGINAL_SHA256 = {
    "pulse_report_eval_prompt.txt": "e69e8578ee6c343dbf3d8f4b3cda075bfe21d7dfed06ea42eaf13296eee71df6",
    "gem_prompts_evaluation.txt": "fe0191e3d1de4c0a8312d12a12e5b9894f542bd8c98380ff0e4e387f591b2d3e",
    "ecgr1_interpretation_evaluation_prompt.txt": "d4472ecd112ea4b0669a061461275c67a053341e72aa0158b944f5e6819a0426",
    "ecg_llm_system.txt": "5117b269263f7bedbe550bd357ce8205c32f1ddf2a887245368ae07e60a57d86",
    "ecg_llm_user.txt": "90b7f2c73f7e32a057db60908bf7a4095aaec91ac66bf16e7e4f28efeb4300f4",
}


def check_originals() -> list[str]:
    """Verbatim prompt files whose bytes differ from the recorded sha256 (empty list = all intact)."""
    bad = []
    for name, want in ORIGINAL_SHA256.items():
        p = PATHS.prompts_dir / ORIG / name
        got = hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else "missing"
        if got != want:
            bad.append(f"{ORIG}/{name}: sha256 {got[:12]} != {want[:12]}")
    return bad


@lru_cache(maxsize=None)
def verbatim(rel: str) -> str:
    """A prompt file exactly as published, read like open(path, 'r') upstream: nothing is stripped
    ('#' lines are part of GEM's prompt)."""
    return (PATHS.prompts_dir / rel).read_text(encoding="utf-8")


class LLMMetric(Metric):
    uses_llm = True
    uses_backbone = True
    family = "llm_judge"
    prompt_files: tuple[str, ...] = ()  # paths under prompts/
    original = False  # True: prompt_files are verbatim originals, sent unchanged
    json_mode = False  # response_format {"type": "json_object"}, as in the original call
    source = ""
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
        self.max_tokens = max_tokens or (cfg.get("max_tokens_by_metric") or {}).get(self.name) or cfg["max_tokens"]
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

    def prompt_sha(self) -> str:
        h = hashlib.sha1()
        for rel in self.prompt_files:
            h.update((verbatim(rel) if self.original else load(rel)).encode("utf-8"))
        return h.hexdigest()[:10]

    def config(self) -> dict[str, Any]:
        j = models()["judges"][self.backbone]
        return {"backbone": self.backbone, "hf_id": j["hf_id"], "revision": j.get("revision"),
                "quantization": j.get("quantization"), "temperature": self.temperature, "seed": self.seed,
                "max_tokens": self.max_tokens, "prompt": list(self.prompt_files), "prompt_sha": self.prompt_sha(),
                "original_prompt": self.original, "json_mode": self.json_mode, "source": self.source,
                "reconstruction": self.reconstruction}

    # -- subclass hooks
    def messages(self, candidate: str, reference: str) -> list[dict[str, str]]:
        return [{"role": "user", "content": fill(self.prompt_files[0], REFERENCE=reference, CANDIDATE=candidate)}]

    def parse(self, text: str | None) -> Any:
        return parse_json(text)

    def parse_score(self, obj: Any) -> tuple[float | None, Any]:  # pragma: no cover
        raise NotImplementedError

    # -- batch
    def _requests(self, cands, refs, suffix: str = "", extra_msg: str | None = None) -> list[Request]:
        reqs = []
        for c, r in zip(cands, refs):
            msgs = self.messages(c, r)
            if extra_msg:  # same turn, not a new one (with_reminder)
                msgs = with_reminder(msgs, extra_msg)
            reqs.append(Request(key=pair_key(c, r) + suffix, messages=msgs, temperature=self.temperature,
                                max_tokens=self.max_tokens, seed=self.seed, json_schema=self.json_schema,
                                json_mode=self.json_mode))
        return reqs

    def _result(self, row: dict | None) -> tuple[float | None, Any]:
        obj = self.parse(row["output"]) if row else None
        return self.parse_score(obj) if obj is not None else (None, {})

    def score_batch(self, candidates, references):
        cands, refs = list(candidates), list(references)
        logged = run_collect(self.client, self._requests(cands, refs), self.log_dir(), f"{self.name}[{self.variant}]")
        retry_idx = []
        out: list[ScoreResult | None] = []
        for i, (c, r) in enumerate(zip(cands, refs)):
            row = logged.get(pair_key(c, r))
            sc, raw = self._result(row)
            if sc is None:
                retry_idx.append(i)
                out.append(None)
            else:
                out.append(ScoreResult(sc, raw, {"tokens": (row["prompt_tokens"], row["completion_tokens"])}))
        if retry_idx:  # one retry with a reminder (RULES.md mục 10): our addition, the originals do not retry
            rc, rr = [cands[i] for i in retry_idx], [refs[i] for i in retry_idx]
            logged.update(run_collect(self.client, self._requests(rc, rr, suffix="|retry",
                                                                  extra_msg="Return only valid JSON with the requested keys."),
                                      self.log_dir(), f"{self.name}[retry]"))
            for i in retry_idx:
                sc, raw = self._result(logged.get(pair_key(cands[i], refs[i]) + "|retry"))
                out[i] = ScoreResult(sc, {**(raw if isinstance(raw, dict) else {"response": raw}),
                                          "retried": True, "failed": sc is None})
        return out


def _num(x, lo=None, hi=None):
    if isinstance(x, bool):
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    if v != v or lo is not None and v < lo or hi is not None and v > hi:
        return None
    return v


def _ci(d: Any, key: str) -> Any:
    """d[key], ignoring case and surrounding spaces of the keys."""
    if not isinstance(d, dict):
        return None
    for k, v in d.items():
        if str(k).strip().lower() == key:
            return v
    return None


# ---------------------------------------------------------------- #9 Report Score (PULSE / ECG-Bench)
@register("report_score")
class ReportScore(LLMMetric):
    name = "report_score"
    prompt_files = (f"{ORIG}/pulse_report_eval_prompt.txt",)
    original, json_mode = True, True
    source = "AIMedLab/PULSE@8496ead evaluation/prompts.py report_eval_prompt; eval_report.py L53 (input), L55-62 (call), L102 (score)"

    def messages(self, candidate, reference):
        p = verbatim(self.prompt_files[0])
        # eval_report.py L53, character for character
        text = (f"{p} \n [The Start of Ground Truth Report]\n {reference}\n [The End of Ground Truth Report]\n"
                f" [The Start of Generated Report]\n {candidate}\n [The End of Generated Report]")
        return [{"role": "user", "content": text}]

    def parse_score(self, obj):
        # eval_report.compute_score: sum(value['Score'] for every key) / number of keys * 10. The prompt names the
        # aspects Diagnosis / Waveform / Rhythm but asks for "diagnosis, form and rhythm": every key counts, as there.
        if not isinstance(obj, dict) or not obj:
            return None, obj
        vals = []
        for v in obj.values():
            s = _num(_ci(v, "score"), 0, 10)
            if s is None:
                return None, obj
            vals.append(s)
        mean = sum(vals) / len(vals)
        return mean / 10.0, {"response": obj, "aspects": sorted(str(k).strip().lower() for k in obj),
                             "report_score_0_100": mean * 10}


# ---------------------------------------------------------------- #10 GEM / ECG-R1 grounded interpretation
GEM_CRITERIA = ("DiagnosisAccuracy", "AnalysisCompleteness", "AnalysisRelevance", "LeadAssessmentCoverage",
                "LeadAssessmentAccuracy", "GroundedECGUnderstanding", "EvidenceBasedReasoning",
                "RealisticDiagnosticProcess")
# The paper (v2 App. A.3) and the pinned scoring notebook name criteria 6 and 8 differently from the prompt sent
# here (the repo's prompts_evaluation.txt). The aliases only matter for replies that use the paper's names.
GEM_ALIASES = {"ECGFeatureGrounding": "GroundedECGUnderstanding", "ClinicalDiagnosticFidelity": "RealisticDiagnosticProcess"}


@lru_cache(maxsize=4)
def _jinja(template: str):
    import jinja2

    return jinja2.Template(template, trim_blocks=True, lstrip_blocks=True)


def gem_render(template: str, generated: str, groundtruth: str) -> str:
    """gem_evaluation/generate_gpt_eval.py construct_prompt()."""
    return _jinja(template).render(generated=generated, groundtruth=groundtruth)


def parse_json_or_literal(text: str | None) -> Any:
    """JSON, else a Python literal: GEM's prompt shows its output format with single quotes."""
    obj = parse_json(text)
    if obj is not None:
        return obj
    t = strip_reasoning(text)
    a, b = t.find("{"), t.rfind("}")
    if a < 0 or b <= a:
        return None
    try:
        v = ast.literal_eval(t[a:b + 1])
    except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
        return None
    return v if isinstance(v, dict) else None


def _gem_unwrap(obj: Any) -> Any:
    """[{...}] -> {...}; {"Response": {criteria}} -> {criteria}."""
    if isinstance(obj, list) and len(obj) == 1 and isinstance(obj[0], dict):
        obj = obj[0]
    if isinstance(obj, dict) and len(obj) == 1:
        (v,) = obj.values()
        if isinstance(v, dict) and any(GEM_ALIASES.get(str(k).strip(), str(k).strip()) in GEM_CRITERIA for k in v):
            obj = v
    return obj


def _bracket_span(t: str, start: int) -> str | None:
    """t[start:end] where t[start] == '[' and end closes it, skipping brackets inside quoted strings."""
    depth, quote, esc = 0, None, False
    for i in range(start, len(t)):
        ch = t[i]
        if quote:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == quote:
                quote = None
        elif ch in "\"'":
            quote = ch
        elif ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0:
                return t[start:i + 1]
    return None


_DA_KEY = re.compile(r"[\"']DiagnosisAccuracy[\"']\s*:\s*\[")


def gem_da_list(text: str | None) -> list | None:
    """The DiagnosisAccuracy list read on its own, the way GEM's notebook (cell 5) reads each criterion: a malformed
    part elsewhere in the reply (an unescaped quote in another criterion, a trailing note) then does not void the
    score. Stops at the end of the list: json raw_decode, else a string-aware bracket span through literal_eval.
    The notebook's non-greedy regex and bracket balancing are not copied: they cut a list at a ']' inside an
    explanation. Second attempt with curly double quotes made straight (the notebook does this too)."""
    t0 = strip_reasoning(text)
    for t in (t0, t0.replace("\u201c", '"').replace("\u201d", '"')):
        t = re.sub(r"(:\s*)\+(\d)", r"\1\2", t)  # bare +2 (the notebook strips the '+')
        m = _DA_KEY.search(t)
        if not m:
            continue
        start = m.end() - 1
        try:
            v, _ = json.JSONDecoder().raw_decode(t, start)
        except json.JSONDecodeError:
            span = _bracket_span(t, start)
            try:
                v = ast.literal_eval(span) if span else None
            except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
                v = None
        if isinstance(v, list):
            return v
    return None


def _item_score(x: Any) -> float | None:
    if isinstance(x, bool):
        return None
    if isinstance(x, (int, float)):
        return float(x)
    if isinstance(x, str) and re.fullmatch(r"\s*\+?\d+(\.\d+)?\s*", x):  # "+2": the notebook strips the "+"
        return float(x)
    return None


def gem_items(obj: Any) -> dict[str, list[float] | None]:
    """criterion -> 'Score' of each item (None if an item cannot be read). Unknown keys are ignored."""
    out: dict[str, list[float] | None] = {}
    if not isinstance(obj, dict):
        return out
    for k, v in obj.items():
        name = GEM_ALIASES.get(str(k).strip(), str(k).strip())
        if name not in GEM_CRITERIA:
            continue
        items = v if isinstance(v, list) else [v]
        scores = [_item_score(_ci(it, "score")) for it in items]
        out[name] = None if any(s is None for s in scores) else [s for s in scores if s is not None]
    return out


def gem_aggregate(items: dict[str, list[float] | None]) -> dict[str, float | None]:
    """GEM process_grounding_scores.ipynb, cells 6 and 8."""
    agg: dict[str, float | None] = {}
    for k, s in items.items():
        if s is None:
            agg[k] = None
        elif k == "DiagnosisAccuracy":
            agg[k] = (sum(1 for x in s if x > 0) / len(s) if s else 0.0) * 100
        elif k == "LeadAssessmentCoverage":
            agg[k] = min(sum(s), 12) / 12 * 100
        elif k == "LeadAssessmentAccuracy":
            agg[k] = sum(s) / 24 * 100
        else:
            agg[k] = float(sum(s))
    return agg


@register("gem_grounded")
class GEMGrounded(LLMMetric):
    name = "gem_grounded"
    prompt_files = (f"{ORIG}/gem_prompts_evaluation.txt",)
    original = True
    source = ("lanxiang1017/GEM@c8a580f gem_evaluation/prompts_evaluation.txt, generate_gpt_eval.py (jinja2), "
              "process_grounding_scores.ipynb cells 6+8; score = DiagnosisAccuracy (RULES.md decision 21)")

    def messages(self, candidate, reference):
        return [{"role": "user", "content": gem_render(verbatim(self.prompt_files[0]), candidate, reference)}]

    def parse(self, text):
        """Whole reply as JSON / Python literal; if that gives no readable DiagnosisAccuracy, that list alone
        (gem_da_list, as GEM's notebook reads criteria one by one). None -> retry."""
        obj = _gem_unwrap(parse_json_or_literal(text))
        if isinstance(obj, dict) and gem_items(obj).get("DiagnosisAccuracy") is not None:
            return {"parse": "whole", "response": obj}
        da = gem_da_list(text)
        if da is not None:
            return {"parse": "per_key_da", "response": obj if isinstance(obj, dict) else None, "da": da}
        return None if obj is None else {"parse": "whole", "response": obj}

    def parse_score(self, obj):
        """obj: what parse() returned."""
        resp = obj.get("response") if isinstance(obj.get("response"), dict) else {}
        items = gem_items(resp)
        if obj.get("parse") == "per_key_da":
            items["DiagnosisAccuracy"] = gem_items({"DiagnosisAccuracy": obj["da"]}).get("DiagnosisAccuracy")
        agg = gem_aggregate(items)
        da = agg.get("DiagnosisAccuracy")
        raw = {"response": obj.get("response"), "criteria": agg, "items": items, "parse": obj.get("parse")}
        if da is None:
            return None, raw
        return da / 100.0, raw


# ---------------------------------------------------------------- #12 ECG-LLM
def ecg_llm_system() -> str:
    """ECG-LLM system prompt without the block the paper marks '#Added only for PTB-XL evaluation': that block
    refers to two ground-truth fields (original German report + English translation); ours has one report."""
    lines = verbatim(f"{ORIG}/ecg_llm_system.txt").split("\n")
    i = next(k for k, line in enumerate(lines) if line.startswith("For PTB-XL ground truth:"))
    j = i + 1
    while j < len(lines) and lines[j].startswith("- "):
        j += 1
    if lines[i - 1] != "" or lines[j] != "":
        raise ValueError("ecg_llm_system.txt: the PTB-XL block is not between two blank lines")
    return "\n".join(lines[:i] + lines[j + 1:])


@register("ecg_llm")
class ECGLLMRubric(LLMMetric):
    name = "ecg_llm"
    prompt_files = (f"{ORIG}/ecg_llm_system.txt", f"{ORIG}/ecg_llm_user.txt")
    original = True
    source = "arXiv 2607.16323v1 Suppl. 15 (system + user template), PTB-XL-only block removed"

    def messages(self, candidate, reference):
        user = verbatim(self.prompt_files[1]).format(gt=reference, pred=candidate)  # {{ }} -> { } as in Python
        return [{"role": "system", "content": ecg_llm_system()}, {"role": "user", "content": user}]

    def parse_score(self, obj):
        vals = [_num(_ci(obj, k), 0, 2) for k in ("correctness", "completeness", "specificity")]
        if any(v is None for v in vals):
            return None, obj
        return sum(vals) / 6.0, obj  # type: ignore[arg-type]


# ---------------------------------------------------------------- #11 DeepECG-Tok (reconstruction)
@register("deepecgtok")
class DeepECGTokJudge(LLMMetric):
    """identified / (identified + missed + hallucinated); numbers compared in Python with DeepECG-Tok's
    own tolerances (HR ±5 bpm, PR and QT/QTc ±20 ms). Out-of-tolerance value -> missed; value only in the
    candidate -> hallucinated."""

    name, reconstruction = "deepecgtok", True
    prompt_files = ("rubrics/deepecgtok.txt",)
    source = "reconstruction: formula and tolerances from heartwise.ai/featured-publications/deepecg-tok"
    TOL = {"HR": 5, "PR": 20, "QT": 20, "QTc": 20}

    def parse_score(self, obj):
        if not isinstance(obj, dict):
            return None, obj
        lists = [obj.get(k) for k in ("identified", "missed", "hallucinated")]
        if any(v is not None and not isinstance(v, list) for v in lists):  # e.g. "missed": "none" -> retry
            return None, obj
        I, M, H = (len(v or []) for v in lists)
        rv, cv = obj.get("reference_values") or {}, obj.get("candidate_values") or {}
        if not isinstance(rv, dict) or not isinstance(cv, dict):
            return None, obj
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


# ---------------------------------------------------------------- #8 CE-F1, ECG-Chat style (reconstruction)
# PTB-XL statements that are both diagnostic and form. ECG-Chat's "Disease" = the diagnostic statements that do
# not overlap with Form (44 - 4 = 40); these four count as Form (19), Rhythm has 12.
CE_FORM_EXTRA = ("DIG", "LNGQT", "NDT", "NST_")
CE_GROUPS = ("disease", "form", "rhythm")


def ce_group(code: str) -> str:
    if code in CE_FORM_EXTRA:
        return "form"
    return {"diagnostic": "disease", "form": "form", "rhythm": "rhythm"}[get_lexicon().kind(code)]


@lru_cache(maxsize=1)
def ce_list() -> str:
    lex = get_lexicon()
    return "\n".join(f"{c} | {ce_group(c)} | {lex.desc(c)}" for c in lex.codes)


@register("ce_f1")
class CEF1(LLMMetric):
    """ECG-Chat-style clinical-efficacy F1 (reproduction): the LLM labels each report ONCE (cached by text) with
    PTB-XL codes. Codes are regrouped by their PTB-XL group (whatever group the LLM put them in), unknown codes
    are dropped and counted. F1 per group (disease / form / rhythm), averaged."""

    name, reconstruction = "ce_f1", True
    prompt_files = ("rubrics/ce_f1_labels.txt",)
    source = "reconstruction of ECG-Chat (arXiv 2408.08849v2 sec. V-C) CE metric; labelling prompt not published"
    family = "label"

    def _label_requests(self, texts: list[str], suffix: str = "", extra: str | None = None) -> list[Request]:
        reqs = []
        for t in texts:
            msgs = [{"role": "user", "content": fill(self.prompt_files[0], REPORT=t, CE_LIST=ce_list())}]
            if extra:
                msgs = with_reminder(msgs, extra)
            reqs.append(Request(key=text_key("ce", t) + suffix, messages=msgs, temperature=self.temperature,
                                max_tokens=self.max_tokens, seed=self.seed))
        return reqs

    @staticmethod
    def labels_of(obj: Any) -> tuple[dict[str, set[str]], list[str]] | None:
        if not isinstance(obj, dict):
            return None
        if not any(str(k).strip().lower() in CE_GROUPS for k in obj):  # {} or {"codes": [...]}: not a labelling
            return None
        lex = get_lexicon()
        codes: set[str] = set()
        for g in CE_GROUPS:
            v = _ci(obj, g)
            if isinstance(v, list):
                codes |= {str(x).strip() for x in v}
            elif v not in (None, "", []):
                return None
        known = {c for c in codes if c in lex}
        return {g: {c for c in known if ce_group(c) == g} for g in CE_GROUPS}, sorted(codes - known)

    def score_batch(self, candidates, references):
        texts = sorted(set(candidates) | set(references))
        logged = run_collect(self.client, self._label_requests(texts), self.log_dir(), "ce_f1 labels")

        def labels(t: str):
            for suf in ("", "|retry"):
                row = logged.get(text_key("ce", t) + suf)
                lab = self.labels_of(parse_json(row["output"])) if row else None
                if lab is not None:
                    return lab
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
            per = {g: set_f1(lc[0][g], lr[0][g]) for g in CE_GROUPS}
            out.append(ScoreResult(statistics.mean(per.values()),
                                   {"per_group": per, "cand": {g: sorted(lc[0][g]) for g in CE_GROUPS},
                                    "ref": {g: sorted(lr[0][g]) for g in CE_GROUPS},
                                    "unknown_codes": {"cand": lc[1], "ref": lr[1]}}))
        return out


RUBRIC_METRICS = ["report_score", "gem_grounded", "deepecgtok", "ecg_llm", "ce_f1"]
