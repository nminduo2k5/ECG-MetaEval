"""Struct-Rule (mục 7): no LLM.

1. SCP codes by extractor B, measurements by regex.
2. Compare: missing -> omission; extra -> fabrication; same group, different member (IMI vs AMI,
   1AVB vs 3AVB, SR vs AFIB, CLBBB vs CRBBB) -> swap type; opposite polarity -> negation; different
   certainty -> certainty; measurements by tolerance/threshold (L0 ignored, L1, L2); internal
   contradictions checked on the candidate only (those also present in the reference are ignored).
3. Severity from RULES.md tables and the same aggregation as ECGJudge.
Notes (RULES.md): NORM missing in the candidate is not penalised on its own; a negative statement
present on one side only ("No ST elevation") is not an error.

Ceiling caveats (RULES.md §14):
- Struct-Rule, SCP-label F1 and F1-ECGBERT (bản tái tạo) share the SCP dictionary with the template part, and
  extractor B and the F1-ECGBERT reproduction were trained on template-rendered sentences / reports
  (extractor_b/train.py): on template triples read them as a ceiling; conclusions must hold on the
  real-sentence bank part.
- METR-05: the measurement side uses the same regex (ecgerr.measure_regex) and the same contradictions() as
  checker A and the generator. On the four measurement types (interval, qtc, axis, hr) and on contradiction
  Struct-Rule is therefore near its ceiling by construction in EVERY realization (template, bank and LLM),
  not only on the template part. Whether to give it an independent measurement extractor or to report H7a/H7b
  once more without these five types is an open question for the advisor (RULES.md §14).
- METR-06: the bank sentences come from fold <= 8 ECGs, the same source as B's training data (original fold
  1-8 reports and 12SL statements), although B never saw the bank sentences themselves; B may still have an
  edge on the bank part (open question for the advisor, RULES.md §14).
"""
from __future__ import annotations

from ..config import taxonomy
from ..ecgerr import measure_regex
from ..ecgerr.consistency import contradictions
from ..judges.aggregate import aggregate, measurement_errors
from .base import Metric, ScoreResult, register


def _swap_groups() -> list[tuple[set[str], str]]:
    tx = taxonomy()
    groups = tx["code_groups"]
    return [(set(groups[g]), et) for g, et in tx["swap_group_error_type"].items()]


def compare_findings(ref: dict[str, tuple[str, bool]], cand: dict[str, tuple[str, bool]]) -> list[dict]:
    errors = []
    for c in sorted(set(ref) & set(cand)):
        (rc, rn), (cc, cn) = ref[c], cand[c]
        if rn != cn:
            errors.append({"type": "negation", "code": c, "explanation": f"{c}: {'absent' if rn else 'present'} -> {'absent' if cn else 'present'}"})
        elif not rn and rc != cc:
            errors.append({"type": "certainty", "code": c, "explanation": f"{c}: {rc} -> {cc}"})
    ref_pos = {c for c, (_, n) in ref.items() if not n}
    cand_pos = {c for c, (_, n) in cand.items() if not n}
    missing = sorted(c for c in ref_pos if c not in cand and c != "NORM")
    extra = sorted(c for c in cand_pos if c not in ref)
    for members, et in _swap_groups():
        ms = [c for c in missing if c in members]
        es = [c for c in extra if c in members]
        for a, b in zip(ms, es):
            errors.append({"type": et, "code": f"{a}->{b}", "explanation": f"{a} reported as {b}"})
            missing.remove(a)
            extra.remove(b)
    errors += [{"type": "omission", "code": c, "explanation": f"{c} omitted"} for c in missing]
    errors += [{"type": "fabrication", "code": c, "explanation": f"{c} not in reference"} for c in extra]
    return errors


def struct_rule_errors(ref_codes, cand_codes, ref_meas, cand_meas, sex=None) -> list[dict]:
    errors = compare_findings(ref_codes, cand_codes)
    errors += measurement_errors(ref_meas, cand_meas, sex)
    ref_pos = {c for c, (_, n) in ref_codes.items() if not n}
    cand_pos = {c for c, (_, n) in cand_codes.items() if not n}
    ref_ctr = {x["id"] for x in contradictions(ref_pos, ref_meas)}
    for x in contradictions(cand_pos, cand_meas):
        if x["id"] not in ref_ctr:
            errors.append({"type": "contradiction", "code": x["id"], "explanation": x["text"]})
    return errors


@register("struct_rule")
class StructRule(Metric):
    name, family = "struct_rule", "rule"

    def __init__(self, extractor: str = "B", checkpoint: str | None = None, device: str | None = None) -> None:
        self.extractor = extractor
        if extractor == "B":
            from ..extractor_b.model import load_extractor_b

            self._b = load_extractor_b(checkpoint, device=device)
        elif extractor == "A":  # ONLY for unit tests: violates A/B independence
            self.name = "struct_rule_A_TESTONLY"
        else:
            raise ValueError(extractor)

    def config(self):
        info = self._b.info() if self.extractor == "B" else {}
        return {"code_extractor": self.extractor, "measurements": "regex (measure_regex)", **info}

    def _codes(self, texts: list[str]) -> list[dict]:
        if self.extractor == "B":
            return self._b.extract(texts)
        from ..ecgerr import checker_a

        return [checker_a.parse(t).codes for t in texts]

    def score_batch(self, candidates, references):
        cc, rc = self._codes(list(candidates)), self._codes(list(references))
        out = []
        for c, r, ctext, rtext in zip(cc, rc, candidates, references):
            cm, _ = measure_regex.extract_dict(ctext)
            rm, _ = measure_regex.extract_dict(rtext)
            agg = aggregate(struct_rule_errors(r, c, rm, cm))
            out.append(ScoreResult(agg["score"], {"errors": agg["errors"], "explanation": agg["explanation"]}))
        return out
