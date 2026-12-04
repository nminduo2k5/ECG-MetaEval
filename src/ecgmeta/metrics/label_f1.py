"""Label metrics built on extractor B (mục 6.1 #6, #7).

SCP-label F1   : extractor B (per sentence) -> set of labels {code} ∪ {NEG:code}; F1(cand, ref)
F1-ECGBERT     : original weights if the ECG-LENS authors send them; otherwise the reproduction
                 (4 heads: superclass / subclass / rhythm / form), mean F1 over heads ("bản tái tạo").
Both sides empty -> 1.0 (nothing to find, nothing found)."""
from __future__ import annotations

from .base import Metric, ScoreResult, register


def set_f1(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    tp = len(a & b)
    p, r = tp / len(a), tp / len(b)
    return 0.0 if tp == 0 else 2 * p * r / (p + r)


@register("scp_f1")
class SCPLabelF1(Metric):
    name, family = "scp_f1", "label"

    def __init__(self, checkpoint: str | None = None, device: str | None = None) -> None:
        from ..extractor_b.model import load_extractor_b

        self.b = load_extractor_b(checkpoint, device=device)

    def config(self):
        return {"extractor": "B", **self.b.info()}

    def score_batch(self, candidates, references):
        ec = self.b.extract_labels(list(candidates))
        er = self.b.extract_labels(list(references))
        return [ScoreResult(set_f1(c, r), {"cand": sorted(c), "ref": sorted(r)}) for c, r in zip(ec, er)]


@register("f1_ecgbert")
class F1ECGBERT(Metric):
    name, family = "f1_ecgbert", "label"

    def __init__(self, checkpoint: str | None = None, device: str | None = None) -> None:
        from ..extractor_b.model import load_heads_model

        self.m = load_heads_model(checkpoint, device=device)
        self.reconstruction = not self.m.original

    def config(self):
        return {"original_weights": self.m.original, **self.m.info()}

    def score_batch(self, candidates, references):
        pc = self.m.predict_heads(list(candidates))
        pr = self.m.predict_heads(list(references))
        out = []
        for c, r in zip(pc, pr):
            per = {h: set_f1(c[h], r[h]) for h in c}
            out.append(ScoreResult(sum(per.values()) / len(per), {"per_head": per,
                                                                  "cand": {h: sorted(v) for h, v in c.items()},
                                                                  "ref": {h: sorted(v) for h, v in r.items()}}))
        return out
