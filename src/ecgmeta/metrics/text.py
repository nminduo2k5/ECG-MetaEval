"""Text-overlap metrics: BLEU-4, ROUGE-L, METEOR, CIDEr-D (mục 6.1 #1-4).

Configuration matches đề cương mục 2.7 (checked): rouge_scorer.RougeScorer(['rougeL']) default
(no stemmer, fmeasure) and sacrebleu.sentence_bleu(cand, [ref]) default (score on 0-100)."""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

from .base import Metric, ScoreResult, register


@register("bleu4")
class BLEU4(Metric):
    name, family = "bleu4", "text"

    def config(self):
        import sacrebleu

        return {"impl": "sacrebleu.sentence_bleu default", "version": sacrebleu.__version__}

    def score_one(self, candidate, reference):
        import sacrebleu

        b = sacrebleu.sentence_bleu(candidate, [reference])
        return ScoreResult(float(b.score), {"precisions": b.precisions, "bp": b.bp})


@register("rougeL")
class RougeL(Metric):
    name, family = "rougeL", "text"

    def __init__(self) -> None:
        from rouge_score import rouge_scorer

        self._s = rouge_scorer.RougeScorer(["rougeL"])

    def config(self):
        return {"impl": "rouge_score.RougeScorer(['rougeL']) default, fmeasure", "use_stemmer": False}

    def score_one(self, candidate, reference):
        s = self._s.score(reference, candidate)["rougeL"]
        return ScoreResult(float(s.fmeasure), {"p": s.precision, "r": s.recall})


@register("meteor")
class Meteor(Metric):
    name, family = "meteor", "text"

    def config(self):
        import nltk

        return {"impl": "nltk.translate.meteor_score.meteor_score", "tokenizer": "lowercase regex \\w+|[^\\w\\s]",
                "nltk": nltk.__version__}

    @staticmethod
    def _tok(s: str) -> list[str]:
        return re.findall(r"\w+|[^\w\s]", s.lower())

    def score_one(self, candidate, reference):
        from nltk.translate.meteor_score import meteor_score

        return ScoreResult(float(meteor_score([self._tok(reference)], self._tok(candidate))))


@register("ciderD")
class CiderD(Metric):
    """CIDEr-D as in pycocoevalcap (n=4, sigma=6, clipping, x10), with document frequencies fixed
    on the whole reference corpus (call fit(references) once; mục 6.1: IDF on all references)."""

    name, family = "ciderD", "text"

    def __init__(self, n: int = 4, sigma: float = 6.0) -> None:
        self.n, self.sigma = n, sigma
        self.df: Counter = Counter()
        self.ref_len = 0.0

    def config(self):
        return {"impl": "CIDEr-D re-implementation of pycocoevalcap cider_scorer", "n": self.n, "sigma": self.sigma,
                "df_corpus_size": int(round(math.exp(self.ref_len))) if self.ref_len else 0}

    @staticmethod
    def _tok(s: str) -> list[str]:
        return re.findall(r"\w+", s.lower())

    def _ngrams(self, words: list[str]) -> Counter:
        c = Counter()
        for k in range(1, self.n + 1):
            for i in range(len(words) - k + 1):
                c[tuple(words[i:i + k])] += 1
        return c

    def fit(self, references: list[str]) -> "CiderD":
        uniq = sorted(set(references))
        self.df = Counter()
        for r in uniq:
            for ng in set(self._ngrams(self._tok(r))):
                self.df[ng] += 1
        self.ref_len = math.log(float(max(1, len(uniq))))
        return self

    def _vec(self, cnts: Counter):
        vec = [defaultdict(float) for _ in range(self.n)]
        norm = [0.0] * self.n
        length = 0
        for ng, tf in cnts.items():
            k = len(ng) - 1
            df = math.log(max(1.0, float(self.df.get(ng, 0.0))))
            vec[k][ng] = float(tf) * (self.ref_len - df)
            norm[k] += vec[k][ng] ** 2
            if k == 1:
                length += tf
        return vec, [math.sqrt(x) for x in norm], length

    def _sim(self, vh, vr, nh, nr, lh, lr):
        delta = float(lh - lr)
        val = [0.0] * self.n
        for k in range(self.n):
            for ng, c in vh[k].items():
                val[k] += min(vh[k][ng], vr[k].get(ng, 0.0)) * vr[k].get(ng, 0.0)
            if nh[k] != 0 and nr[k] != 0:
                val[k] /= nh[k] * nr[k]
            val[k] *= math.e ** (-(delta ** 2) / (2 * self.sigma ** 2))
        return val

    def score_one(self, candidate, reference):
        if not self.df:
            raise RuntimeError("CiderD.fit(all_references) must be called first")
        vh, nh, lh = self._vec(self._ngrams(self._tok(candidate)))
        vr, nr, lr = self._vec(self._ngrams(self._tok(reference)))
        s = sum(self._sim(vh, vr, nh, nr, lh, lr)) / self.n
        return ScoreResult(float(s * 10.0))
