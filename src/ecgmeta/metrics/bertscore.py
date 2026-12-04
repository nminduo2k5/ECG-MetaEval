"""BERTScore (mục 6.1 #5): biomedical BERT for English references; xlm-roberta-large for German
references (E8). Model id + layer are logged with every run."""
from __future__ import annotations

from ..config import models
from .base import Metric, ScoreResult, register


class _BERTScore(Metric):
    family = "embedding"
    encoder_key = "bert_biomed"

    def __init__(self, batch_size: int = 64, device: str | None = None) -> None:
        enc = models()["encoders"][self.encoder_key]
        self.model_type = enc["hf_id"]
        self.revision = enc.get("revision")
        self.num_layers = int(enc["bertscore_num_layers"])
        self.batch_size = batch_size
        self.device = device
        self._scorer = None

    @property
    def scorer(self):
        if self._scorer is None:
            from bert_score import BERTScorer

            from ..hf_pin import local_snapshot

            # local snapshot of the pinned commit (bert-score itself cannot take a revision)
            self._scorer = BERTScorer(model_type=local_snapshot(self.model_type, self.revision), num_layers=self.num_layers,
                                      batch_size=self.batch_size, device=self.device, rescale_with_baseline=False)
        return self._scorer

    def config(self):
        import bert_score

        return {"model_type": self.model_type, "revision": self.revision, "num_layers": self.num_layers, "rescale_with_baseline": False,
                "bert_score": bert_score.__version__, "score": "F1"}

    def score_batch(self, candidates, references):
        P, R, F = self.scorer.score(list(candidates), list(references))
        return [ScoreResult(float(f), {"P": float(p), "R": float(r)}) for p, r, f in zip(P.tolist(), R.tolist(), F.tolist())]


@register("bertscore")
class BERTScoreBiomed(_BERTScore):
    name = "bertscore"
    encoder_key = "bert_biomed"


@register("bertscore_xlmr")
class BERTScoreXLMR(_BERTScore):
    name = "bertscore_xlmr"
    encoder_key = "xlmr"
