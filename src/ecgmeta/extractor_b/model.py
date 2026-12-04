"""Inference wrappers for extractor B and the F1-ECGBERT reproduction (mục 6.3).

Extractor B = multi-label *mention* detector over the 71 SCP codes, applied per sentence.
Polarity and certainty are decided per sentence by cue words (a sentence-level rule, deliberately
different from checker A's NegEx window, so that B stays independent of A):
    a sentence containing a negation cue -> every code in it is negated
    a sentence containing a certainty cue -> every code in it gets that certainty
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

from ..config import PATHS

NEG_SENT = re.compile(r"\b(no|not|without|absence|absent|negative for|ruled out|free of)\b", re.IGNORECASE)
POSS_SENT = re.compile(r"\b(possible|possibly|consider|cannot rule out|cannot exclude|cannot be excluded|questionable|suggestion of|borderline)\b", re.IGNORECASE)
PROB_SENT = re.compile(r"\b(probable|probably|likely|suggestive)\b", re.IGNORECASE)
SENT_SPLIT = re.compile(r"(?<=[.;!?])\s+|\n+")


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in SENT_SPLIT.split(text or "") if s.strip()]


class _HFMultiLabel:
    def __init__(self, ckpt: Path, device: str | None = None) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.ckpt = Path(ckpt)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(self.ckpt)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.ckpt).to(self.device).eval()
        self.labels: list[str] = json.loads((self.ckpt / "labels.json").read_text())
        thr_path = self.ckpt / "thresholds.json"
        self.thresholds = json.loads(thr_path.read_text()) if thr_path.exists() else {l: 0.5 for l in self.labels}
        info = self.ckpt / "train_info.json"
        self._info = json.loads(info.read_text()) if info.exists() else {}

    def predict(self, texts: list[str], batch_size: int = 64, max_length: int = 256) -> list[set[str]]:
        import torch

        out: list[set[str]] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            enc = self.tok(batch, padding=True, truncation=True, max_length=max_length, return_tensors="pt").to(self.device)
            with torch.no_grad():
                probs = torch.sigmoid(self.model(**enc).logits).cpu().numpy()
            for row in probs:
                out.append({l for l, p in zip(self.labels, row) if p >= self.thresholds.get(l, 0.5)})
        return out

    def info(self) -> dict:
        return {"checkpoint": str(self.ckpt), **{k: v for k, v in self._info.items() if k in ("base_model", "epochs", "n_train", "created")}}


class ExtractorB(_HFMultiLabel):
    def extract(self, texts: list[str]) -> list[dict[str, tuple[str, bool]]]:
        flat, owner = [], []
        for i, t in enumerate(texts):
            for s in split_sentences(t):
                flat.append(s)
                owner.append(i)
        preds = self.predict(flat) if flat else []
        res: list[dict[str, tuple[str, bool]]] = [dict() for _ in texts]
        for s, i, codes in zip(flat, owner, preds):
            neg = bool(NEG_SENT.search(s))
            cert = "possible" if POSS_SENT.search(s) else "probable" if PROB_SENT.search(s) else "definite"
            for c in codes:
                res[i].setdefault(c, (cert, neg))
        return res

    def extract_labels(self, texts: list[str]) -> list[set[str]]:
        return [{(f"NEG:{c}" if neg else c) for c, (_, neg) in d.items()} for d in self.extract(texts)]


class HeadsModel(_HFMultiLabel):
    """Labels are prefixed by head: SUP:, SUB:, RHY:, FORM:."""

    HEADS = {"SUP": "superclass", "SUB": "subclass", "RHY": "rhythm", "FORM": "form"}

    def __init__(self, ckpt: Path, device: str | None = None, original: bool = False) -> None:
        super().__init__(ckpt, device)
        self.original = original

    def predict_heads(self, texts: list[str]) -> list[dict[str, set[str]]]:
        out = []
        for labels in self.predict(texts):
            d = {h: set() for h in self.HEADS.values()}
            for l in labels:
                pre, _, val = l.partition(":")
                if pre in self.HEADS:
                    d[self.HEADS[pre]].add(val)
            out.append(d)
        return out


@lru_cache(maxsize=2)
def load_extractor_b(checkpoint: str | None = None, device: str | None = None) -> ExtractorB:
    ckpt = Path(checkpoint) if checkpoint else PATHS.checkpoints_dir / "extractor_b"
    if not (ckpt / "labels.json").exists():
        raise FileNotFoundError(f"extractor B checkpoint not found at {ckpt}. Train it: python scripts/08_train_extractor_b.py")
    return ExtractorB(ckpt, device)


@lru_cache(maxsize=2)
def load_heads_model(checkpoint: str | None = None, device: str | None = None) -> HeadsModel:
    if checkpoint:
        return HeadsModel(Path(checkpoint), device, original=False)
    orig = PATHS.checkpoints_dir / "f1_ecgbert_original"
    if (orig / "labels.json").exists():
        # TODO: adapt if the ECG-LENS authors' weights come in another format.
        return HeadsModel(orig, device, original=True)
    repro = PATHS.checkpoints_dir / "f1_ecgbert_repro"
    if not (repro / "labels.json").exists():
        raise FileNotFoundError(f"F1-ECGBERT weights not found ({orig} or {repro}). Train: python scripts/08_train_extractor_b.py")
    return HeadsModel(repro, device, original=False)
