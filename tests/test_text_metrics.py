"""Text metrics with the exact configuration of đề cương mục 2.7 (sacrebleu 2.6.0, rouge-score 0.1.2)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ecgmeta.metrics.base import get_metric

FIXTURE = Path(__file__).parent / "fixtures" / "de_cuong_2_7.json"


def test_versions_pinned():
    import sacrebleu

    assert sacrebleu.__version__ == "2.6.0"


def test_basic_properties():
    for name in ("bleu4", "rougeL", "ciderD"):
        m = get_metric(name)
        if name == "ciderD":
            m.fit(["sinus rhythm normal ecg", "atrial fibrillation with rapid ventricular response", "sinus rhythm left axis"])
        same = m.score("sinus rhythm normal ecg", "sinus rhythm normal ecg")
        diff = m.score("atrial fibrillation", "sinus rhythm normal ecg")
        assert same > diff, name


def test_rouge_default_config():
    from rouge_score import rouge_scorer

    m = get_metric("rougeL")
    c, r = "Sinus rhythm, QRS 96 ms.", "Sinus rhythm. QRS duration 96 ms."
    ref = rouge_scorer.RougeScorer(["rougeL"]).score(r, c)["rougeL"].fmeasure
    assert m.score(c, r) == pytest.approx(ref)


@pytest.mark.skipif(not FIXTURE.exists(), reason="chép ví dụ mục 2.7 của đề cương vào tests/fixtures/de_cuong_2_7.json")
def test_de_cuong_example_2_7():
    d = json.loads(FIXTURE.read_text(encoding="utf-8"))
    rl, bl = get_metric("rougeL"), get_metric("bleu4")
    assert [round(rl.score(c, d["reference"]), 3) for c in d["candidates"]] == d["expected_rougeL"]
    assert [round(bl.score(c, d["reference"]), 1) for c in d["candidates"]] == d["expected_bleu"]
