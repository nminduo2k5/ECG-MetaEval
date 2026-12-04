"""Checker A (mục 5.4): a template rendered from a structure must parse back to exactly that structure,
for every SCP code x certainty x negation x style. This is what makes the keep rule meaningful."""
from __future__ import annotations

import random

import pytest

from ecgmeta.ecgerr import checker_a, render
from ecgmeta.ecgerr.lexicon import get_lexicon

MEAS = {"HR": 72, "PR": 160, "QRS": 96, "QTc": 420, "AXIS": -30}


def _struct(code: str, cert: str, neg: bool) -> dict:
    fs = [] if code == "SR" else [{"code": "SR", "certainty": "definite", "negated": False}]
    fs.append({"code": code, "certainty": cert, "negated": neg})
    if code != "STE_":
        fs.append({"code": "STE_", "certainty": "definite", "negated": True})
    return {"findings": fs, "meas": dict(MEAS)}


def test_lexicon_covers_71_codes():
    lex = get_lexicon()
    assert len(lex.codes) == 71


@pytest.mark.parametrize("cert,neg", [("definite", False), ("probable", False), ("possible", False), ("definite", True)])
def test_roundtrip_every_code(cert, neg):
    bad = []
    for code in get_lexicon().codes:
        for seed in range(12):
            s = _struct(code, cert, neg)
            txt = render.render(s, seed)
            p = checker_a.parse(txt)
            if p.canon() != checker_a.canon_struct(s) or not p.clean:
                bad.append((code, seed, txt, checker_a.diff(checker_a.canon_struct(s), p.canon())))
    assert not bad, f"{len(bad)} roundtrip failures, e.g. {bad[:3]}"


def test_roundtrip_random_multicode(records):
    """Random multi-finding structures (several codes, mixed certainty / negation)."""
    from ecgmeta.ecgerr import struct as S

    bad = []
    for eid, rec in records.items():
        s = S.base_struct(rec)
        for seed in range(4):
            txt = render.render(s, seed * 101 + eid)
            p = checker_a.parse(txt)
            if p.canon() != checker_a.canon_struct(s):
                bad.append((eid, txt, checker_a.diff(checker_a.canon_struct(s), p.canon())))
    assert not bad, bad[:3]


def test_negation_window_and_post_cues():
    assert checker_a.parse("No ST elevation.").codes["STE_"] == ("definite", True)
    assert checker_a.parse("ST elevation is absent.").codes["STE_"][1] is True
    p = checker_a.parse("Sinus rhythm. Atrial fibrillation cannot be excluded.")
    assert p.codes["SR"] == ("definite", False)
    assert p.codes["AFIB"] == ("possible", False)
    # a cue in one sentence must not leak into the next one
    p = checker_a.parse("Probable left ventricular hypertrophy. Sinus rhythm.")
    assert p.codes["LVH"][0] == "probable" and p.codes["SR"][0] == "definite"


def test_check_triple_keep_rules(records):
    from ecgmeta.ecgerr import struct as S
    from ecgmeta.ecgerr.errors import DIAGNOSTIC_FUNCS

    rec = next(r for r in records.values() if {"SR", "IMI"} <= {x["code"] for x in r["scp"]})
    s = S.base_struct(rec)
    sa, sb, R, cpos = render.render_pair_styles(s, 1, 2)
    assert R != cpos
    (sn, det), *_ = DIAGNOSTIC_FUNCS["mi_location"](s, random.Random(0))
    cneg = render.render(sn, sb)
    ok = checker_a.check_triple(R, cpos, cneg, s, sn)
    assert ok.kept, ok.reason
    # a C- carrying an extra, undeclared change must be rejected
    bad = checker_a.check_triple(R, cpos, cneg + " Left ventricular hypertrophy.", s, sn)
    assert not bad.kept
    # C- identical to C+ (no error) must be rejected
    assert not checker_a.check_triple(R, cpos, cpos, s, sn).kept


def test_rate_implying_phrase_is_read_but_never_written():
    """'Normal sinus rhythm' / 'NSR' imply 60-100 bpm; PTB-XL SR records go below 60 and above 100.
    Checker A reads them, but templates and controls never write them, and a candidate may not add them."""
    lex = get_lexicon()
    assert checker_a.parse("Normal sinus rhythm. NSR.").codes == {"SR": ("definite", False)}
    assert "normal sinus rhythm" not in lex.full_phrases("SR") and "NSR" not in lex.abbrevs("SR")
    assert "sinus rhythm" in lex.full_phrases("SR") and not lex.renderable("Normal sinus rhythm")
    s = {"findings": [{"code": "SR", "certainty": "definite", "negated": False}], "meas": {"HR": 54}}
    for seed in range(300):
        txt = render.render(s, seed).lower()
        assert "normal sinus" not in txt and "nsr" not in txt.replace(".", " ").split(), txt
    R, cpos = "Sinus rhythm. Rate 54/min.", "Normal sinus rhythm. HR 54 bpm."     # an LLM adding "normal"
    res = checker_a.check_triple(R, cpos, None, s, None)
    assert not res.pos_kept and "render_exclude" in res.reason
    # MIMIC-style: R itself (real machine text) has the phrase -> candidates may keep it
    assert checker_a.check_triple(cpos, "Normal sinus rhythm. Rate 54/min.", None, s, None).pos_kept


def test_render_exclude_must_name_an_existing_phrase():
    from ecgmeta.ecgerr.lexicon import Lexicon

    with pytest.raises(ValueError):
        Lexicon({"SR": {"phrases": ["sinus rhythm"], "abbrev": ["SR"], "render_exclude": ["normal sinus rythm"]}})
    with pytest.raises(ValueError):
        Lexicon({"SR": {"phrases": ["sinus rhythm"], "render_exclude": ["sinus rhythm"]}})
