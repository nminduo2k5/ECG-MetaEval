"""Measurement regex (mục 5.4) and meaning-preserving controls (mục 5.5)."""
from __future__ import annotations

from ecgmeta.ecgerr import checker_a, measure_regex, render
from ecgmeta.ecgerr.controls import abbrev_swap, make_controls, reorder, units


def test_extract_ms_and_seconds():
    v, conf = measure_regex.extract_dict(
        "Sinus rhythm at 72 bpm. PR interval 160 ms, QRS duration of 0.096 s, QTc 420 ms. QRS axis -30 degrees.")
    assert v == {"HR": 72, "PR": 160, "QRS": 96, "QTc": 420, "AXIS": -30}
    assert conf == []


def test_extract_variants():
    v, _ = measure_regex.extract_dict("Heart rate 58. PQ 0.21 s. QT/QTc 380/412 ms. Axis +95°.")
    assert v["HR"] == 58 and v["PR"] == 210 and v["QT"] == 380 and v["QTc"] == 412 and v["AXIS"] == 95
    # "QRS axis" must not be read as a QRS duration; "PR prolongation" is not a PR value
    v, _ = measure_regex.extract_dict("QRS axis 60. PR prolongation.")
    assert "QRS" not in v and "PR" not in v and v["AXIS"] == 60


def test_conflicting_values_are_reported():
    _, conf = measure_regex.extract_dict("QRS 96 ms. QRS duration 136 ms.")
    assert conf == ["QRS"]


def test_unit_roundtrip():
    t = "PR 160 ms, QRS 96 ms, QTc 420 ms."
    s = measure_regex.ms_to_s_text(t)
    assert "0.096 s" in s and "0.160 s" in s
    assert measure_regex.extract_dict(s)[0] == measure_regex.extract_dict(t)[0]
    assert measure_regex.s_to_ms_text(s).replace(" ms", "ms") == t.replace(" ms", "ms")


def test_controls_preserve_content(records):
    from ecgmeta.ecgerr import struct as S

    n_kept = {"abbrev": 0, "reorder": 0, "units": 0}
    n_total = 0
    for eid, rec in list(records.items())[:60]:
        s = S.base_struct(rec)
        cpos = render.render(s, eid)
        for c in make_controls(cpos, seed=eid):
            n_total += 1
            if c["kept"]:
                n_kept[c["control_type"]] += 1
                assert checker_a.parse(c["text"]).canon() == checker_a.parse(cpos).canon()
                assert c["text"] != cpos
    assert all(v > 0 for v in n_kept.values()), n_kept
    assert sum(n_kept.values()) / n_total >= 0.9, (n_kept, n_total)


def test_individual_controls():
    t = "Atrial fibrillation. Left bundle branch block. QRS 140 ms."
    a = abbrev_swap(t)
    assert a is not None and a != t
    assert checker_a.parse(a).canon() == checker_a.parse(t).canon()
    r = reorder(t, seed=3)
    assert sorted(r.split(". ")) != [] and r != t
    u = units(t)
    assert "0.140 s" in u
