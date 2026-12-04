"""Error insertion (mục 5.2): diagnostic error functions, consistency table, L0/L1/L2 design."""
from __future__ import annotations

import random
from collections import Counter

from ecgmeta.config import all_error_types, thresholds
from ecgmeta.ecgerr import checker_a
from ecgmeta.ecgerr import struct as S
from ecgmeta.ecgerr.consistency import apply_on_add, contradictions, measurement_excluded
from ecgmeta.ecgerr.errors import DIAGNOSTIC_FUNCS, touched
from ecgmeta.ecgerr.levels import FIELD_ERROR_TYPE, classify_change, generate_field, severity_for


def test_every_error_type_is_generated(records):
    rng = random.Random(0)
    seen = Counter()
    for rec in records.values():
        s = S.base_struct(rec)
        for et, fn in DIAGNOSTIC_FUNCS.items():
            for sn, det in fn(s, rng):
                assert det["error_type"] == et
                assert det.get("severity") in ("critical", "significant", "minor")
                assert checker_a.diff(checker_a.canon_struct(s), checker_a.canon_struct(sn)), (et, det)
                codes, fields = touched(det)
                assert codes or fields
                seen[et] += 1
    assert set(DIAGNOSTIC_FUNCS) <= set(seen), set(DIAGNOSTIC_FUNCS) - set(seen)
    meas_types = {"interval", "qtc", "axis", "hr"}
    assert set(all_error_types()) == set(DIAGNOSTIC_FUNCS) | meas_types


def test_consistency_on_add():
    s = {"findings": [{"code": "SR", "certainty": "definite", "negated": False}], "meas": {"PR": 160, "QRS": 96, "HR": 70}}
    S.add_code(s, "AFIB")
    apply_on_add(s, "AFIB")
    assert "PR" not in s["meas"] and not S.has(s, "SR")
    s = {"findings": [], "meas": {"QRS": 100}}
    S.add_code(s, "CLBBB")
    apply_on_add(s, "CLBBB")
    assert s["meas"]["QRS"] == 130
    s = {"findings": [], "meas": {"PR": 180}}
    S.add_code(s, "1AVB")
    apply_on_add(s, "1AVB")
    assert s["meas"]["PR"] == 220


def test_contradiction_rules():
    ids = {x["id"] for x in contradictions({"AFIB"}, {"PR": 160})}
    assert "afib_with_pr" in ids
    ids = {x["id"] for x in contradictions({"CLBBB"}, {"QRS": 100})}
    assert "bbb_narrow_qrs" in ids
    assert contradictions({"SR"}, {"PR": 160, "QRS": 90}) == []


def test_measurement_exclusion():
    s = {"findings": [{"code": "1AVB", "certainty": "definite", "negated": False}], "meas": {"PR": 230}}
    assert measurement_excluded(s, "PR")
    assert not measurement_excluded(s, "QRS")


def test_classify_change_and_severity():
    assert classify_change("QRS", 100, 108) == "L0"
    assert classify_change("QRS", 90, 115) == "L1"
    assert classify_change("QRS", 110, 125) == "L2"
    assert classify_change("HR", 70, 74) == "L0"
    assert classify_change("AXIS", 80, 100) == "L2"
    assert classify_change("AXIS", -20, -40) == "L2"
    assert severity_for("QRS", "L1") == "minor"
    assert severity_for("QRS", "L2") == "significant"
    assert severity_for("QTc", "L2", new=530, old=480) == "critical"
    assert severity_for("QRS", "L0") == "none"


def test_level_design_matched_pairs(records):
    structs = {eid: S.base_struct(r) for eid, r in records.items()}
    rng = random.Random(1)
    for field in ("PR", "QRS", "QTc", "AXIS", "HR"):
        out = generate_field(structs, field, rng, max_pairs_per_cell=5, n_l0=10)
        assert out, field
        tol = thresholds()["tolerances"][field]
        by_pid: dict[str, list[dict]] = {}
        for eid, sn, det in out:
            assert FIELD_ERROR_TYPE[field] == det["error_type"]
            old, new = structs[eid]["meas"][field], sn["meas"][field]
            assert abs(new - old) == abs(det["delta"])
            assert (new > old) == (det["direction"] == "up")
            if det["level"] == "L0":
                assert abs(new - old) <= tol
            else:
                assert abs(new - old) > tol
                by_pid.setdefault(det["pair_id"], []).append(det)
        for pid, ds in by_pid.items():
            assert sorted(d["level"] for d in ds) == ["L1", "L2"], pid
            assert len({abs(d["delta"]) for d in ds}) == 1, pid
