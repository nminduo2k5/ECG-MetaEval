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


def test_fascicular_block_blocks_qrs_edits():
    """Part III e237: LAFB/LPFB criterion 4 is QRS < 120 ms, so raising QRS would contradict the statement."""
    from ecgmeta.ecgerr.consistency import mimic_measurement_excluded

    for code in ("LAFB", "LPFB"):
        s = {"findings": [{"code": "SR", "certainty": "definite", "negated": False},
                          {"code": code, "certainty": "definite", "negated": False}], "meas": {"QRS": 104, "AXIS": -50}}
        assert measurement_excluded(s, "QRS") and measurement_excluded(s, "AXIS"), code
        assert not measurement_excluded(s, "PR"), code
    assert mimic_measurement_excluded("Sinus rhythm. Left anterior fascicular block.", "QRS")
    assert mimic_measurement_excluded("Sinus rhythm. Left anterior hemiblock.", "QRS")
    assert not mimic_measurement_excluded("Sinus rhythm. Borderline T wave changes.", "QRS")


def test_normal_ecg_blocks_measurement_edits():
    """Decision 28: 'Normal ECG' depends on every measurement, so NORM ECGs get no L1/L2 edits."""
    from ecgmeta.ecgerr.consistency import mimic_measurement_excluded

    s = {"findings": [{"code": "SR", "certainty": "definite", "negated": False},
                      {"code": "NORM", "certainty": "definite", "negated": False}], "meas": {"PR": 160, "QRS": 90}}
    for field in ("PR", "QRS", "QTc", "QT", "AXIS", "HR"):
        assert measurement_excluded(s, field), field
    for field in ("PR", "QRS", "QTc", "AXIS", "HR"):
        assert mimic_measurement_excluded("Sinus rhythm\nNormal ECG", field), field
        assert mimic_measurement_excluded("Sinus rhythm. ECG within normal limits.", field), field
        assert not mimic_measurement_excluded("Sinus rhythm\nAbnormal ECG", field), field


def test_consistency_closes_af_bbb_avb_gaps():
    """Decision 28 (proposal 6.1: switching to AFIB drops the PR interval and the P-wave description)."""
    def mk(*codes, **meas):
        return {"findings": [{"code": c, "certainty": "definite", "negated": False} for c in codes], "meas": dict(meas)}

    for target in ("AFIB", "AFLT"):
        s = mk("SR", "NORM", "1AVB", "LPR", "LAO/LAE", "RAO/RAE", "PAC", "WPW", "PVC", PR=210, QRS=90)
        S.add_code(s, target)
        apply_on_add(s, target)
        assert S.codes(s) == {target, "PVC"}, (target, S.codes(s))
        assert "PR" not in s["meas"]
    s = mk("CRBBB", "LAFB", "LPFB", QRS=130)
    S.replace_code(s, "CRBBB", "CLBBB")
    apply_on_add(s, "CLBBB")
    assert S.codes(s) == {"CLBBB"}
    s = mk("SR", "1AVB", "LPR", PR=230)
    S.replace_code(s, "1AVB", "3AVB")
    apply_on_add(s, "3AVB")
    assert S.codes(s) == {"SR", "3AVB"} and "PR" not in s["meas"]
    # NORM survives a finding that often co-occurs with it (PTB-XL: SBRAD with NORM 55 %)
    s = mk("SR", "NORM", HR=55)
    S.replace_code(s, "SR", "SBRAD")
    apply_on_add(s, "SBRAD")
    assert S.has(s, "NORM")


def test_rhythm_and_bbb_swaps_never_keep_normal_ecg(records):
    rng = random.Random(0)
    for rec in records.values():
        s = S.base_struct(rec)
        if not S.has(s, "NORM"):
            continue
        for fn in (DIAGNOSTIC_FUNCS["rhythm_sub"], DIAGNOSTIC_FUNCS["bbb_swap"], DIAGNOSTIC_FUNCS["avb_grade"]):
            for sn, det in fn(s, rng):
                if det["new"] in ("AFIB", "AFLT", "CLBBB", "CRBBB", "1AVB", "2AVB", "3AVB"):
                    assert not S.has(sn, "NORM"), det


def test_contradiction_keeps_only_its_one_field():
    """Decision 28: the deliberate contradiction keeps one dependent field; every other field follows the table."""
    s = {"findings": [{"code": c, "certainty": "definite", "negated": False} for c in ("SR", "NORM", "LAO/LAE", "LAFB")],
         "meas": {"PR": 170, "QRS": 100, "HR": 72}}
    made = {det["new"]: (sn, det) for sn, det in DIAGNOSTIC_FUNCS["contradiction"](s, random.Random(0))}
    sn, det = made["AFIB"]
    assert sn["meas"]["PR"] == 170 and not S.has(sn, "LAO/LAE") and not S.has(sn, "NORM")
    assert det["contradiction_ids"] == ["afib_with_pr"]
    sn, det = made["CLBBB"]
    assert sn["meas"]["QRS"] == 100 and not S.has(sn, "LAFB")
    assert det["contradiction_ids"] == ["bbb_narrow_qrs"]


def test_no_first_degree_block_fabricated_on_af():
    s = {"findings": [{"code": "AFIB", "certainty": "definite", "negated": False}], "meas": {"QRS": 90}}
    made = {det["new"] for _, det in DIAGNOSTIC_FUNCS["fabrication"](s, random.Random(0))}
    assert "1AVB" not in made and made


def test_children_get_no_measurement_errors(records):
    """The thresholds are adult values (Part III: 'older than 16 years'); age unknown is not excluded."""
    base = next(r for r in records.values() if {c["code"] for c in r["scp"]} == {"SR", "IMI", "STD_"})
    for age, excluded in ((4, True), (16, True), (17, False), (None, False)):
        s = S.base_struct({**base, "age": age})
        assert s["age"] == age
        for field in ("PR", "QRS", "QTc", "AXIS", "HR"):
            assert measurement_excluded(s, field) is excluded, (age, field)
    structs = {eid: S.base_struct({**r, "age": 12} if eid % 2 else r) for eid, r in records.items()}
    for field in ("PR", "QRS", "QTc", "AXIS", "HR"):
        out = generate_field(structs, field, random.Random(3), max_pairs_per_cell=5, n_l0=10)
        assert out and all(eid % 2 == 0 for eid, _, _ in out), field


def test_sex_specific_qtc_flag_needs_known_sex():
    from ecgmeta.ecgerr.levels import _detail

    assert _detail("QTc", 440, 470, "L2", 30, "up", "U", None)["crosses_threshold_sex"] is None
    assert _detail("QTc", 440, 470, "L1", 30, "up", "M", None)["crosses_threshold_sex"] is True    # >= 450
    assert _detail("QTc", 440, 455, "L1", 15, "up", "F", None)["crosses_threshold_sex"] is False   # not >= 460
    assert _detail("QRS", 100, 125, "L2", 25, "up", "U", None)["crosses_threshold_sex"] is False


def test_sex_specific_qtc_limits_are_inclusive():
    """Decision 3 (thầy duyệt 06/12/2026): >= 450 ms (men) / >= 460 ms (women), as Part IV e246 says."""
    from ecgmeta.ecgerr.levels import _detail, abnormal

    assert abnormal("QTc", 450, "M", "sex") and not abnormal("QTc", 449, "M", "sex")
    assert abnormal("QTc", 460, "F", "sex") and not abnormal("QTc", 459, "F", "sex")
    assert not abnormal("QTc", 500, None)                     # primary analysis unchanged: > 500
    assert _detail("QTc", 440, 450, "L1", 10, "up", "M", None)["crosses_threshold_sex"] is True
    assert _detail("QTc", 445, 460, "L1", 15, "up", "F", None)["crosses_threshold_sex"] is True
    assert _detail("QTc", 445, 459, "L1", 14, "up", "F", None)["crosses_threshold_sex"] is False


def test_classify_change_and_severity():
    assert classify_change("QRS", 100, 108) == "L0"
    assert classify_change("QRS", 90, 115) == "L1"
    assert classify_change("QRS", 110, 125) == "L2"
    assert classify_change("HR", 70, 74) == "L0"
    assert classify_change("AXIS", 80, 100) == "L2"
    assert classify_change("AXIS", -20, -40) == "L2"
    # Bảng 14: a change of side is L2 even inside the tolerance (QTc tolerance 25, PR / QRS tolerance 10)
    assert classify_change("QTc", 490, 510) == "L2"
    assert classify_change("PR", 196, 204) == "L2"
    assert classify_change("QRS", 116, 124) == "L2"
    assert classify_change("QRS", 112, 119) == "L0"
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
