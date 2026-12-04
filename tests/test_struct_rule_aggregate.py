"""Struct-Rule comparison (mục 7) and the shared deterministic aggregation (RULES.md mục 7)."""
from __future__ import annotations

import pytest

from ecgmeta.judges.aggregate import aggregate, measurement_errors
from ecgmeta.metrics.base import get_metric
from ecgmeta.metrics.struct_rule import compare_findings, struct_rule_errors


def _types(errs):
    return sorted(e["type"] for e in errs)


def test_compare_findings_error_types():
    ref = {"SR": ("definite", False), "IMI": ("definite", False), "1AVB": ("definite", False),
           "STE_": ("definite", True), "LVH": ("probable", False), "NORM": ("definite", False)}
    cand = {"SR": ("definite", False), "AMI": ("definite", False), "3AVB": ("definite", False),
            "STE_": ("definite", False), "LVH": ("definite", False), "PVC": ("definite", False)}
    errs = compare_findings(ref, cand)
    assert _types(errs) == ["avb_grade", "certainty", "fabrication", "mi_location", "negation"]
    # NORM omitted on its own is not an error; a negative on one side only is not an error
    assert compare_findings({"NORM": ("definite", False), "SR": ("definite", False)}, {"SR": ("definite", False)}) == []
    assert compare_findings({"STE_": ("definite", True)}, {}) == []


def test_measurements_tolerance_threshold():
    errs = measurement_errors({"QRS": 110, "PR": 160, "HR": 70}, {"QRS": 125, "PR": 165, "HR": 90, "AXIS": 30})
    assert [(e["field"], e["level"]) for e in errs] == [("HR", "L1"), ("QRS", "L2")]


def test_contradiction_only_if_new():
    ref_c = {"AFIB": ("definite", False)}
    errs = struct_rule_errors(ref_c, {"AFIB": ("definite", False)}, {"PR": 160}, {"PR": 160})
    assert "contradiction" not in _types(errs)
    errs = struct_rule_errors({"SR": ("definite", False)}, {"SR": ("definite", False), "CLBBB": ("definite", False)},
                              {"QRS": 100}, {"QRS": 100})
    assert "contradiction" in _types(errs)


def test_aggregate_formula_and_dedup():
    one_critical = aggregate([{"type": "rhythm_sub", "code": "SR->AFIB"}])
    assert one_critical["score"] == pytest.approx(1 - 3 / 6)
    dup = aggregate([{"type": "rhythm_sub", "code": "SR->AFIB"}, {"type": "rhythm_sub", "code": "SR->AFIB"}])
    assert dup["n_errors"] == 1
    assert aggregate([])["score"] == 1.0
    assert aggregate([{"type": "omission", "code": "NORM"}])["score"] == 1.0   # RULES.md mục 14.2
    qtc = aggregate([{"type": "qtc", "field": "QTc", "level": "L2", "reference_value": 480, "candidate_value": 530}])
    assert qtc["errors"][0]["severity"] == "critical"


def test_struct_rule_metric_with_checker_a():
    m = get_metric("struct_rule", extractor="A")
    assert m.name.endswith("TESTONLY")
    R = "Sinus rhythm. Inferior myocardial infarction. QRS 96 ms."
    good = m.score("Normal sinus rhythm. Inferior MI. QRS duration 96 ms.", R)
    bad = m.score("Normal sinus rhythm. Anterior MI. QRS duration 96 ms.", R)
    assert good == 1.0 and bad < good
