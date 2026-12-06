"""ECGE-06 (omission = ischemia / infarction codes, type-level fallback) and ECGE-04 (per-cell count warnings)."""
from __future__ import annotations

import json
import random

import pandas as pd

from ecgmeta.config import taxonomy
from ecgmeta.ecgerr import build as B
from ecgmeta.ecgerr import checker_a
from ecgmeta.ecgerr.errors import DIAGNOSTIC_FUNCS, code_group, omission, omission_pool


def _s(*codes, meas=None) -> dict:
    return {"findings": [{"code": c, "certainty": "definite", "negated": False} for c in codes],
            "meas": meas or {"HR": 72, "PR": 160, "QRS": 96, "QTc": 420, "AXIS": 40}, "sex": "M", "age": 60}


def test_primary_codes_are_mi_ischemia_injury():
    g = taxonomy()["code_groups"]
    prim = set(taxonomy()["transforms"]["omission"]["primary_codes"])
    assert prim == set(g["mi"]) | set(g["ischemia"]) | set(g["injury"])
    assert not prim & set(taxonomy()["transforms"]["omission"]["secondary_codes"])


def test_omission_drops_only_primary_codes_per_ecg():
    rng = random.Random(0)
    v = omission(_s("SR", "LVH", "ISC_", "INJAS"), rng)
    assert sorted(d["old"] for _, d in v) == ["INJAS", "ISC_"]
    assert {d["code_group"] for _, d in v} == {"ischemia", "injury"}
    assert all(d["omission_tier"] == "primary" and d["severity"] == "critical" for _, d in v)
    # no MI / ischemia / injury code: no omission at all from the per-ECG function (no per-ECG fallback)
    assert omission(_s("SR", "LVH", "CLBBB"), rng) == []
    assert DIAGNOSTIC_FUNCS["omission"](_s("SR", "AFIB", "LVH"), rng) == []


def test_type_level_fallback_only_when_the_type_is_short():
    rng = random.Random(0)
    structs = {1: _s("SR", "IMI"), 2: _s("SR", "ISCAL"), 3: _s("SR", "LVH"), 4: _s("SR", "CLBBB")}
    enough = omission_pool(structs, rng, min_n=2)
    assert [len(enough[k]) for k in (1, 2, 3, 4)] == [1, 1, 0, 0]
    short = omission_pool(structs, rng, min_n=10)
    assert [len(short[k]) for k in (1, 2, 3, 4)] == [1, 1, 1, 1]
    sec = short[3][0][1]
    assert sec["omission_tier"] == "secondary" and sec["code_group"] == "hypertrophy" and sec["old"] == "LVH"
    assert short[1][0][1]["omission_tier"] == "primary"          # primary ECGs keep their primary variants


def test_secondary_severity_switch(monkeypatch):
    tx = json.loads(json.dumps(taxonomy()))
    tx["transforms"]["omission"]["secondary_severity"] = "significant"
    monkeypatch.setattr("ecgmeta.ecgerr.errors.taxonomy", lambda: tx)
    (_, det), = omission(_s("SR", "CRBBB"), random.Random(0), tier="secondary")
    assert det["severity"] == "significant" and det["code_group"] == "bbb"


def test_code_group_lookup():
    assert code_group("IMI") == "mi" and code_group("ISCIN") == "ischemia" and code_group("INJIL") == "injury"
    assert code_group("NDT") == "other"


def test_checker_a_keeps_ischemia_and_injury_omissions(sandbox):
    rng = random.Random(1)
    for codes in (("SR", "ISC_"), ("SR", "INJAS", "STE_"), ("SR", "ISCAN", "IMI")):
        s = _s(*codes)
        for sn, det in omission(s, rng):
            t = B._realize_template(s, sn, f"u-{det['old']}")
            cr = checker_a.check_triple(t["R"], t["Cpos"], t["Cneg"], s, sn)
            assert cr.kept, (codes, det["old"], cr.reason, t)


def test_cell_counts_per_split_and_realization():
    kept = pd.DataFrame({
        "error_type": ["avb_grade"] * 5 + ["omission"] * 6,
        "split": ["heldout", "heldout", "dev", "dev", "dev"] + ["heldout", "dev"] * 3,
        "realization": ["template", "bank", "template", "template", "llm"] + ["template"] * 6,
    })
    c = B.cell_counts(kept, min_n=2).set_index(["error_type", "split", "realization"])
    assert len(c) == 2 * 2 * 3                                    # zero cells included
    assert c.loc[("avb_grade", "dev", "template"), "n"] == 2 and not c.loc[("avb_grade", "dev", "template"), "below"]
    assert c.loc[("avb_grade", "heldout", "llm"), "n"] == 0 and c.loc[("avb_grade", "heldout", "llm"), "below"]
    assert c.loc[("omission", "heldout", "template"), "n"] == 3
    # the pooled total of avb_grade (5) would pass a minimum of 5; its cells do not
    c5 = B.cell_counts(kept, min_n=5)
    assert c5[c5["error_type"] == "avb_grade"]["below"].all()


def test_cell_counts_default_minimum(monkeypatch):
    from ecgmeta import config

    base = config.experiments()
    cfg = json.loads(json.dumps(base))
    monkeypatch.setattr(B, "experiments", lambda: cfg)
    kept = pd.DataFrame({"error_type": ["hr"], "split": ["dev"], "realization": ["template"]})
    assert (B.cell_counts(kept)["min_n"] == cfg["ecgerr"]["min_per_error_type"]).all()
    cfg["ecgerr"]["min_per_cell"] = 7
    assert (B.cell_counts(kept)["min_n"] == 7).all()
    assert B.cell_counts(kept.iloc[0:0]).empty
