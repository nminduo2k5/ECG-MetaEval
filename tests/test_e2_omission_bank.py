"""E2: secondary-tier omission triples reported apart (ECGE-06) and the 'bank = template at the error site'
marker (ECGE-08), plus the omission wiring in build.generate_structured_pairs. Synthetic records only."""
from __future__ import annotations

import copy
import json

import numpy as np
import pandas as pd
import pytest

from ecgmeta import config
from ecgmeta.ecgerr import build as B
from ecgmeta.ecgerr import errors as ER
from ecgmeta.experiments import e2

from conftest import make_records


# ------------------------------------------------------------------ build: type-level omission fallback
def _patch_min(monkeypatch, n: int) -> None:
    cfg = copy.deepcopy(config.experiments())
    cfg["ecgerr"]["min_per_error_type"] = n
    for mod in (B, ER):
        monkeypatch.setattr(mod, "experiments", lambda: cfg)


def _omission_rows(pairs: pd.DataFrame) -> pd.DataFrame:
    om = pairs[pairs["error_type"] == "omission"].copy()
    om["detail"] = om["error_detail"].map(json.loads)
    om["tier"] = om["detail"].map(lambda d: d.get("omission_tier"))
    return om


def test_structured_pairs_use_secondary_codes_only_when_the_type_is_short(monkeypatch):
    recs = make_records(48)
    primary = set(config.taxonomy()["transforms"]["omission"]["primary_codes"])

    _patch_min(monkeypatch, 1)
    enough = B.generate_structured_pairs(recs)
    om = _omission_rows(enough)
    assert len(om) and set(om["tier"]) == {"primary"}
    assert set(om["detail"].map(lambda d: d["old"])) <= primary

    _patch_min(monkeypatch, 10 ** 6)
    short = B.generate_structured_pairs(recs)
    om2 = _omission_rows(short)
    assert set(om2["tier"]) == {"primary", "secondary"}
    sec = om2[om2["tier"] == "secondary"]
    # secondary codes only on ECGs that have no primary code; those ECGs keep their primary variants only
    assert not set(sec["ecg_id"]) & set(om2.loc[om2["tier"] == "primary", "ecg_id"])
    assert set(sec["detail"].map(lambda d: d["old"])) <= set(config.taxonomy()["transforms"]["omission"]["secondary_codes"])
    assert sec["detail"].map(lambda d: d["code_group"] != "other").all()
    # the primary rows are the same in both runs; the other types keep the same pairs (their order inside an
    # ECG may differ, since shuffling the extra secondary variants draws from the shared random stream)
    assert sorted(om2.loc[om2["tier"] == "primary", "pair_uid"]) == sorted(om["pair_uid"])
    diag = set(ER.DIAGNOSTIC_FUNCS) - {"omission"}
    rest = lambda p: sorted(p.loc[p["error_type"].isin(diag), "pair_uid"])   # noqa: E731
    assert rest(enough) == rest(short)


def test_omission_tier_reader():
    assert ER.omission_tier('{"error_type": "omission", "old": "LVH", "omission_tier": "secondary"}') == "secondary"
    assert ER.omission_tier({"error_type": "omission", "old": "IMI", "omission_tier": "primary"}) == "primary"
    # details written before the tier existed: tier from the dropped code
    assert ER.omission_tier({"error_type": "omission", "old": "IMI"}) == "primary"
    assert ER.omission_tier({"error_type": "omission", "old": "CLBBB"}) == "secondary"
    assert ER.omission_tier({"error_type": "omission", "old": "NDT"}) is None
    assert ER.omission_tier({"error_type": "negation", "old": "absent"}) is None
    assert ER.omission_tier("not json") is None and ER.omission_tier(None) is None
    assert B.omission_tier is ER.omission_tier                     # 07_ecgerr.py reads it through build


# ------------------------------------------------------------------ e2 helpers
def test_triple_meta_reads_omission_tier(sandbox):
    t = pd.DataFrame({
        "triple_id": ["a|template", "b|template", "c|template", "d|template"],
        "error_type": ["omission", "omission", "negation", "omission"],
        "rewrite_model": [None] * 4,
        "error_detail": [json.dumps({"error_type": "omission", "old": "IMI", "omission_tier": "primary"}),
                         json.dumps({"error_type": "omission", "old": "LVH", "omission_tier": "secondary"}),
                         json.dumps({"error_type": "negation", "old": "absent", "new": "present"}),
                         json.dumps({"error_type": "omission", "old": "AFIB"})],
    })
    config.PATHS.ecgerr_dir.mkdir(parents=True, exist_ok=True)
    t.to_parquet(config.PATHS.ecgerr_dir / "triples.parquet")
    meta = e2._triple_meta().set_index("triple_id")
    assert meta["omission_tier"].tolist() == ["primary", "secondary", None, "secondary"]
    assert meta.loc["c|template", "direction_err"] == "absent->present"


def test_split_omission_tier_keeps_other_types():
    ev = pd.DataFrame({"triple_id": ["o1", "o2", "n1", "x"], "error_type": ["omission", "omission", "negation", "qtc"]})
    meta = pd.DataFrame({"triple_id": ["o1", "o2", "n1"], "omission_tier": ["primary", "secondary", "secondary"]})
    main, sec = e2.split_omission_tier(ev, meta)
    assert main["triple_id"].tolist() == ["o1", "n1", "x"] and sec["triple_id"].tolist() == ["o2"]
    m2, s2 = e2.split_omission_tier(ev, pd.DataFrame({"triple_id": ["o1"], "rewrite_model": ["m"]}))
    assert len(m2) == 4 and s2.empty                                    # meta without the column: nothing moved


def test_bank_template_list_matches_rules_row():
    """The list is the RULES.md §16 row of 06/12/2026 (ECGE-08); every key is a real error type."""
    lst = config.taxonomy()["bank_template_at_error_site"]
    assert set(lst) <= set(config.taxonomy()["error_types"])
    assert {k for k, v in lst.items() if v == "all"} == {"avb_grade", "interval", "qtc", "axis", "hr"}
    assert {k for k, v in lst.items() if v == "partly"} == {"negation", "certainty"}
    assert e2.bank_check_label("qtc") == e2.BANK_TEMPLATE
    assert e2.bank_check_label("negation") == e2.BANK_TEMPLATE + " (một phần)"
    assert e2.bank_check_label("bbb_swap") == e2.BANK_REAL


def test_detection_summary_marks_bank_template_types():
    rows = []
    for et in ("qtc", "bbb_swap", "negation"):
        for real in ("template", "bank", "llm", "all"):
            rows.append(("bleu4", "bleu4", et, real, 0.0, 0.95, 0.9, 1.0, True))
    cells = pd.DataFrame(rows, columns=["metric", "metric_id", "error_type", "realization", "p_dp_gt_0.5", "dp", "lo",
                                        "hi", "passes_0.8_0.1"])
    det = e2.detection_summary(e2.family1(cells)).set_index("error_type")
    assert det["holds_template_and_bank"].all() and det["trusted_template_and_bank"].all()
    assert det.loc["qtc", "bank_template_at_error_site"] and det.loc["qtc", "bank_template_scope"] == "all"
    assert det.loc["negation", "bank_template_scope"] == "partly"
    assert not det.loc["qtc", "holds_template_and_real_bank"] and not det.loc["negation", "trusted_template_and_real_bank"]
    assert not det.loc["bbb_swap", "bank_template_at_error_site"] and det.loc["bbb_swap", "bank_check"] == e2.BANK_REAL
    assert det.loc["bbb_swap", "holds_template_and_real_bank"] and det.loc["bbb_swap", "trusted_template_and_real_bank"]


# ------------------------------------------------------------------ e2.run end to end on synthetic scores
def _data():
    rows, k = [], 0
    for split in ("dev", "heldout"):
        for et in ("omission", "bbb_swap"):
            for real in ("template", "bank"):
                for i in range(40):
                    rows.append({"triple_id": f"{split}-{et}-{real}-{i}", "ecg_id": f"{split}{k // 2}", "split": split,
                                 "error_type": et, "error_split": "dev", "realization": real, "severity": "critical"})
                    k += 1
    ts = pd.DataFrame(rows)
    ts["s_pos"] = 1.0
    sec = ts["error_type"].eq("omission") & ts["triple_id"].str.endswith(("-0", "-1", "-2", "-3", "-4"))
    # held-out: every primary / bbb triple is detected; the secondary omission triples are never detected
    ts["s_neg"] = np.where(ts["split"].eq("dev") | ~sec, 0.0, 2.0)
    ts["metric"] = "bleu4"
    cs = ts[["triple_id", "ecg_id", "split", "realization", "s_pos"]].copy()
    cs["control_type"] = "paraphrase"
    cs["s_ctrl"] = cs["s_pos"]
    meta = pd.DataFrame({"triple_id": ts["triple_id"], "rewrite_model": None, "direction_err": None,
                         "omission_tier": np.where(sec, "secondary", np.where(ts["error_type"].eq("omission"), "primary", None))})
    return ts, cs, meta


def test_e2_run_reports_secondary_omission_apart(sandbox, monkeypatch):
    ts, cs, meta = _data()
    monkeypatch.setattr(e2, "triple_scores", lambda m, *a, **k: ts.copy())
    monkeypatch.setattr(e2, "control_scores", lambda m, *a, **k: cs.copy())
    monkeypatch.setattr(e2, "wide", lambda *a, **k: ts[["triple_id", "ecg_id", "split", "error_type", "realization"]]
                        .assign(s_pos=1.0, s_neg=np.nan))
    monkeypatch.setattr(e2, "_triple_meta", lambda: meta)
    monkeypatch.setattr(e2, "_pairs_cached", lambda: pd.DataFrame(
        columns=["dataset", "split", "which", "item_id", "error_type", "realization", "cand"]))
    out = e2.run(["bleu4"], split="heldout")

    cells = out["E2_cells"].set_index(["error_type", "realization"])
    # main cells: the 5 + 5 secondary omission triples are out, so omission is fully detected on 35 + 35
    assert cells.loc[("omission", "template"), "n"] == 35 and cells.loc[("omission", "template"), "dp"] == 1.0
    assert cells.loc[("omission", "all"), "n"] == 70 and cells.loc[("bbb_swap", "all"), "n"] == 80
    assert out["E2_overall"].iloc[0]["n"] == 150

    tier = out["E2_omission_tier"].set_index(["omission_tier", "realization"])
    assert tier.loc[("secondary", "all"), "n"] == 10 and tier.loc[("secondary", "all"), "dp"] == 0.0
    assert tier.loc[("primary", "all"), "n"] == 70 and tier.loc[("primary", "template"), "n"] == 35
    assert not tier.loc[("secondary", "all"), "in_main_tables"] and tier.loc[("primary", "all"), "in_main_tables"]
    assert (config.PATHS.tables_dir / "E2_omission_tier_heldout.csv").exists()

    det = out["E2_detection"].set_index("error_type")
    assert not det.loc["omission", "bank_template_at_error_site"] and det.loc["omission", "holds_template_and_real_bank"]


def test_e2_run_without_secondary_rows_has_empty_tier_table(sandbox, monkeypatch):
    ts, cs, meta = _data()
    meta = meta.assign(omission_tier=np.where(meta["omission_tier"].eq("secondary"), "primary", meta["omission_tier"]))
    monkeypatch.setattr(e2, "triple_scores", lambda m, *a, **k: ts.copy())
    monkeypatch.setattr(e2, "control_scores", lambda m, *a, **k: cs.copy())
    monkeypatch.setattr(e2, "wide", lambda *a, **k: ts[["triple_id", "ecg_id", "split", "error_type", "realization"]]
                        .assign(s_pos=1.0, s_neg=np.nan))
    monkeypatch.setattr(e2, "_triple_meta", lambda: meta)
    monkeypatch.setattr(e2, "_pairs_cached", lambda: pd.DataFrame(
        columns=["dataset", "split", "which", "item_id", "error_type", "realization", "cand"]))
    out = e2.run(["bleu4"], split="heldout")
    assert out["E2_omission_tier"].empty
    assert out["E2_cells"].set_index(["error_type", "realization"]).loc[("omission", "all"), "n"] == 80


@pytest.mark.parametrize("et", ["avb_grade", "interval", "qtc", "axis", "hr", "negation", "certainty"])
def test_every_listed_type_is_flagged(et):
    assert e2.bank_template_scope(et) in ("all", "partly")
