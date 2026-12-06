"""Hypothesis tests and verdict rules (E2 family 1, E6 family 2 / H6 / H7, results.py verdicts) on synthetic data."""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest

from ecgmeta import config
from ecgmeta.experiments import e2, e6, results
from ecgmeta.stats import core


@pytest.fixture
def cfg(monkeypatch):
    """Editable copy of thresholds.yaml for the modules under test."""
    base = copy.deepcopy(config.thresholds())
    for mod in (e2, e6, results, core):
        monkeypatch.setattr(mod, "thresholds", lambda: base)

    def set_(**kw):
        base["decision"].update(kw)
        return base

    return set_


def test_preregistered_keys_present():
    d = config.thresholds()["decision"]
    # approved values unchanged
    assert (d["dp_min"], d["far_max"], d["h6_margin"], d["h7a_equivalence_margin"]) == (0.8, 0.1, 0.05, 0.02)
    for k in ("alpha", "detect_alpha_one_sided", "family1_scope", "family2_scope", "h6_margin_test", "h2_tau_b_min",
              "h2_excluded", "text_metrics", "label_metrics", "llm8b_metrics", "h3_llm8b_far_min", "h7a_ci_halfwidth_max"):
        assert k in d, k
    assert d["h2_tau_b_min"] == 0.5 and d["detect_alpha_one_sided"] == 0.025


# ------------------------------------------------------------------ E2
def _cells(rows):
    return pd.DataFrame(rows, columns=["metric", "metric_id", "error_type", "realization", "p_dp_gt_0.5", "dp", "lo", "hi",
                                       "passes_0.8_0.1"])


def test_family1_per_error_type_members_and_alpha(cfg):
    cfg(family1_scope="per_error_type", detect_alpha_one_sided=0.025)
    c = _cells([
        ("bleu4", "bleu4", "qtc", "template", 0.02, 0.6, 0.51, 0.7, False),
        ("rougeL", "rougeL", "qtc", "template", 0.0, 0.9, 0.8, 1.0, True),
        ("bleu4", "bleu4", "axis", "template", 0.02, 0.6, 0.51, 0.7, False),           # alone in its family
        ("single_same_info", "single_same_info", "axis", "template", 0.0, 0.9, 0.8, 1.0, True),   # not in FINAL_METRICS
        ("bleu4", "bleu4", "axis", "bank", 0.03, 0.6, 0.5, 0.7, False),                # 0.03 < 0.05 but > 0.025
    ])
    f = e2.family1(c).set_index(["metric_id", "error_type", "realization"])
    assert not f.loc[("single_same_info", "axis", "template"), "family1_member"]
    assert np.isnan(f.loc[("single_same_info", "axis", "template"), "p_holm_family1"])
    assert f.loc[("single_same_info", "axis", "template"), "dp_gt_0.5_unadjusted"]
    # qtc family = {bleu4 0.02, rougeL 0.0}: Holm 0.02*1 = 0.02 < 0.025 -> rejected
    assert f.loc[("bleu4", "qtc", "template"), "p_holm_family1"] == pytest.approx(0.02)
    assert f.loc[("bleu4", "qtc", "template"), "dp_gt_0.5_holm"]
    assert f.loc[("bleu4", "axis", "template"), "dp_gt_0.5_holm"]       # family of one, not mixed with the judge
    assert not f.loc[("bleu4", "axis", "bank"), "dp_gt_0.5_holm"]       # one-sided 0.025, not 0.05


def test_family1_all_cells_scope(cfg):
    cfg(family1_scope="all_cells")
    c = _cells([("bleu4", "bleu4", "qtc", "template", 0.02, 0.6, 0.51, 0.7, False),
                ("bleu4", "bleu4", "axis", "template", 0.02, 0.6, 0.51, 0.7, False)])
    f = e2.family1(c)
    assert f["p_holm_family1"].tolist() == pytest.approx([0.04, 0.04])
    assert not f["dp_gt_0.5_holm"].any()


def test_detection_summary_needs_template_and_bank(cfg):
    rows = []
    for real, p in (("template", 0.0), ("bank", 0.5), ("llm", 0.0), ("all", 0.0)):
        rows.append(("bleu4", "bleu4", "qtc", real, p, 0.9, 0.8, 1.0, real != "bank"))
    s = e2.detection_summary(e2.family1(_cells(rows))).iloc[0]
    assert s["detected_template"] and not s["detected_bank"] and s["detected_llm"]
    assert not s["holds_template_and_bank"] and not s["trusted_template_and_bank"]
    assert s["group_vi"] == "Số đo"


def test_direction_and_wording_distance():
    assert e2.direction("negation", '{"old": "absent", "new": "present"}') == "absent->present"
    assert e2.direction("certainty", {"old": "possible", "new": "definite"}) == "up"
    assert e2.direction("certainty", {"old": "definite", "new": "probable"}) == "down"
    assert e2.direction("qtc", {"old": 1, "new": 2}) is None
    assert e2.wording_distance("Sinus rhythm. QTc 450 ms.", "Sinus rhythm. QTc 450 ms.") == 0.0
    small = e2.wording_distance("Sinus rhythm. QTc 450 ms.", "Sinus rhythm. QTc 520 ms.")
    large = e2.wording_distance("Sinus rhythm. QTc 450 ms.", "The rhythm is sinus, QTc is 520 ms.")
    assert 0 < small < large <= 1


def test_passes_per_cell(cfg):
    assert e2._passes(0.85, 0.05) == {"passes_0.8_0.1": True, "passes_dp0.7": True, "passes_dp0.9": False}
    assert not any(e2._passes(np.nan, 0.05).values())


# ------------------------------------------------------------------ E6
def _scores(dp_target: float, seed: int, n_per_cell: int = 150) -> pd.DataFrame:
    """Triples on 2 held-out error groups (avb_grade, qtc) x 3 realizations, plus dev-type rows (rhythm_sub)
    where the 'judge' is deliberately bad: they must not enter H6."""
    rng = np.random.default_rng(seed)
    rows, k = [], 0
    for et, es in (("avb_grade", "heldout"), ("qtc", "heldout"), ("rhythm_sub", "dev")):
        for real in ("template", "bank", "llm"):
            for i in range(n_per_cell):
                rows.append({"triple_id": f"{et}-{real}-{i}", "ecg_id": k // 3, "split": "heldout", "error_type": et,
                             "error_split": es, "realization": real})
                k += 1
    d = pd.DataFrame(rows)
    d["s_pos"] = 1.0
    d["s_neg"] = np.where(rng.random(len(d)) < dp_target, 0.0, 2.0)
    return d


def _bases(info: float, budget: float, struct: float, tool: float = 0.5) -> dict:
    return {"struct_rule": _scores(struct, 1), "single_same_info": _scores(info, 2),
            "single_with_tool": _scores(tool, 3), "single_same_budget": _scores(budget, 4)}


def _judge(dev_dp: float = 0.0) -> pd.DataFrame:
    j = _scores(1.0, 0)
    j.loc[j["error_split"] == "dev", "s_neg"] = np.where(np.arange((j["error_split"] == "dev").sum()) % 10 < dev_dp * 10, 0.0, 2.0)
    return j


def test_h6_supported_against_both(cfg):
    cfg(family2_scope="group_x_realization", h6_margin_test="point_and_p0")
    j, b = _judge(), _bases(info=0.7, budget=0.7, struct=0.7)
    cells = e6.family2_cells(j, b)
    assert set(cells["cell_group"]) == {"Dẫn truyền", "Số đo"}          # dev-type group Nhịp left out
    assert set(cells.groupby(["cell_group", "realization"]).size()) == {4}  # 4 controls per Holm family
    pooled = e6.pooled_comparisons(j, b)
    hyp = e6.hypothesis_table(cells, pooled).set_index(["hypothesis", "comparison"])
    assert hyp.loc[("H6", "cùng thông tin VÀ cùng ngân sách"), "verdict"] == "ủng hộ"
    assert hyp.loc[("H6", "single_same_info"), "n_tests"] == 4         # 2 groups x (template, bank)
    assert hyp.loc[("H7b", "bank VÀ llm"), "verdict"] == "ủng hộ"


def test_h6_compute_flag_when_only_same_info_passes(cfg):
    cfg(family2_scope="group_x_realization", h6_margin_test="point_and_p0")
    j, b = _judge(), _bases(info=0.7, budget=0.98, struct=0.99)
    hyp = e6.hypothesis_table(e6.family2_cells(j, b), e6.pooled_comparisons(j, b))
    final = hyp[(hyp["hypothesis"] == "H6")].iloc[-1]
    assert final["verdict"] == "không ủng hộ" and final["flag"] == e6.COMPUTE_FLAG
    h7 = hyp[(hyp["hypothesis"] == "H7b")].iloc[-1]
    assert h7["verdict"] == "không ủng hộ" and "luật tất định" in h7["flag"]


def test_h6_uses_heldout_types_only(cfg):
    cfg(family2_scope="pooled")
    # on dev types the judge is worse than every control; on held-out types it is better
    j, b = _judge(dev_dp=0.0), _bases(info=0.7, budget=0.7, struct=0.7)
    pooled = e6.pooled_comparisons(j, b)
    allrow = pooled[(pooled["part"] == "all") & (pooled["baseline"] == "single_same_info")].iloc[0]
    assert allrow["diff"] == pytest.approx(0.3, abs=0.06)
    # pooled family = 4 comparisons on 'all' + 2 H7b comparisons
    assert int(pooled["pooled_family"].sum()) == 6
    hyp = e6.hypothesis_table(pd.DataFrame(), pooled)
    assert hyp[hyp["hypothesis"] == "H6"].iloc[-1]["verdict"] == "ủng hộ"


def test_h6_margin_modes(cfg):
    j, b = e6.heldout_types(_judge()), _bases(info=0.94, budget=0.94, struct=0.94)   # true diff ~0.06
    cfg(h6_margin_test="point_and_p0")
    r = e6.compare(j, b["single_same_info"])
    assert r["p"] < 0.05
    cfg(h6_margin_test="null_margin")
    r2 = e6.compare(j, b["single_same_info"])
    assert r2["p"] > r["p"]                                            # H0 diff <= 0.05 is harder to reject
    assert e6.supported(0.04, 0.0) is True                             # null_margin: the p-value decides
    cfg(h6_margin_test="point_and_p0")
    assert e6.supported(0.04, 0.0) is False and e6.supported(0.06, 0.01) is True


def test_h7a_by_type_and_precision(cfg):
    j, sr = _judge(), _scores(0.97, 1)
    t = e6.h7a_by_type(j, sr)
    assert set(t["error_type"]) == {"avb_grade", "qtc", "rhythm_sub"} and (t["note"] == "mô tả, không kiểm định").all()
    r = e6.h7a_precision(j, sr, n_target=450, limit=0.02)
    assert r["n_dev"] == 450 and r["halfwidth_projected"] == pytest.approx(r["halfwidth_dev"])
    r4 = e6.h7a_precision(j, sr, n_target=1800, limit=0.02)
    assert r4["halfwidth_projected"] == pytest.approx(r["halfwidth_dev"] / 2)
    assert r4["enlarge"] == (r4["halfwidth_projected"] > 0.02)
    assert r4["n_template_needed"] == int(np.ceil(450 * (r["halfwidth_dev"] / 0.02) ** 2))


# ------------------------------------------------------------------ results.py verdicts
def _vcells(text_dp: float, label_ok: bool) -> pd.DataFrame:
    d = config.thresholds()["decision"]
    rows = []
    for real in ("template", "bank", "llm"):     # llm = second check of the bank-at-site types (quyết định 24)
        for m in d["text_metrics"]:
            for et in d["h1_diagnostic_types"] + d["h1_measurement_types"]:
                rows.append({"metric": m, "realization": real, "error_type": et, "dp": text_dp, "lo": text_dp - 0.1,
                             "hi": text_dp + 0.1, "family1_member": True, "dp_gt_0.5_holm": text_dp - 0.1 > 0.5})
        for m in d["label_metrics"]:
            for et in d["h1_label_detect_types"]:
                rows.append({"metric": f"{m} (bản tái tạo)" if m != "scp_f1" else m, "realization": real, "error_type": et,
                             "dp": 0.9, "lo": 0.85, "hi": 0.95, "family1_member": True, "dp_gt_0.5_holm": True})
            for et in d["h1_label_miss_types"]:
                rows.append({"metric": m, "realization": real, "error_type": et, "dp": 0.5, "lo": 0.45, "hi": 0.55,
                             "family1_member": True, "dp_gt_0.5_holm": not label_ok})
    return pd.DataFrame(rows)


def test_h1_verdict():
    assert results.h1_verdict(_vcells(0.52, True)).startswith("ủng hộ (")
    assert results.h1_verdict(_vcells(0.95, True)).startswith("ủng hộ một phần")
    assert results.h1_verdict(_vcells(0.95, False)).startswith("không ủng hộ")
    assert results.h1_verdict(None) == results.NA
    assert results.near_chance(0.56, 0.49, 0.62) and results.near_chance(0.54) and not results.near_chance(0.6, 0.52, 0.7)


def test_h2_verdict(cfg):
    cfg(h2_decide_on="point")
    tau = pd.DataFrame({"metric": ["bleu4", "rougeL", "struct_rule", "ecgjudge", "ecgjudge_minus_a2"],
                        "tau_b": [0.2, 0.3, 0.8, 0.7, 0.9]})
    assert results.h2_verdict(tau).startswith("ủng hộ")                # ablation is not in the RQ2 metric set
    tau.loc[1, "tau_b"] = 0.55
    v = results.h2_verdict(tau)
    assert v.startswith("không ủng hộ") and "rougeL" in v


def test_h3_verdict():
    o = pd.DataFrame({"metric": ["bleu4", "rougeL", "bertscore", "scp_f1", "report_score", "gem_grounded"],
                      "far_template": [0.6, 0.5, 0.2, 0.1, 0.3, 0.2], "far_bank": [0.7, 0.6, 0.3, 0.1, 0.25, 0.15]})
    assert results.h3_verdict(o).startswith("ủng hộ (")
    o.loc[o["metric"] == "gem_grounded", "far_bank"] = 0.05
    assert results.h3_verdict(o).startswith("ủng hộ một phần")
    o.loc[o["metric"] == "bertscore", "far_template"] = 0.9
    assert results.h3_verdict(o).startswith("không ủng hộ")


def test_h4_verdict():
    bd, l0 = [], []
    for m, l1, l2 in (("bleu4", 0.9, 0.9), ("scp_f1", 0.5, 0.5)):
        for lev, dp in (("L1", l1), ("L2", l2)):
            bd.append({"metric": m, "field": "QTc", "level": lev, "abs_delta": 30, "detection": dp, "n": 20})
    for d_, dp in ((30, 0.6), (80, 0.95)):
        bd.append({"metric": "report_score", "field": "QTc", "level": "L2", "abs_delta": d_, "detection": dp, "n": 20})
    l0 = pd.DataFrame({"metric": ["bleu4", "scp_f1", "report_score"], "l0_penalty_delta": [0.85, 0.0, 0.1],
                       "l0_penalty_strict": [0.9, 0.0, 0.2]})
    assert results.h4_verdict(pd.DataFrame(bd), l0).startswith("ủng hộ (")
    l0.loc[0, "l0_penalty_delta"] = 0.3                                # BLEU penalises L0 much less than L2
    assert results.h4_verdict(pd.DataFrame(bd), l0).startswith("ủng hộ một phần")


def test_h9_verdict():
    t6 = pd.DataFrame({"metric": ["bleu4", "bleu4", "rougeL", "green"], "model": ["a", "b", "a", "a"],
                       "control": ["fixed_template"] * 4, "W": [0.45, 0.52, 0.4, 0.9], "lo": [0.4, 0.47, 0.35, 0.85]})
    assert results.h9_verdict(t6).startswith("ủng hộ: 3/3")
    t6.loc[1, "lo"] = 0.55
    assert results.h9_verdict(t6).startswith("ủng hộ một phần")


def test_verdicts_read_e6_hypotheses(sandbox, cfg):
    j, b = _judge(), _bases(info=0.7, budget=0.98, struct=0.7)
    hyp = e6.hypothesis_table(e6.family2_cells(j, b), e6.pooled_comparisons(j, b))
    from ecgmeta.experiments.common import save_table

    save_table(hyp, "E6_hypotheses")
    v = results.verdicts()
    assert v["H6"].startswith("không ủng hộ — " + e6.COMPUTE_FLAG)
    assert v["H7b"].startswith("ủng hộ")
    assert set(v) == set(results.HYP)


def test_e6_run_on_synthetic_scores(sandbox, cfg, monkeypatch):
    data = {"ecgjudge": _judge(), **_bases(info=0.7, budget=0.7, struct=0.97)}
    monkeypatch.setattr(e6, "_ev", lambda m: data[m] if m in data else (_ for _ in ()).throw(FileNotFoundError(m)))
    monkeypatch.setattr(e6, "load_scores", lambda *a, **k: pd.DataFrame())
    out = e6.run()
    t5 = out["E6_T5"].set_index("metric")
    for col in ("dp_types_heldout_lo", "dp_types_heldout_ties", "dp_bank_hi", "dp_template_ties"):
        assert col in t5.columns, col
    assert {"E6_family2_cells", "E6_hypotheses", "E6_vs_baselines", "E6_H7a_by_type", "E6_H7"} <= set(out)
    assert out["E6_hypotheses"].iloc[-1]["hypothesis"] == "H7b"
    assert "tost_equivalent" in out["E6_H7"].columns
    from ecgmeta.config import PATHS

    assert (PATHS.tables_dir / "E6_hypotheses.csv").exists()


# ------------------------------------------------------------------ E2 run on synthetic scores
PARTS_E2 = ("template", "bank", "llm")


def _e2_data(metric: str, dp_target: float, seed: int):
    """Triples (qtc, avb_grade) x (template, bank, llm) on held-out ECGs plus dev rows that fix δ = 0.5."""
    rng = np.random.default_rng(seed)
    rows, k = [], 0
    for split in ("dev", "heldout"):
        for et in ("qtc", "avb_grade"):
            for real in PARTS_E2:
                for i in range(60):
                    rows.append({"triple_id": f"{split}-{et}-{real}-{i}", "ecg_id": f"{split}{k // 2}", "split": split,
                                 "error_type": et, "error_split": "heldout", "realization": real,
                                 "severity": "significant"})
                    k += 1
    ts = pd.DataFrame(rows)
    ts["s_pos"] = 1.0
    win = rng.random(len(ts)) < dp_target
    ts["s_neg"] = np.where(ts["split"].eq("dev") | win, 0.0, 2.0)        # dev: drop 1 -> δ = 0.5 x median = 0.5
    ts["metric"] = metric
    # controls: no false alarm on template, a 0.6 drop (>= δ) on every bank control, none on llm
    cs = ts[["triple_id", "ecg_id", "split", "realization", "s_pos"]].copy()
    cs["control_type"] = "paraphrase"
    cs["s_ctrl"] = np.where(cs["realization"].eq("bank"), cs["s_pos"] - 0.6, cs["s_pos"])
    return ts, cs



def test_e2_run_on_synthetic_scores(sandbox, cfg, monkeypatch):
    data = {"bleu4": _e2_data("bleu4", 0.95, 1), "single_same_info": _e2_data("single_same_info", 0.95, 2)}
    monkeypatch.setattr(e2, "triple_scores", lambda m, *a, **k: data[m][0].copy())
    monkeypatch.setattr(e2, "control_scores", lambda m, *a, **k: data[m][1].copy())

    def fake_wide(dataset, which_pos, which_neg, m, *a, **k):
        t = data[m][0][["triple_id", "ecg_id", "split", "error_type", "realization"]].copy()
        t["s_pos"] = 1.0                                                  # score(R, R)
        if which_neg == "Cpos":                                           # score(C+, R): half the rows drop 0.6
            t["s_neg"] = np.where(np.arange(len(t)) % 2 == 0, 0.4, 0.9)
        else:
            t["s_neg"] = 0.0
        return t

    monkeypatch.setattr(e2, "wide", fake_wide)
    ts0 = data["bleu4"][0]
    llm_ids = ts0.loc[ts0["realization"].eq("llm"), "triple_id"].tolist()
    meta = pd.DataFrame({"triple_id": llm_ids, "rewrite_model": ["llama" if i % 3 else "mistral" for i in range(len(llm_ids))],
                         "direction_err": None})
    monkeypatch.setattr(e2, "_triple_meta", lambda: meta)
    pairs = []
    for r in ts0[ts0["split"].eq("heldout")].itertuples(index=False):
        tail = " PR 200 ms." if r.realization == "template" else " The PR interval is 200 ms today."
        pairs += [{"dataset": "ecgerr", "item_id": r.triple_id, "split": r.split, "which": "Cpos", "error_type": r.error_type,
                   "realization": r.realization, "cand": "Sinus rhythm. QTc 450 ms." + (" PR 200 ms." if r.realization == "template" else "")},
                  {"dataset": "ecgerr", "item_id": r.triple_id, "split": r.split, "which": "Cneg", "error_type": r.error_type,
                   "realization": r.realization, "cand": "Sinus rhythm. QTc 520 ms." + tail}]
    monkeypatch.setattr(e2, "_pairs_cached", lambda: pd.DataFrame(pairs))

    out = e2.run(["bleu4", "single_same_info"], split="heldout")
    ov = out["E2_overall"].set_index("metric_id")
    assert ov.loc["bleu4", "delta"] == pytest.approx(0.5)
    assert ov.loc["bleu4", "far_template"] == 0.0 and ov.loc["bleu4", "far_bank"] == 1.0 and ov.loc["bleu4", "far_llm"] == 0.0
    cells = out["E2_cells"].set_index(["metric_id", "error_type", "realization"])
    # family 1 = FINAL_METRICS only; the single judge is reported unadjusted
    assert cells.loc[("bleu4", "qtc", "template"), "family1_member"]
    assert not cells.loc[("single_same_info", "qtc", "template"), "family1_member"]
    assert np.isnan(cells.loc[("single_same_info", "qtc", "template"), "p_holm_family1"])
    assert cells.loc[("bleu4", "qtc", "template"), "dp_gt_0.5_holm"]
    # 'đáng tin' per cell uses the FAR of the same realization: bank fails on FAR, template passes
    assert cells.loc[("bleu4", "qtc", "template"), "passes_0.8_0.1"]
    assert not cells.loc[("bleu4", "qtc", "bank"), "passes_0.8_0.1"]
    assert cells.loc[("bleu4", "qtc", "template"), "role"] == "chính"
    det = out["E2_detection"].set_index(["metric_id", "error_type"])
    assert det.loc[("bleu4", "qtc"), "holds_template_and_bank"]
    assert not det.loc[("bleu4", "qtc"), "trusted_template_and_bank"]
    # C+ vs R: drop = score(R,R) - score(C+,R) >= δ on half the rows, outside the pooled FAR
    far = out["E2_far_by_control"]
    cr = far[far["control_type"] == "cpos_vs_r"].set_index("metric")
    assert cr.loc["bleu4", "far"] == pytest.approx(0.5) and not cr.loc["bleu4", "in_pooled_far"]
    assert set(far.loc[far["control_type"] == "paraphrase", "realization"]) == {"all", "template", "bank", "llm"}
    # groups table: pooled and per main part; self-preference table on the LLM part
    g = out["E2_groups"]
    assert set(g["realization"]) == {"all", "template", "bank"} and set(g["group_vi"]) == {"Số đo", "Dẫn truyền"}
    rw = out["E2_rewrite_model"].set_index(["metric_id", "rewrite_model"])
    assert rw.loc[("bleu4", "llama"), "is_main_rewriter"] and not rw.loc[("bleu4", "mistral"), "is_main_rewriter"]
    assert np.isfinite(rw.loc[("bleu4", "mistral"), "diff_vs_main"])
    assert rw.loc[("bleu4", "llama"), "n"] + rw.loc[("bleu4", "mistral"), "n"] == 120
    # wording distance: LLM/bank C+ and C- differ beyond the error, template only at the error
    wd = out["E2_wording_distance"].set_index(["error_type", "realization"])
    assert wd.loc[("all", "template"), "excess_over_template"] == pytest.approx(0.0)
    assert wd.loc[("all", "llm"), "excess_over_template"] > 0.1
    from ecgmeta.config import PATHS

    for name in ("E2_detection_heldout", "E2_groups_heldout", "E2_wording_distance_heldout"):
        assert (PATHS.tables_dir / f"{name}.csv").exists(), name


def test_h3_highest_rule_switch(cfg):
    o = pd.DataFrame({"metric": ["bleu4", "rougeL", "bertscore", "scp_f1", "report_score", "gem_grounded"],
                      "far_template": [0.6, 0.5, 0.2, 0.1, 0.52, 0.2], "far_bank": [0.7, 0.6, 0.3, 0.1, 0.25, 0.15]})
    cfg(h3_highest_rule="family_mean")
    assert results.h3_verdict(o).startswith("ủng hộ (")              # LLM-judge family mean 0.36 < text mean 0.55
    cfg(h3_highest_rule="every_metric")
    assert results.h3_verdict(o).startswith("ủng hộ một phần")      # report_score 0.52 > rougeL 0.50


def test_h2_ci_lo_needs_ci_column(cfg):
    tau = pd.DataFrame({"metric": ["bleu4", "rougeL", "struct_rule"], "tau_b": [0.6, 0.3, 0.8]})
    cfg(h2_decide_on="ci_lo")
    assert results.h2_verdict(tau).startswith(results.NA)            # no silent fallback to the point estimate
    tau["lo"] = [0.45, 0.2, 0.7]
    assert results.h2_verdict(tau).startswith("ủng hộ")              # point 0.6 >= 0.5 but CI lower bound 0.45 < 0.5
    cfg(h2_decide_on="point")
    assert results.h2_verdict(tau).startswith("không ủng hộ")
