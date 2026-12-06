"""E1, E3-E5, E7-E9, labels, T3, mixed-model normalisation, figures F3/F4 on synthetic data (audit package A2)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from ecgmeta.experiments import common, e1, e3, e4, e5, e7, e9, results
from ecgmeta.stats import mixed


# ------------------------------------------------------------------ labels (METR-08, DATA-02)
def test_reconstruction_labels():
    assert common.display("f1_ecgbert") == "f1_ecgbert (bản tái tạo)"
    assert common.display("ce_f1") == "ce_f1 (bản tái tạo với backbone mở)"
    assert common.display("report_score@q30b_4bit/run0") == "report_score@q30b_4bit/run0 (bản tái tạo với backbone mở, prompt gốc)"
    for m in ("green", "crimson", "ratescore", "bleu4", "struct_rule"):
        assert common.display(m) == m
    assert common.base_metric(common.display("gem_grounded@main/run0")) == "gem_grounded"
    df = pd.DataFrame({"metric": [common.display("ecg_llm"), common.display("ce_f1@q14b_8bit/run0"), "bleu4"]})
    assert results.metric_id(df).tolist() == ["ecg_llm", "ce_f1", "bleu4"]


def test_t3_table_columns(sandbox):
    t = results.t3_table()
    assert {"metric", "family", "backbone", "params_total_b", "params_active_b", "quantization", "origin"} <= set(t.columns)
    r = t.set_index("metric_id")
    assert r.loc["report_score@q30b_4bit", "moe"] and r.loc["report_score@q30b_4bit", "params_active_b"] < 5
    assert "bitsandbytes" in r.loc["ce_f1@medgemma27b_4bit", "quantization"]
    assert r.loc["report_score@q30b_4bit", "origin"] == "bản tái tạo với backbone mở, prompt gốc"
    assert r.loc["green", "origin"].startswith("gốc")
    assert "(bản tái tạo" in r.loc["ce_f1", "metric"]
    from ecgmeta.config import PATHS

    assert (PATHS.tables_dir / "T3_metrics.csv").exists()


# ------------------------------------------------------------------ bootstrap helpers
def test_tau_ci_contains_point_and_is_reproducible():
    rng = np.random.default_rng(0)
    g = np.repeat(np.arange(60), 3)
    y = rng.integers(1, 4, len(g)).astype(float)
    x = y + rng.normal(0, 1, len(g))
    a, b = common.tau_ci(x, y, g, n=200), common.tau_ci(x, y, g, n=200)
    assert a == b
    assert a["lo"] <= a["tau"] <= a["hi"] and a["tau"] > 0.3


# ------------------------------------------------------------------ E1 (CRIT-03)
def test_t2_columns(sandbox):
    rows = []
    for et in ("qtc", "rhythm_sub"):
        for real in ("template", "bank"):
            for i in range(10):
                rows.append({"error_type": et, "realization": real, "kept": i < 8, "ecg_id": i})
    t = e1.t2_table(pd.DataFrame(rows)).set_index("error_type")
    for c in ("how_vi", "example", "severity", "severity_alt", "threshold", "l0_tolerance", "group_vi", "n_kept_total"):
        assert c in t.columns, c
    assert "QTc > 500 ms" in t.loc["qtc", "threshold"] and "nam ≥ 450" in t.loc["qtc", "threshold"]   # decision 3
    assert "L2 significant" in t.loc["qtc", "severity"] and "critical" in t.loc["qtc", "severity"]
    assert t.loc["rhythm_sub", "severity"] == "critical" and pd.isna(t.loc["rhythm_sub", "threshold"])
    assert t.loc["qtc", "n_kept_total"] == 16
    assert e1.taxonomy_columns("hr")["threshold"] == "HR < 60 hoặc > 100 bpm"


# ------------------------------------------------------------------ E3 (HYPO-12, DATA-04)
def test_e3_cis_and_realizations(sandbox, monkeypatch):
    rng = np.random.default_rng(1)
    rows = []
    for i in range(240):
        sev = ["minor", "significant", "critical"][i % 3]
        rows.append({"triple_id": f"t{i}", "ecg_id": i // 4, "split": "heldout", "severity": sev,
                     "error_type": "rhythm_sub", "level": None, "realization": ["template", "bank"][i % 2],
                     "s_pos": 1.0, "s_neg": 1.0 - (i % 3 + 1) * 0.2 + rng.normal(0, 0.05)})
    ts = pd.DataFrame(rows)
    multi = []
    for c in range(30):
        for k, which in enumerate(["Cpos", "Cneg1", "Cneg2", "Cneg3"]):
            multi.append({"dataset": "multi", "item_id": f"c{c}", "ecg_id": c, "split": "heldout", "which": which,
                          "pair_key": f"c{c}-{k}"})
    sc = pd.DataFrame({"pair_key": [m["pair_key"] for m in multi],
                       "score": [1 - 0.1 * int(m["pair_key"][-1]) if m["item_id"] != "c0" else 0.5 for m in multi]})
    monkeypatch.setattr(e3, "triple_scores", lambda m, *a, **k: ts.copy())
    monkeypatch.setattr(e3, "_pairs_cached", lambda: pd.DataFrame(multi))
    monkeypatch.setattr(e3, "metric_scores", lambda m, *a, **k: sc)
    out = e3.run(["bleu4"])
    t = out["E3_tau"].iloc[0]
    assert t["realization"] == "all" and t["lo"] <= t["tau_b"] <= t["hi"] and t["tau_b"] > 0.5
    assert set(out["E3_tau_by_realization"]["realization"]) == {"template", "bank"}
    mo = out["E3_monotonicity"].iloc[0]
    assert mo["violation_strict"] == pytest.approx(1 / 30)        # chain c0 is flat
    assert mo["lo"] <= mo["violation_strict"] <= mo["hi"] and mo["n_ecg"] == 30


# ------------------------------------------------------------------ E4 (HYPO-17, DATA-05, ECGE-07, HYPO-12)
def _e4_triples():
    rows = []
    for p in range(40):
        for lev, e in (("L1", 2 * p), ("L2", 2 * p + 1)):
            rows.append({"triple_id": f"{lev}-{p}", "ecg_id": e, "split": "heldout", "error_type": "qtc", "level": lev,
                         "severity": "significant", "s_pos": 1.0, "s_neg": 0.0 if lev == "L2" else 1.0})
    for i in range(20):    # dev rows fix δ
        rows.append({"triple_id": f"dev-{i}", "ecg_id": 1000 + i, "split": "dev", "error_type": "qtc", "level": "L2",
                     "severity": "significant", "s_pos": 1.0, "s_neg": 0.0})
    return pd.DataFrame(rows)


def test_threshold_gap_by_ecg():
    t = _e4_triples()
    t["pair_id"] = t["triple_id"].str.split("-").str[1]
    r = e4.threshold_gap(t[t["split"] == "heldout"], n=200)
    assert r["gap"] == pytest.approx(0.5) and r["n_pairs"] == 40 and r["n_ecg"] == 80   # L2 wins 1, L1 ties 0.5
    assert r["lo"] <= r["gap"] <= r["hi"]


def test_e4_analyse_l0_by_delta_and_sex(sandbox, monkeypatch):
    from ecgmeta.config import PATHS

    t = _e4_triples()
    meta = t[["triple_id"]].copy()
    meta["field"] = "QTc"
    meta["delta"] = 40
    meta["pair_id"] = t["triple_id"].str.split("-").str[1]
    meta["crosses_threshold"] = t["level"].eq("L2")
    meta["crosses_threshold_sex"] = [None if i % 10 == 0 else bool(i % 2) for i in range(len(t))]
    meta["direction"] = "up"
    l0 = pd.DataFrame({"triple_id": [f"z{i}" for i in range(30)], "ecg_id": range(30), "split": "heldout",
                       "error_type": "qtc", "level": "L0", "s_pos": 1.0,
                       "s_neg": [0.5 if i % 3 == 0 else 1.0 for i in range(30)]})
    l0m = pd.DataFrame({"triple_id": l0["triple_id"], "field": "QTc", "delta": [10, 20, 25] * 10})
    PATHS.ecgerr_dir.mkdir(parents=True, exist_ok=True)
    meta.to_parquet(PATHS.ecgerr_dir / "triples.parquet")
    l0m.to_parquet(PATHS.ecgerr_dir / "l0_pairs.parquet")

    def fake_wide(dataset, which_pos, which_neg, m, *a, **k):
        return (l0 if dataset == "l0" else t).copy()

    monkeypatch.setattr(e4, "wide", fake_wide)
    r = e4.analyse("ecgerr", "l0", "heldout", ["bleu4"])
    bd = r["by_delta"]
    assert {"lo", "hi", "ties"} <= set(bd.columns)
    z = bd[bd["level"] == "L0"].set_index("abs_delta")
    assert list(z.index) == [10, 20, 25] and z.loc[10, "detection"] == pytest.approx(1.0)
    assert z.loc[20, "detection"] == pytest.approx(0.5)
    sx = r["qtc_sex"].iloc[0]
    assert sx["n_dropped_unknown_sex"] > 0 and sx["n_l2_sex"] + sx["n_l1_sex"] + sx["n_dropped_unknown_sex"] == 80
    assert sx["lo"] <= sx["gap_sex"] <= sx["hi"]
    g = r["gap"].set_index("field")
    assert g.loc["all", "gap"] == pytest.approx(0.5)


# ------------------------------------------------------------------ E5 (HYPO-07, HYPO-11, HYPO-14, reduced design)
def _e5_ts(dp: float, seed: int, n: int = 200):
    rng = np.random.default_rng(seed)
    types = ["qtc", "rhythm_sub"]
    rows = []
    for i in range(n):
        rows.append({"triple_id": f"t{i}", "ecg_id": i // 2, "split": "heldout", "error_type": types[i % 2],
                     "severity": "significant"})
    for i in range(40):
        rows.append({"triple_id": f"d{i}", "ecg_id": 500 + i, "split": "dev", "error_type": "qtc", "severity": "significant"})
    ts = pd.DataFrame(rows)
    ts["s_pos"] = 1.0
    ts["s_neg"] = np.where(rng.random(len(ts)) < dp, 0.0, 2.0)
    # dev_tuning triples (d0-d19) drop 1.0, the other dev triples drop 0.2 -> δ differs with the basis
    ts.loc[ts["triple_id"].isin([f"d{i}" for i in range(20)]), "s_neg"] = 0.0
    ts.loc[ts["triple_id"].isin([f"d{i}" for i in range(20, 40)]), "s_neg"] = 0.8
    return ts


def test_e5_reduced_design(sandbox, monkeypatch):
    from ecgmeta.config import PATHS

    bbs = ["main", "q14b_8bit", "q30b_4bit", "medgemma27b_4bit"]
    cfg = {"e5_backbones": bbs, "e5_compression_pair": ["q14b_8bit", "q14b_4bit"],
           "e5_medical_vs_general": ["medgemma27b_4bit", "q30b_4bit"], "e5_repeats": 3}
    monkeypatch.setattr(e5, "models", lambda: cfg)
    monkeypatch.setattr(e5, "experiments", lambda: {"e5": {"medgemma_subset": "e5_medgemma.csv"}})
    PATHS.splits_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"triple_id": [f"t{i}" for i in range(200)]}).to_csv(PATHS.splits_dir / "eval5000.csv", index=False)
    pd.DataFrame({"triple_id": [f"t{i}" for i in range(80)]}).to_csv(PATHS.splits_dir / "e5_medgemma.csv", index=False)
    pd.DataFrame({"triple_id": [f"d{i}" for i in range(20)]}).to_csv(PATHS.splits_dir / "dev_tuning.csv", index=False)
    dps = {"main": 0.6, "q14b_8bit": 0.8, "q30b_4bit": 0.97, "medgemma27b_4bit": 0.9}
    data = {}
    for k, bb in enumerate(bbs):
        runs = 3 if bb == "main" else 1                   # non-main backbones: run0 only
        for r in range(runs):
            (PATHS.raw_dir / "report_score" / bb / f"run{r}").mkdir(parents=True, exist_ok=True)
            data[f"{bb}/run{r}"] = _e5_ts(dps[bb], 10 * k + r)
    monkeypatch.setattr(e5, "triple_scores", lambda rb, var, **kw: data[var].copy())

    def cs(rb, var):
        t = data[var][["triple_id", "ecg_id", "s_pos"]].copy()
        t["s_ctrl"] = t["s_pos"]
        return t

    monkeypatch.setattr(e5, "control_scores", cs)
    monkeypatch.setattr(e5, "metric_scores",
                        lambda rb, var: data[var].rename(columns={"triple_id": "pair_key"}).assign(score=lambda d: d["s_neg"]))
    out = e5.run(["report_score"])
    bb = out["E5_backbones"]
    assert set(bb.loc[bb["backbone"] == "main", "run"]) == {0, 1, 2}
    assert set(bb.loc[bb["backbone"] != "main", "run"]) == {0}
    own = bb[(bb["basis"] == "eval5000")].set_index(["backbone", "run"])
    assert own.loc[("medgemma27b_4bit", 0), "n"] == 80 and own.loc[("q30b_4bit", 0), "n"] == 200
    assert (bb["delta_basis"] == "dev_tuning").all()
    assert own.loc[("main", 0), "delta"] == pytest.approx(0.5)       # 0.5 x median(1.0) on dev_tuning only
    com = bb[bb["basis"] == "common"]
    assert set(com["n"]) == {80} and len(com) == 4
    assert out["E5_stability"].iloc[0]["backbone"] == "main"
    g = out["E5_by_type_group"]
    assert set(g["types"]) == {"all", "measurement", "diagnostic"}
    lad = out["E5_size_ladder"]
    assert set(lad["comparison"]) == {"q14b_8bit - main", "q30b_4bit - q14b_8bit"}
    assert lad[(lad["comparison"] == "q14b_8bit - main") & (lad["types"] == "all")]["n"].iloc[0] == 200
    comp = out["E5_comparisons"].set_index("comparison")
    med = comp.loc["medgemma27b_4bit - q30b_4bit (y khoa - tổng quát)"]
    assert med["n"] == 80 and med["nonsuperiority_margin"] == 0.02
    assert med["medical_not_better"] == bool(med["hi"] < 0.02)
    h5 = out["E5_H5"].iloc[0]
    assert h5["larger_more_sensitive"] and not h5["measurement_below_dp_min"]      # q30b: D_p ~0.97 on measurement


# ------------------------------------------------------------------ E7 (DATA-04, DATA-15)
def test_e7_means_and_superclass(sandbox, monkeypatch):
    from ecgmeta.config import PATHS

    rows = []
    for e in range(20):
        for model, cond in (("A", "real"), ("A", "zeroed"), ("A", "swap"), ("fixed_template", "real")):
            rows.append({"dataset": "e7", "ecg_id": e, "which": f"{model}|{cond}", "cand": f"{model}{cond}{e % 3}",
                         "pair_key": f"{e}-{model}-{cond}"})
    p = pd.DataFrame(rows)
    sc = pd.DataFrame({"pair_key": p["pair_key"], "score": [0.9 if "A-real" in k else 0.4 for k in p["pair_key"]]})
    monkeypatch.setattr(e7, "_pairs_cached", lambda: p)
    monkeypatch.setattr(e7, "metric_scores", lambda m, *a, **k: sc)
    PATHS.splits_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"ecg_id": range(20), "superclass": ["NORM", "MI"] * 10}).to_csv(PATHS.splits_dir / "e7.csv", index=False)
    out = e7.run(["bleu4"])
    t6 = out["E7_T6"].set_index("control")
    assert t6.loc["fixed_template", "mean_score_control"] == pytest.approx(0.4)
    assert t6.loc["fixed_template", "mean_score_real"] == pytest.approx(0.9) and t6.loc["fixed_template", "W"] == 1.0
    sup = out["E7_T6_by_superclass"]
    assert set(sup["superclass"]) == {"NORM", "MI"} and len(sup) == 6 and (sup["n"] == 10).all()


# ------------------------------------------------------------------ E9 (HYPO-07/METR-04/DATA-01, HYPO-16, HYPO-18, DATA-06, DATA-11)
def test_swapped_pairs_strict():
    assert e9.swapped_pairs({"A": 1, "B": 2, "C": 3}, {"A": 2, "B": 1, "C": 3}) == [("A", "B")]
    assert e9.swapped_pairs({"A": 1, "B": 1}, {"A": 2, "B": 1}) == []       # a tie is not a swap


def test_e9_backbone_rankings(sandbox, monkeypatch):
    from ecgmeta.config import PATHS

    pairs = pd.DataFrame([{"ecg_id": e, "model": m, "pair_key": f"{e}-{m}"} for e in range(10) for m in "ABC"])
    means = {("report_score", "main"): {"A": 3, "B": 2, "C": 1}, ("report_score", "q30b_4bit"): {"A": 2, "B": 3, "C": 1},
             ("ecg_llm", "main"): {"A": 3, "B": 2, "C": 1}, ("ecg_llm", "q30b_4bit"): {"A": 3, "B": 2, "C": 1}}
    for (rb, bb) in means:
        (PATHS.raw_dir / rb / bb / "run0").mkdir(parents=True, exist_ok=True)

    def ms(name, *a, **k):
        rb, var = name.split("@")
        mm = means[(rb, var.split("/")[0])]
        return pd.DataFrame({"pair_key": pairs["pair_key"], "score": pairs["model"].map(mm).astype(float)})

    monkeypatch.setattr(e9, "metric_scores", ms)
    rank, swaps = e9.backbone_rankings(["report_score", "ecg_llm"], ["main", "q30b_4bit"], pairs)
    assert len(rank) == 4
    assert swaps[["model_1", "model_2"]].values.tolist() == [["A", "B"]]
    assert swaps["rubric"].iloc[0].startswith("report_score")
    s = e9.h5_summary(rank, swaps)
    assert s["H5_supported"] is True and s["H5_n_rubrics_2plus_backbones"] == 2
    # only one backbone per rubric -> undecided, not "không ủng hộ"
    s1 = e9.h5_summary(rank[rank["backbone"] == "main"], swaps.iloc[0:0])
    assert s1["H5_supported"] is None
    # swaps between metrics at one backbone are descriptive, never H5
    rk = pd.DataFrame({"metric": ["x", "y"], "mean_A": [1, 2], "mean_B": [2, 1]})
    assert e9.metric_swaps(rk) == [("A", "B")]


def test_e9_backbone_swap_on_common_ecgs(sandbox, monkeypatch):
    """A backbone that failed to score some reports must not create a swap by comparing other ECGs."""
    from ecgmeta.config import PATHS

    pairs = pd.DataFrame([{"ecg_id": e, "model": m, "pair_key": f"{e}-{m}"} for e in range(10) for m in "AB"])
    main = {f"{e}-A": 3.0 for e in range(10)} | {f"{e}-B": 2.0 for e in range(10)}
    # q30b: same order (A > B) on ECGs 0-4; A's reports on ECGs 5-9 unscored, B scores high there
    q30 = {f"{e}-A": 2.5 for e in range(5)} | {f"{e}-B": (2.0 if e < 5 else 4.0) for e in range(10)}
    for bb in ("main", "q30b_4bit"):
        (PATHS.raw_dir / "report_score" / bb / "run0").mkdir(parents=True, exist_ok=True)

    def ms(name, *a, **k):
        d = main if "@main/" in name else q30
        return pd.DataFrame({"pair_key": pairs["pair_key"], "score": pairs["pair_key"].map(d)})

    monkeypatch.setattr(e9, "metric_scores", ms)
    rank, swaps = e9.backbone_rankings(["report_score"], ["main", "q30b_4bit"], pairs)
    assert rank.set_index("backbone").loc["q30b_4bit", "ranking"] == "B > A"     # own reports: B ahead
    assert swaps.empty                                                           # same ECGs: no swap
    # with every report scored the swap is real
    q30.update({f"{e}-A": 2.5 for e in range(5, 10)})
    rank, swaps = e9.backbone_rankings(["report_score"], ["main", "q30b_4bit"], pairs)
    assert swaps[["model_1", "model_2"]].values.tolist() == [["A", "B"]] and swaps["n_ecg_common"].iloc[0] == 10


def test_e9_h8_final_metrics_only():
    tau = pd.DataFrame({"metric": ["bleu4", "rougeL", "struct_rule", "ecgjudge", "ecgjudge_minus_a3", "single_same_info"],
                        "tau_real": [-0.1, -0.2, -0.5, -0.6, -0.9, -0.95], "dp_ecgerr": [0.5, 0.6, 0.9, 0.95, 0.1, 0.2]})
    t, k, _ = e9.h8_ranking(tau)
    assert "neg_tau_real" in t.columns and "abs_tau_real" not in t.columns
    assert t.set_index("metric").loc["ecgjudge_minus_a3", "in_h8_ranking"] == False   # noqa: E712
    assert k == pytest.approx(1.0)


def test_e9_weighted_errors_skip_norm_omission():
    errs = [{"type": "omission", "code": "NORM"}, {"type": "omission", "code": "IMI"}]
    assert e9.weighted_errors(errs) == e9.weighted_errors(errs[1:]) > 0
    assert len(e9.counted_errors(errs)) == 1


def _sheet(ids, codes, fabs):
    return pd.DataFrame({"report_id": ids, "ecg_id": range(len(ids)),
                         "danh_gia_tung_ma_goc (MA=dung|bo_sot|sai_vung|sai_muc; ...)": codes,
                         "phat_hien_bia (liet_ke, cach nhau ;)": fabs})


def test_e9_resolved_overrides_first_annotator():
    a = _sheet(["E9-001", "E9-002"], ["IMI=bo_sot", "SR=dung"], [np.nan, "LVH"])
    r = _sheet(["E9-002"], ["SR=sai_muc"], [np.nan])
    out = e9.apply_resolved(a, r)
    col = "danh_gia_tung_ma_goc (MA=dung|bo_sot|sai_vung|sai_muc; ...)"
    assert out[col].tolist() == ["IMI=bo_sot", "SR=sai_muc"]
    assert out["adjudicated"].tolist() == [False, True]
    assert pd.isna(out["phat_hien_bia (liet_ke, cach nhau ;)"].iloc[1])
    assert e9.apply_resolved(a, None) is a


def test_e9_kappa_fabrication_and_rates():
    a = _sheet([f"r{i}" for i in range(6)], ["IMI=bo_sot"] * 6, ["LVH", np.nan, "AFIB", np.nan, np.nan, "X"])
    b = _sheet([f"r{i}" for i in range(6)], ["IMI=bo_sot"] * 5 + ["IMI=dung"], ["LVH", np.nan, np.nan, np.nan, np.nan, "X"])
    k = e9.kappa_tables(a, b)
    assert k["n_reports"] == 6 and k["fabrication_agreement"] == pytest.approx(5 / 6)
    assert 0 < k["cohen_kappa_fabrication"] < 1
    d = pd.DataFrame({"model": ["A"] * 4, "errors": [[{"type": "omission", "code": "NORM"}],
                                                    [{"type": "fabrication", "code": "LVH"}],
                                                    [{"type": "qtc", "field": "QTc", "level": "L2"}], []]})
    r = e9.error_rates(d).set_index("label")
    assert r.loc["bat_ky_loi", "k"] == 2 and r.loc["bo_sot", "k"] == 0 and r.loc["so_do", "k"] == 1
    assert r.loc["bat_ky_loi", "wilson_lo"] < 0.5 < r.loc["bat_ky_loi", "wilson_hi"]


# ------------------------------------------------------------------ results (H5, H8)
def test_h5_and_h8_verdicts():
    e5h5 = pd.DataFrame({"rubric": ["a", "b"], "larger_more_sensitive": [True, True],
                         "measurement_below_dp_min": [True, True], "medical_not_better": [True, np.nan]})
    s9 = pd.DataFrame([{"H5_supported": True, "H5_backbone_swaps": "[]", "H8_kendall_rank_tau": 0.7, "H8_n_metrics": 15}])
    assert results.h5_verdict(e5h5, s9).startswith("ủng hộ (")
    s9b = s9.assign(H5_supported=False)
    assert results.h5_verdict(e5h5, s9b).startswith("ủng hộ một phần")
    assert results.h5_verdict(None, s9).startswith(results.NA)
    assert results.h5_verdict(e5h5, s9.assign(H5_supported=np.nan)).startswith(results.NA)
    assert results.h8_verdict(s9).startswith("ủng hộ") and "15 metric" in results.h8_verdict(s9)
    assert results.h8_verdict(s9.assign(H8_kendall_rank_tau=0.5)).startswith("không ủng hộ")


# ------------------------------------------------------------------ mixed model (HYPO-19)
def test_delta_normalised_by_tolerance():
    d = pd.DataFrame({"error_type": ["interval", "qtc", "axis", "hr", "interval"], "delta": [-20, 50, 30, 10, 15],
                      "field": [None, None, None, None, "PR"]})
    out = mixed.add_normalized_delta(d)
    assert out["delta_norm"].tolist() == pytest.approx([2.0, 2.0, 2.0, 2.0, 1.5])


def test_delta_normalised_unequal_interval_tolerances(monkeypatch):
    from ecgmeta.config import thresholds

    cfg = {**thresholds(), "tolerances": {**thresholds()["tolerances"], "PR": 20, "QRS": 10}}
    monkeypatch.setattr(mixed, "thresholds", lambda: cfg)
    d = pd.DataFrame({"error_type": ["interval", "interval", "qtc"], "delta": [40, 40, 50], "field": ["PR", "QRS", None]})
    assert mixed.add_normalized_delta(d)["delta_norm"].tolist() == pytest.approx([2.0, 4.0, 2.0])
    with pytest.raises(ValueError):          # an interval row without its field cannot be normalised
        mixed.add_normalized_delta(d.assign(field=[None, "QRS", None]))


# ------------------------------------------------------------------ figures (DATA-03)
def test_f3_f4_from_synthetic_tables(sandbox):
    from ecgmeta.config import PATHS
    from ecgmeta.figures import make_figures as F

    bd = pd.DataFrame({"metric": "bleu4", "field": ["QTc", "QTc", "QRS", "QRS"], "level": ["L0", "L2", "L0", "L1"],
                       "abs_delta": [25, 50, 10, 20], "detection": [0.6, 0.9, 0.7, 0.5], "n": [10, 10, 30, 10]})
    g = F.detection_by_tolerance(bd)
    l0 = g[g["level"] == "L0"].set_index("x")
    assert l0.loc[1.0, "detection"] == pytest.approx((0.6 * 10 + 0.7 * 30) / 40)
    common.save_table(bd, "E4_ecgerr_by_delta")
    common.save_table(pd.DataFrame({"metric": ["bleu4"], "realization": ["all"], "tau_b": [0.3], "lo": [0.1], "hi": [0.5]}),
                      "E3_tau_heldout")
    pd.DataFrame({"metric": "bleu4", "severity": ["minor", "significant", "critical"] * 5,
                  "drop": np.linspace(0, 1, 15)}).to_csv(PATHS.tables_dir / "E3_drops_heldout.csv", index=False)
    common.save_table(pd.DataFrame({"metric": ["ecgjudge"], "dp": [0.9], "lo": [0.85], "hi": [0.95]}), "E6_T5")
    common.save_table(pd.DataFrame({"metric": ["ecgjudge"], "calls_per_report": [6.0]}), "E6_cost")
    assert F.make_all() == {}
    for f in ("F3_detection_by_delta", "F4_drop_by_severity", "F5_judges"):
        assert (PATHS.figures_dir / f"{f}.png").exists(), f
    assert not list(PATHS.figures_dir.glob("F1_*.png"))
