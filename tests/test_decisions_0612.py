"""Code changes for the decisions the advisor approved on 06/12/2026 (RULES.md, "thầy duyệt 06/12/2026").
Synthetic data only: no real ECG, no held-out output."""
from __future__ import annotations

import copy
import inspect

import numpy as np
import pandas as pd
import pytest

from ecgmeta import config
from ecgmeta.experiments import common, e2, e3, e6, e9, results


@pytest.fixture
def cfg(monkeypatch):
    base = copy.deepcopy(config.thresholds())
    for mod in (e2, e6, results):
        monkeypatch.setattr(mod, "thresholds", lambda: base)

    def set_(**kw):
        base["decision"].update(kw)
        return base

    return set_


# ------------------------------------------------------------------ thresholds.yaml (decisions 11-18, 14, 22)
def test_approved_decision_keys():
    d = config.thresholds()["decision"]
    assert d["family1_scope"] == "per_error_type" and d["family1_p_method"] == "bootstrap"
    assert d["h6_margin_test"] == "point_and_p0"
    assert d["family2_group_col"] == "group_vi" and d["family2_scope"] == "group_x_realization"
    assert d["h7b_require_each_part"] is True
    assert d["h1_near_chance_halfwidth"] == 0.05
    assert {"omission", "fabrication"} <= set(d["h1_diagnostic_types"])
    assert d["h2_decide_on"] == "ci_lo"
    assert d["h7a_enlarge_max_factor"] == 2
    assert d["struct_rule_ceiling_types"] == ["interval", "qtc", "axis", "hr", "contradiction"]
    # approved numbers untouched
    assert (d["dp_min"], d["far_max"], d["h6_margin"], d["h7a_equivalence_margin"], d["bootstrap_n"]) == (0.8, 0.1, 0.05, 0.02, 1000)
    assert (d["h4_text_equal_tol"], d["h4_llm_delta_gain_min"], d["h5_medical_nonsuperiority_margin"]) == (0.10, 0.10, 0.02)
    th = config.thresholds()["diagnostic_thresholds"]["QTc"]
    assert (th["upper"], th["upper_male"], th["upper_female"]) == (500, 450, 460)


def test_omission_secondary_severity_is_significant():
    assert config.taxonomy()["transforms"]["omission"]["secondary_severity"] == "significant"


# ------------------------------------------------------------------ decision 19: one δ basis (dev_tuning)
def _dev_ts() -> pd.DataFrame:
    """Significant dev triples: the dev_tuning ones drop 1.0, the others 0.2; plus held-out rows (ignored)."""
    rows = []
    for i in range(40):
        rows.append({"triple_id": f"t{i}", "split": "dev", "severity": "significant", "s_pos": 1.0,
                     "s_neg": 0.0 if i < 10 else 0.8})
    rows.append({"triple_id": "h0", "split": "heldout", "severity": "significant", "s_pos": 1.0, "s_neg": -5.0})
    return pd.DataFrame(rows)


def test_far_delta_basis_uses_dev_tuning_when_present(sandbox):
    from ecgmeta.config import PATHS

    ts = _dev_ts()
    d0, b0 = common.far_delta_basis("bleu4", ts=ts)
    assert b0 == "dev" and d0 == pytest.approx(0.5 * 0.2)            # median drop over every dev triple
    PATHS.splits_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"triple_id": [f"t{i}" for i in range(10)]}).to_csv(PATHS.splits_dir / "dev_tuning.csv", index=False)
    d1, b1 = common.far_delta_basis("bleu4", ts=ts)
    assert b1 == "dev_tuning" and d1 == pytest.approx(0.5 * 1.0)      # only the dev_tuning triples


def test_e2_uses_the_common_delta_basis():
    src = inspect.getsource(e2.run)
    assert "far_delta_basis(m, ts=ts)" in src and "delta_basis" in src
    assert "far_threshold(" not in src


# ------------------------------------------------------------------ decisions 21, 24: GREEN, second check
def _cells(rows):
    return pd.DataFrame(rows, columns=["metric", "metric_id", "error_type", "realization", "p_dp_gt_0.5", "dp", "lo",
                                       "hi", "passes_0.8_0.1"])


def test_green_llm_cells_are_not_family1_members(cfg):
    c = _cells([("green", "green", "rhythm_sub", "llm", 0.0, 0.9, 0.8, 1.0, True),
                ("green", "green", "rhythm_sub", "template", 0.0, 0.9, 0.8, 1.0, True),
                ("bleu4", "bleu4", "rhythm_sub", "llm", 0.0, 0.9, 0.8, 1.0, True)])
    f = e2.family1(c).set_index(["metric_id", "realization"])
    assert not f.loc[("green", "llm"), "family1_member"] and np.isnan(f.loc[("green", "llm"), "p_holm_family1"])
    assert f.loc[("green", "template"), "family1_member"] and f.loc[("bleu4", "llm"), "family1_member"]
    assert common.excluded_from_conclusions("green", "llm") and not common.excluded_from_conclusions("green", "bank")
    assert common.excluded_from_conclusions("green (x)", "llm")                     # display names too


def test_second_check_is_llm_for_bank_at_site_types(cfg):
    assert e2.second_check_part("rhythm_sub") == "bank"
    assert e2.second_check_part("qtc") == "llm" and e2.second_check_part("negation") == "llm"   # all / partly
    assert e2.second_check_part("qtc", "green") is None                            # GREEN's LLM part never counts
    rows = []
    for m in ("bleu4", "green"):
        for et in ("qtc", "rhythm_sub"):
            # template and llm detect; the bank part does not
            for real, p in (("template", 0.0), ("bank", 0.5), ("llm", 0.0)):
                rows.append((m, m, et, real, p, 0.9, 0.8, 1.0, True))
    s = e2.detection_summary(e2.family1(_cells(rows))).set_index(["metric_id", "error_type"])
    assert s.loc[("bleu4", "qtc"), "second_check"] == "llm"
    assert s.loc[("bleu4", "qtc"), "holds_template_and_second_check"]              # LLM checks the bank-at-site type
    assert not s.loc[("bleu4", "qtc"), "holds_template_and_real_bank"]
    assert s.loc[("bleu4", "rhythm_sub"), "second_check"] == "bank"
    assert not s.loc[("bleu4", "rhythm_sub"), "holds_template_and_second_check"]   # real bank fails
    assert s.loc[("green", "qtc"), "second_check"] == "không có"
    assert not s.loc[("green", "qtc"), "holds_template_and_second_check"]


def test_e3_pooled_row_leaves_out_green_llm(monkeypatch, sandbox):
    rng = np.random.default_rng(0)
    rows = []
    for real in ("template", "bank", "llm"):
        for i in range(60):
            sev = ["minor", "significant", "critical"][i % 3]
            drop = {"minor": 0.1, "significant": 0.2, "critical": 0.3}[sev]
            if real == "llm":
                drop = -drop                                                       # the LLM part is reversed
            rows.append({"triple_id": f"{real}{i}", "ecg_id": i, "split": "heldout", "error_type": "rhythm_sub",
                         "level": None, "severity": sev, "realization": real, "s_pos": 1.0,
                         "s_neg": 1.0 - drop + rng.normal(0, 0.01)})
    ts = pd.DataFrame(rows)
    monkeypatch.setattr(e3, "triple_scores", lambda m, *a, **k: ts.copy())
    monkeypatch.setattr(e3, "_pairs_cached", lambda: pd.DataFrame(columns=["dataset", "split", "pair_key", "item_id",
                                                                              "ecg_id", "which"]))
    out = e3.run(["green", "bleu4"])
    tau = out["E3_tau"].set_index("metric")
    assert tau.loc["green", "tau_b"] > 0.8 and tau.loc["bleu4", "tau_b"] < tau.loc["green", "tau_b"]
    assert "FAM-EXC-GREEN" in tau.loc["green", "note"] and tau.loc["bleu4", "note"] == ""
    assert {"lo", "hi"} <= set(out["E3_tau"].columns) and np.isfinite(tau.loc["green", "lo"])   # H2 reads 'lo'
    br = out["E3_tau_by_realization"].set_index(["metric", "realization"])
    assert br.loc[("green", "llm"), "excluded_from_conclusions"] and not br.loc[("bleu4", "llm"), "excluded_from_conclusions"]


def test_drop_excluded_only_touches_green():
    ts = pd.DataFrame({"realization": ["template", "llm"], "x": [1, 2]})
    assert len(common.drop_excluded(ts, "green")) == 1 and len(common.drop_excluded(ts, "bleu4")) == 2


# ------------------------------------------------------------------ results.py: H1 second check, H2 ci_lo, note
def _h1_cells(llm_text_dp: float) -> pd.DataFrame:
    d = config.thresholds()["decision"]
    rows = []
    for real in ("template", "bank", "llm"):
        for m in d["text_metrics"]:
            for et in d["h1_diagnostic_types"] + d["h1_measurement_types"]:
                dp = llm_text_dp if real == "llm" else 0.5
                rows.append({"metric": m, "realization": real, "error_type": et, "dp": dp, "lo": dp - 0.02,
                             "hi": dp + 0.02, "family1_member": True, "dp_gt_0.5_holm": dp - 0.02 > 0.5})
        for m in d["label_metrics"]:
            for et in d["h1_label_detect_types"]:
                rows.append({"metric": m, "realization": real, "error_type": et, "dp": 0.9, "lo": 0.85, "hi": 0.95,
                             "family1_member": True, "dp_gt_0.5_holm": True})
            for et in d["h1_label_miss_types"]:
                rows.append({"metric": m, "realization": real, "error_type": et, "dp": 0.5, "lo": 0.45, "hi": 0.55,
                             "family1_member": True, "dp_gt_0.5_holm": False})
    return pd.DataFrame(rows)


def test_h1_reads_llm_for_bank_at_site_types(cfg):
    assert results.h1_verdict(_h1_cells(0.5)).startswith("ủng hộ (")
    # text metrics clearly detect on the LLM part: the bank-at-site types (qtc, axis, ...) now fail clause a
    v = results.h1_verdict(_h1_cells(0.9))
    assert v.startswith("ủng hộ một phần") and "kiểm tra lại" in v
    # the LLM part of a real-bank type (rhythm_sub) does not count
    c = _h1_cells(0.5)
    c.loc[(c["realization"] == "llm") & (c["error_type"] == "rhythm_sub"), ["dp", "lo", "hi"]] = [0.95, 0.9, 1.0]
    assert results.h1_verdict(c).startswith("ủng hộ (")


def test_h2_decides_on_ci_lo_by_default():
    tau = pd.DataFrame({"metric": ["bleu4", "rougeL", "struct_rule"], "tau_b": [0.6, 0.3, 0.8], "lo": [0.45, 0.2, 0.7]})
    assert results.h2_verdict(tau).startswith("ủng hộ")                # point 0.6 but lower bound 0.45 < 0.5
    assert results.h2_verdict(tau.drop(columns="lo")).startswith(results.NA)


def test_results_uses_e6_ablation_note():
    src = inspect.getsource(results.write)
    assert "ABLATION_NOTE" in src and "Ablation: nhịp tim" not in src
    assert "E6_H7_sensitivity" in src


# ------------------------------------------------------------------ decisions 14 and 22: E6
def _scores(dp_target: float, seed: int, types=(("avb_grade", "heldout"), ("qtc", "heldout"), ("mi_location", "heldout")),
            n_per_cell: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows, k = [], 0
    for et, es in types:
        for real in ("template", "bank", "llm"):
            for i in range(n_per_cell):
                rows.append({"triple_id": f"{et}-{real}-{i}", "ecg_id": k // 3, "split": "heldout", "error_type": et,
                             "error_split": es, "realization": real})
                k += 1
    d = pd.DataFrame(rows)
    d["s_pos"] = 1.0
    d["s_neg"] = np.where(rng.random(len(d)) < dp_target, 0.0, 2.0)
    return d


def test_h7a_precision_caps_at_twice_the_template_part(cfg):
    j, sr = _scores(1.0, 0), _scores(0.6, 1)                              # wide CI: the need is far above the cap
    r = e6.h7a_precision(j, sr, n_target=360, limit=0.02)
    assert r["max_factor"] == 2 and r["n_template_cap"] == 720
    assert r["n_template_needed"] > 720 and r["capped"] and r["n_template_planned"] == 720
    assert r["halfwidth_at_cap"] == pytest.approx(r["halfwidth_dev"] * np.sqrt(r["n_dev"] / 720))
    eval_n = int(config.experiments()["eval_set"]["n"])
    assert r["eval_n_needed"] == 2 * eval_n
    r2 = e6.h7a_precision(j, sr, n_target=360, limit=10.0)                # precise enough: no enlargement
    assert not r2["capped"] and not r2["enlarge"] and r2["eval_n_needed"] == eval_n


def test_h7_sensitivity_drops_the_ceiling_types(cfg):
    judge = _scores(1.0, 0)
    bases = {"struct_rule": _scores(0.7, 1), "single_same_info": _scores(0.7, 2), "single_with_tool": _scores(0.7, 3),
             "single_same_budget": _scores(0.7, 4)}
    # Struct-Rule is perfect on qtc (a ceiling type): without qtc ECGJudge must still beat it
    bases["struct_rule"].loc[bases["struct_rule"]["error_type"] == "qtc", "s_neg"] = 0.0
    s = e6.h7_sensitivity(judge, bases)
    assert set(s["hypothesis"]) == {"H7a", "H7b"}
    assert (s["excluded_types"] == "interval, qtc, axis, hr, contradiction").all()
    final = s[s["hypothesis"] == "H7b"].iloc[-1]
    assert final["verdict"] == "ủng hộ"
    assert e6.h7_sensitivity(judge, {"single_same_info": bases["single_same_info"]}).empty


def test_e6_run_writes_the_sensitivity_table(sandbox, cfg, monkeypatch):
    data = {"ecgjudge": _scores(1.0, 0), "struct_rule": _scores(0.7, 1), "single_same_info": _scores(0.7, 2),
            "single_with_tool": _scores(0.7, 3), "single_same_budget": _scores(0.7, 4)}
    monkeypatch.setattr(e6, "_ev", lambda m: data[m] if m in data else (_ for _ in ()).throw(FileNotFoundError(m)))
    monkeypatch.setattr(e6, "load_scores", lambda *a, **k: pd.DataFrame())
    out = e6.run()
    assert "E6_H7_sensitivity" in out and len(out["E6_H7_sensitivity"])
    from ecgmeta.config import PATHS

    assert (PATHS.tables_dir / "E6_H7_sensitivity.csv").exists()


# ------------------------------------------------------------------ decision 27: E9 severity of the labels
def test_e9_label_severity_and_weights():
    w = config.severity_weight
    assert e9.label_severity("sai_muc", "1AVB") == "significant" and e9.label_severity("sai_muc", "CLBBB") == "significant"
    assert e9.label_severity("sai_vung", "IMI") == "significant" and e9.label_severity("sai_vung", "amI") == "significant"
    assert e9.label_severity("sai_vung", "ISCAL") == "minor"
    assert e9.label_severity("bo_sot", "IMI") is None
    errs = [{"type": "avb_grade", "code": "1AVB", "severity": "significant"},
            {"type": "mi_location", "code": "ISCAL", "severity": "minor"},
            {"type": "omission", "code": "NORM"},                               # not counted
            {"type": "omission", "code": "IMI"}]                                # taxonomy severity: critical
    assert e9.weighted_errors(errs) == w("significant") + w("minor") + w("critical")


def test_e9_report_errors_carry_label_severity(monkeypatch):
    monkeypatch.setattr(e9, "measurement_errors", lambda *a, **k: [])
    row = pd.Series({"ecg_id": 1, "danh_gia_tung_ma_goc (MA=dung|bo_sot|sai_vung|sai_muc; ...)":
                     "IMI=sai_vung; ISCAL=sai_vung; 1AVB=sai_muc; LVH=dung", "phat_hien_bia (liet_ke, cach nhau ;)": ""})
    recs = {1: {"meas": {}, "meas_valid": {}, "sex": "M"}}
    errs = {e["code"]: e for e in e9.report_errors(row, recs, "Sinus rhythm.")}
    assert errs["IMI"]["severity"] == "significant" and errs["ISCAL"]["severity"] == "minor"
    assert errs["1AVB"]["type"] == "avb_grade" and errs["1AVB"]["severity"] == "significant"
    assert "LVH" not in errs


def test_e9_swap_boot_share():
    ecg = np.repeat(np.arange(30), 2)
    model = np.tile(["a", "b"], 30)
    # backbone x: a > b by 0.3 on every ECG; backbone y: b > a by 0.3 -> a clear swap
    xa = pd.DataFrame({"ecg_id": ecg, "model": model, "score": np.where(model == "a", 0.8, 0.5)})
    xb = pd.DataFrame({"ecg_id": ecg, "model": model, "score": np.where(model == "a", 0.5, 0.8)})
    assert e9.swap_boot_share(xa, xb, "a", "b", n=200, seed=1) == 1.0
    # backbone z: a and b nearly tied with noise -> the swap holds in only part of the replicates
    rng = np.random.default_rng(0)
    xc = xa.assign(score=np.where(model == "a", 0.5, 0.5) + rng.normal(0, 0.1, len(xa)))
    share = e9.swap_boot_share(xa, xc, "a", "b", n=400, seed=1)
    assert 0.0 < share < 1.0
    assert np.isnan(e9.swap_boot_share(xa, xb.iloc[0:0], "a", "b", n=10))


# ------------------------------------------------------------------ decision 23: B on the bank sentences
def test_bank_sentence_f1():
    from ecgmeta.extractor_b.train import bank_sentence_f1

    class FakeB:
        def extract_labels(self, texts):
            return [{"IMI"}, {"NEG:STE_"}, set()]

    bank = pd.DataFrame({"sentence": ["Inferior infarct.", "No ST elevation.", "Left ventricular hypertrophy."],
                         "code": ["IMI", "STE_", "LVH"], "negated": [False, True, False]})
    r = bank_sentence_f1(FakeB(), bank)
    assert r["eval"] == "bank_sentences" and r["n"] == 3
    assert r["mean_f1"] == pytest.approx(2 / 3) and r["exact_match"] == pytest.approx(2 / 3)
    assert bank_sentence_f1(FakeB(), bank.iloc[0:0]) is None
