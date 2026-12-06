"""Statistics (mục 10) against reference implementations."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ecgmeta.stats import core


def test_dp_ties():
    d, ties = core.dp([3, 2, 1, 5], [1, 2, 4, 5])
    assert d == pytest.approx((1 + 0.5 + 0 + 0.5) / 4)
    assert ties == pytest.approx(0.5)


def test_dp_ci_bootstrap_by_ecg():
    rng = np.random.default_rng(0)
    n = 400
    df = pd.DataFrame({"ecg_id": np.repeat(np.arange(100), 4), "s_pos": rng.normal(1, 1, n), "s_neg": rng.normal(0, 1, n)})
    r = core.dp_ci(df)
    assert r["lo"] <= r["dp"] <= r["hi"]
    assert r["n"] == n and r["n_ecg"] == 100
    # same point estimate as the plan's slow version, and similar interval
    (lo, hi), _ = core.bootstrap_by_ecg(df, lambda d: core.dp(d["s_pos"], d["s_neg"])[0], n=300, seed=1)
    assert abs(lo - r["lo"]) < 0.03 and abs(hi - r["hi"]) < 0.03


def test_holm_matches_statsmodels():
    from statsmodels.stats.multitest import multipletests

    p = [0.01, 0.04, 0.03, 0.2]
    rej, padj = core.holm(p)
    r2, p2, _, _ = multipletests(p, method="holm")
    assert np.allclose(padj, p2) and list(rej) == list(r2)


def test_tost():
    inside = core.tost_equivalent(np.random.default_rng(0).normal(0.0, 0.005, 1000))
    outside = core.tost_equivalent(np.random.default_rng(0).normal(0.03, 0.005, 1000))
    assert inside["equivalent"] and not outside["equivalent"]


def test_paired_dp_diff_uses_same_resamples():
    rng = np.random.default_rng(2)
    n = 300
    base = pd.DataFrame({"triple_id": [f"t{i}" for i in range(n)], "ecg_id": np.repeat(np.arange(100), 3)})
    a = base.assign(s_pos=1.0, s_neg=np.where(rng.random(n) < 0.95, 0.0, 2.0))
    b = base.assign(s_pos=1.0, s_neg=np.where(rng.random(n) < 0.70, 0.0, 2.0))
    r = core.paired_dp_diff(a, b, margin=0.05)
    assert r["diff"] > 0.15 and r["lo"] > 0.05 and r["p_one_sided"] < 0.05


def test_far_delta_and_ci():
    assert core.far_delta(np.array([0.2, 0.4, 0.6, np.nan])) == pytest.approx(0.2)
    df = pd.DataFrame({"ecg_id": [1, 1, 2, 3], "s_pos": [1.0, 1.0, 1.0, 1.0], "s_ctrl": [1.0, 0.7, 0.95, 0.5]})
    r = core.far_ci(df, delta=0.2)
    assert r["far"] == pytest.approx(0.5)
    # δ <= 0 (metric does not separate errors): any drop counts
    assert core.far_ci(df, delta=0.0)["far"] == pytest.approx(0.75)


def test_kendall_wilson_kappa_alpha():
    from scipy.stats import kendalltau
    from sklearn.metrics import cohen_kappa_score
    from statsmodels.stats.proportion import proportion_confint

    x, y = [1, 2, 3, 4, 5, 5], [2, 1, 4, 3, 6, 6]
    assert core.kendall_tau_b(x, y)[0] == pytest.approx(kendalltau(x, y, variant="b").statistic)
    p, lo, hi = core.wilson(45, 50)
    lo2, hi2 = proportion_confint(45, 50, method="wilson")
    assert p == pytest.approx(0.9) and lo == pytest.approx(lo2) and hi == pytest.approx(hi2)
    a, b = ["dung", "bo_sot", "dung", "sai_vung"], ["dung", "bo_sot", "sai_muc", "sai_vung"]
    assert core.cohen_kappa(a, b) == pytest.approx(cohen_kappa_score(a, b))
    same = np.array([[1.0, 2.0, 3.0, 4.0]] * 3)
    assert core.krippendorff_alpha_interval(same) == pytest.approx(1.0)


def test_monotonicity():
    df = pd.DataFrame({"s0": [1.0, 1.0, 1.0], "s1": [0.8, 0.8, 0.8], "s2": [0.6, 0.8, 0.9]})
    r = core.monotonicity_violation(df)
    assert r["n"] == 3
    assert r["violation_strict"] == pytest.approx(2 / 3) and r["violation_weak"] == pytest.approx(1 / 3)


def test_win_rate():
    df = pd.DataFrame({"ecg_id": [1, 2, 3, 4], "s_real": [0.9, 0.5, 0.4, 0.7], "s_other": [0.1, 0.5, 0.6, 0.2]})
    r = core.win_rate(df)
    assert r["W"] == pytest.approx((1 + 0.5 + 0 + 1) / 4) and r["ties"] == pytest.approx(0.25)


def test_decision_rule():
    assert core.decision(0.85, 0.05).passes
    assert not core.decision(0.85, 0.2).passes
    assert not core.decision(0.75, 0.05).passes
    assert core.decision(0.75, 0.05, dp_min=0.7).passes


def test_holm_within_one_family_per_group():
    df = pd.DataFrame({"g": ["a", "a", "b", "b", "b"], "p": [0.01, 0.04, 0.01, np.nan, 0.03]})
    h = core.holm_within(df, "p", by=["g"], alpha=0.05)
    assert h["p_holm"].iloc[:2].tolist() == pytest.approx([0.02, 0.04])
    assert h["p_holm"].iloc[[2, 4]].tolist() == pytest.approx([0.02, 0.03])     # NaN p is left out of family b
    assert np.isnan(h["p_holm"].iloc[3]) and not h["holm_reject"].iloc[3]
    assert core.holm_within(df, "p")["p_holm"].iloc[0] == pytest.approx(0.04)   # one family over all rows


def test_p_greater_matches_ci_bound():
    rng = np.random.default_rng(0)
    boot = rng.normal(0.55, 0.02, 1000)
    p = core.p_greater(boot, 0.5)
    assert p == pytest.approx(np.mean(boot <= 0.5))
    # p < 0.025 <=> the 2.5th percentile is above 0.5
    assert (p < 0.025) == (np.percentile(boot, 2.5) > 0.5)
    pn = core.p_greater(boot, 0.5, point=0.55, method="normal")
    assert 0 < pn < 0.02
    assert core.p_greater(np.full(10, 0.7), 0.5, method="normal") == 0.0
    assert np.isnan(core.p_greater([], 0.5))


def test_subset_dp_diff_and_projection():
    rng = np.random.default_rng(3)
    n = 400
    df = pd.DataFrame({"ecg_id": np.repeat(np.arange(200), 2), "model": np.tile(["llama", "mistral"], 200), "s_pos": 1.0})
    df["s_neg"] = np.where(df["model"].eq("llama"), np.where(rng.random(n) < 0.9, 0.0, 2.0),
                           np.where(rng.random(n) < 0.7, 0.0, 2.0))
    r = core.subset_dp_diff(df, df["model"].eq("mistral"), df["model"].eq("llama"))
    assert r["diff"] < -0.1 and r["lo"] <= r["diff"] <= r["hi"] < 0 and r["n_a"] == r["n_b"] == 200
    assert np.isnan(core.subset_dp_diff(df, df["model"].eq("x"), df["model"].eq("llama"))["diff"])
    assert core.project_halfwidth(0.04, 400, 1600) == pytest.approx(0.02)
    assert np.isnan(core.project_halfwidth(0.04, 0, 1600))
