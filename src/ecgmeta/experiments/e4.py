"""E4 — measurement errors at three levels (RQ4), PTB-XL and MIMIC-IV-ECG.

* detection rate by Δ for each field and level L0 / L1 / L2 (detected = score(C+,R) > score(C-,R); ties 0.5),
  with a 95% CI by ECG and the tie rate. L0 rows: C- is the L0 variant inside the tolerance (đề cương F3)
* threshold gap = D_p(L2) - D_p(L1) on matched pairs with the same Δ; 95% CI from resampling SOURCE ECGs
  (shared multinomial weights over ECGs, đề cương L475)
* L0 penalty rate: share of L0 variants scored lower than C+ (strict, and with δ)
* secondary (RULES.md mục 4): QTc by the sex-specific limits (>= 450 men / >= 460 women, decision 3):
  D_p(crosses_threshold_sex) - D_p(not crossing), rows with unknown sex dropped
* PTB-XL: δ on the common basis of E2 (splits/dev_tuning.csv significant triples, quyết định 19, thầy duyệt
  06/12/2026; column delta_basis)
* MIMIC: same analysis; δ and every choice from MIMIC dev, reported on MIMIC held-out."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from ..stats.core import _group_sums, bootstrap_weights, dp_ci, ratio_bootstrap, subset_dp_diff, win_vector
from .common import available_metrics, display, far_delta_basis, far_threshold, save_table, wide

MEAS_TYPES = ["interval", "qtc", "axis", "hr"]


def _meta_file(dataset: str) -> str:
    return {"ecgerr": "triples.parquet", "mimic": "mimic_triples.parquet", "l0": "l0_pairs.parquet",
            "mimic_l0": "mimic_l0_pairs.parquet"}[dataset]


def _with_meta(ts: pd.DataFrame, dataset: str) -> pd.DataFrame:
    """Join field / delta / pair_id / threshold flags from the triple files (L0 files for 'l0' / 'mimic_l0')."""
    from ..config import PATHS

    f = PATHS.ecgerr_dir / _meta_file(dataset)
    want = ["triple_id", "field", "delta", "pair_id", "crosses_threshold", "crosses_threshold_sex", "direction"]
    have = pq.read_schema(f).names if f.exists() else []
    cols = [c for c in want if c in have]
    if "triple_id" not in cols:
        return ts.assign(**{c: None for c in want[1:] if c not in ts.columns})
    t = pd.read_parquet(f, columns=cols).drop_duplicates("triple_id")
    out = ts.drop(columns=[c for c in cols[1:] if c in ts.columns]).merge(t, on="triple_id", how="left")
    for c in want[1:]:
        if c not in out.columns:
            out[c] = None
    return out


def threshold_gap(ev: pd.DataFrame, n: int | None = None, seed: int | None = None) -> dict:
    """D_p(L2) - D_p(L1) over complete matched pairs (one L1 and one L2 triple with the same pair_id).
    CI: source ECGs resampled with shared weights; gap* = weighted mean of L2 wins - weighted mean of L1 wins."""
    m = ev.dropna(subset=["pair_id", "s_pos", "s_neg"])
    m = m[m["level"].isin(["L1", "L2"])]
    pids = m.groupby("pair_id")["level"].nunique()
    m = m[m["pair_id"].isin(pids[pids == 2].index)]
    if m.empty:
        return {"gap": np.nan, "lo": np.nan, "hi": np.nan, "n_pairs": 0, "n_ecg": 0}
    w = win_vector(m["s_pos"], m["s_neg"])
    is2 = (m["level"] == "L2").to_numpy(float)
    is1 = 1.0 - is2
    g = m["ecg_id"].to_numpy()
    ug, W = bootstrap_weights(g, n, seed)
    with np.errstate(invalid="ignore", divide="ignore"):
        boot = ((W @ _group_sums(g, w * is2, ug)) / (W @ _group_sums(g, is2, ug))
                - (W @ _group_sums(g, w * is1, ug)) / (W @ _group_sums(g, is1, ug)))
    boot = boot[np.isfinite(boot)]
    point = float(w[is2 > 0].mean() - w[is1 > 0].mean())
    lo, hi = (np.percentile(boot, [2.5, 97.5]) if len(boot) else (np.nan, np.nan))
    return {"gap": point, "lo": float(lo), "hi": float(hi), "n_pairs": int(m["pair_id"].nunique()),
            "n_ecg": int(len(ug))}


def qtc_sex_gap(ev: pd.DataFrame) -> dict:
    """Secondary QTc analysis with the sex-specific limits: D_p(crosses 450/460) - D_p(does not cross)."""
    q = ev[(ev["field"] == "QTc") & ev["crosses_threshold_sex"].notna()].dropna(subset=["s_pos", "s_neg"])
    if q.empty:
        return {}
    cross = q["crosses_threshold_sex"].astype(bool).to_numpy()
    if not cross.any() or cross.all():
        return {}
    a, b = dp_ci(q[cross]), dp_ci(q[~cross])
    d = subset_dp_diff(q, cross, ~cross)
    return {"dp_l2_sex": a["dp"], "dp_l2_sex_lo": a["lo"], "dp_l2_sex_hi": a["hi"], "ties_l2_sex": a["ties"],
            "dp_l1_sex": b["dp"], "dp_l1_sex_lo": b["lo"], "dp_l1_sex_hi": b["hi"], "ties_l1_sex": b["ties"],
            "gap_sex": d["diff"], "lo": d["lo"], "hi": d["hi"], "n_l2_sex": d["n_a"], "n_l1_sex": d["n_b"],
            "n_dropped_unknown_sex": int(((ev["field"] == "QTc") & ev["crosses_threshold_sex"].isna()).sum())}


def _delta_rows(dataset: str, metric: str, ev: pd.DataFrame, level: str | None = None) -> list[dict]:
    rows = []
    keys = ["field", "abs_delta"] if level else ["field", "level", "abs_delta"]
    for k, g in ev.groupby(keys, dropna=True):
        field, lev, d = (k[0], level, k[1]) if level else k
        r = dp_ci(g)
        rows.append({"dataset": dataset, "metric": display(metric), "field": field, "level": lev, "abs_delta": d,
                     "detection": r["dp"], "lo": r["lo"], "hi": r["hi"], "ties": r["ties"], "n": r["n"]})
    return rows


def analyse(dataset: str, l0_dataset: str, split: str, metrics: list[str]) -> dict:
    rows_delta, rows_gap, rows_l0, rows_sex = [], [], [], []
    for m in metrics:
        ts = wide(dataset, "Cpos", "Cneg", m)
        if ts.empty or ts["s_pos"].isna().all():
            continue
        ts = _with_meta(ts, dataset)
        ts = ts[ts["error_type"].isin(MEAS_TYPES)]
        if dataset == "ecgerr":     # PTB-XL: the same δ as E2 (dev_tuning basis)
            delta, delta_basis = far_delta_basis(m, ts=wide(dataset, "Cpos", "Cneg", m))
        else:                       # MIMIC: δ from MIMIC dev (RULES.md mục 8 điểm 8)
            delta, delta_basis = far_threshold(m, ts=wide(dataset, "Cpos", "Cneg", m)), "mimic_dev"
        ev = ts[ts["split"] == split]
        ev = ev.assign(abs_delta=pd.to_numeric(ev["delta"], errors="coerce").abs())
        rows_delta += _delta_rows(dataset, m, ev)
        for field, g in ev.groupby("field"):
            rows_gap.append({"dataset": dataset, "metric": display(m), "field": field, **threshold_gap(g)})
        rows_gap.append({"dataset": dataset, "metric": display(m), "field": "all", **threshold_gap(ev)})
        sx = qtc_sex_gap(ev)
        if sx:
            rows_sex.append({"dataset": dataset, "metric": display(m), **sx})
        # L0
        l0 = wide(l0_dataset, "Cpos", "L0", m)
        l0 = l0[l0["split"] == split].dropna(subset=["s_pos", "s_neg"])
        if len(l0):
            pen_strict = (l0["s_pos"] > l0["s_neg"]).astype(float)
            pen_delta = ((l0["s_pos"] - l0["s_neg"]) >= delta).astype(float) if np.isfinite(delta) and delta > 0 else pen_strict
            r1 = ratio_bootstrap(l0["ecg_id"].to_numpy(), pen_strict.to_numpy())
            r2 = ratio_bootstrap(l0["ecg_id"].to_numpy(), pen_delta.to_numpy())
            rows_l0.append({"dataset": dataset, "metric": display(m), "l0_penalty_strict": r1["point"], "lo": r1["lo"], "hi": r1["hi"],
                            "l0_penalty_delta": r2["point"], "lo_d": r2["lo"], "hi_d": r2["hi"], "delta": delta,
                            "delta_basis": delta_basis, "n": len(l0)})
            # L0 by field x |Δ|: detection = win rate of C+ over the L0 variant (ties 0.5)
            l0m = _with_meta(l0, l0_dataset)
            l0m = l0m.assign(abs_delta=pd.to_numeric(l0m["delta"], errors="coerce").abs())
            rows_delta += _delta_rows(dataset, m, l0m, level="L0")
    return {"by_delta": pd.DataFrame(rows_delta), "gap": pd.DataFrame(rows_gap), "l0": pd.DataFrame(rows_l0),
            "qtc_sex": pd.DataFrame(rows_sex)}


def run(metrics: list[str] | None = None) -> dict:
    metrics = metrics or available_metrics()
    out = {}
    for ds, l0ds in (("ecgerr", "l0"), ("mimic", "mimic_l0")):
        r = analyse(ds, l0ds, "heldout", metrics)
        for k, v in r.items():
            save_table(v, f"E4_{ds}_{k}")
            out[f"{ds}_{k}"] = v
    # direction / magnitude comparison PTB-XL vs MIMIC
    g1, g2 = out.get("ecgerr_gap"), out.get("mimic_gap")
    if g1 is not None and g2 is not None and len(g1) and len(g2):
        cmp_ = g1[g1["field"] == "all"][["metric", "gap", "lo", "hi"]].merge(
            g2[g2["field"] == "all"][["metric", "gap", "lo", "hi"]], on="metric", suffixes=("_ptbxl", "_mimic"))
        cmp_["same_sign"] = np.sign(cmp_["gap_ptbxl"]) == np.sign(cmp_["gap_mimic"])
        save_table(cmp_, "E4_ptbxl_vs_mimic")
        out["compare"] = cmp_
    return out
