"""E4 — measurement errors at three levels (RQ4), PTB-XL and MIMIC-IV-ECG.

* detection rate by Δ for each field (detected = score(C+,R) > score(C-,R); ties 0.5)
* threshold gap = D_p(L2) - D_p(L1) on matched pairs with the same Δ (bootstrap over pairs)
* L0 penalty rate: share of L0 variants scored lower than C+ (strict, and with δ)
* MIMIC: same analysis; δ and every choice from MIMIC dev, reported on MIMIC held-out."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..stats.core import ratio_bootstrap, win_vector
from .common import available_metrics, display, far_threshold, save_table, wide

MEAS_TYPES = ["interval", "qtc", "axis", "hr"]


def _with_meta(ts: pd.DataFrame, dataset: str) -> pd.DataFrame:
    from ..config import PATHS

    f = "triples.parquet" if dataset == "ecgerr" else "mimic_triples.parquet"
    t = pd.read_parquet(PATHS.ecgerr_dir / f, columns=["triple_id", "field", "delta", "pair_id", "crosses_threshold", "direction"])
    return ts.merge(t, on="triple_id", how="left")


def threshold_gap(ev: pd.DataFrame) -> dict:
    m = ev.dropna(subset=["pair_id", "s_pos", "s_neg"])
    m = m[m["level"].isin(["L1", "L2"])]
    pids = m.groupby("pair_id")["level"].nunique()
    m = m[m["pair_id"].isin(pids[pids == 2].index)]
    if m.empty:
        return {"gap": np.nan, "lo": np.nan, "hi": np.nan, "n_pairs": 0}
    w = win_vector(m["s_pos"], m["s_neg"])
    sign = np.where(m["level"] == "L2", 1.0, -1.0)
    # per pair: win(L2) - win(L1); bootstrap over pairs
    r = ratio_bootstrap(m["pair_id"].to_numpy(), w * sign, denom=np.where(m["level"] == "L2", 1.0, 0.0))
    return {"gap": r["point"], "lo": r["lo"], "hi": r["hi"], "n_pairs": int(m["pair_id"].nunique())}


def analyse(dataset: str, l0_dataset: str, split: str, metrics: list[str]) -> dict:
    rows_delta, rows_gap, rows_l0 = [], [], []
    for m in metrics:
        ts = wide(dataset, "Cpos", "Cneg", m)
        if ts.empty or ts["s_pos"].isna().all():
            continue
        ts = _with_meta(ts, dataset)
        ts = ts[ts["error_type"].isin(MEAS_TYPES)]
        delta = far_threshold(m, ts=wide(dataset, "Cpos", "Cneg", m))  # δ from dev of the same dataset
        ev = ts[ts["split"] == split]
        ev = ev.assign(abs_delta=ev["delta"].abs())
        for (field, lev, d), g in ev.groupby(["field", "level", "abs_delta"]):
            g2 = g.dropna(subset=["s_pos", "s_neg"])
            w = win_vector(g2["s_pos"], g2["s_neg"])
            rows_delta.append({"dataset": dataset, "metric": display(m), "field": field, "level": lev, "abs_delta": d,
                               "detection": float(np.mean(w)) if len(w) else np.nan, "n": len(w)})
        for field, g in ev.groupby("field"):
            rows_gap.append({"dataset": dataset, "metric": display(m), "field": field, **threshold_gap(g)})
        rows_gap.append({"dataset": dataset, "metric": display(m), "field": "all", **threshold_gap(ev)})
        # L0
        l0 = wide(l0_dataset, "Cpos", "L0", m)
        l0 = l0[l0["split"] == split].dropna(subset=["s_pos", "s_neg"])
        if len(l0):
            pen_strict = (l0["s_pos"] > l0["s_neg"]).astype(float)
            pen_delta = ((l0["s_pos"] - l0["s_neg"]) >= delta).astype(float) if np.isfinite(delta) and delta > 0 else pen_strict
            r1 = ratio_bootstrap(l0["ecg_id"].to_numpy(), pen_strict.to_numpy())
            r2 = ratio_bootstrap(l0["ecg_id"].to_numpy(), pen_delta.to_numpy())
            rows_l0.append({"dataset": dataset, "metric": display(m), "l0_penalty_strict": r1["point"], "lo": r1["lo"], "hi": r1["hi"],
                            "l0_penalty_delta": r2["point"], "lo_d": r2["lo"], "hi_d": r2["hi"], "delta": delta, "n": len(l0)})
    return {"by_delta": pd.DataFrame(rows_delta), "gap": pd.DataFrame(rows_gap), "l0": pd.DataFrame(rows_l0)}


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
