"""E7 — recitation audit (RQ9), bảng T6 / hình F6. 3 models x 1.000 ECG fold 10.
Win rate W = share of ECGs whose report from the REAL ECG scores higher than the control condition
(zeroed signal, other patient's ECG, fixed template "Sinus rhythm. Normal ECG."); ties = 0.5; bootstrap CI.
Also: number of distinct reports each model produced."""
from __future__ import annotations

import pandas as pd

from ..config import PATHS
from ..stats.core import win_rate
from .common import _pairs_cached, available_metrics, display, metric_scores, save_table


def run(metrics: list[str] | None = None) -> dict:
    metrics = metrics or available_metrics()
    p = _pairs_cached()
    e7 = p[p["dataset"] == "e7"].copy()
    if e7.empty:
        return {}
    e7[["model", "condition"]] = e7["which"].str.split("|", n=1, expand=True)
    rows = []
    for m in metrics:
        sc = metric_scores(m)[["pair_key", "score"]]
        d = e7.merge(sc, on="pair_key", how="left")
        fixed = d[d["model"] == "fixed_template"][["ecg_id", "score"]].rename(columns={"score": "s_other"})
        for model, g in d[d["model"] != "fixed_template"].groupby("model"):
            real = g[g["condition"] == "real"][["ecg_id", "score"]].rename(columns={"score": "s_real"})
            for cond in ("zeroed", "swap"):
                oth = g[g["condition"] == cond][["ecg_id", "score"]].rename(columns={"score": "s_other"})
                r = win_rate(real.merge(oth, on="ecg_id"))
                rows.append({"metric": display(m), "model": model, "control": cond, **r})
            r = win_rate(real.merge(fixed, on="ecg_id"))
            rows.append({"metric": display(m), "model": model, "control": "fixed_template", **r})
    distinct = (e7[e7["model"] != "fixed_template"].groupby(["model", "condition"])["cand"]
                .agg(n_reports="size", n_distinct="nunique").reset_index())
    out = {"E7_T6": pd.DataFrame(rows), "E7_distinct_reports": distinct}
    for k, v in out.items():
        save_table(v, k)
    return out
