"""E7 — recitation audit (RQ9), bảng T6 / hình F6. 3 models x 1.000 ECG fold 10.
Win rate W = share of ECGs whose report from the REAL ECG scores higher than the control condition
(zeroed signal, other patient's ECG, fixed template "Sinus rhythm. Normal ECG."); ties = 0.5; bootstrap CI.
T6 also carries the mean metric score of the real reports and of the control (the fixed template's own score,
đề cương TABLE 22). E7_T6_by_superclass: the same W per PTB-XL superclass of the ECG (splits/e7.csv; RULES.md).
Also: number of distinct reports each model produced."""
from __future__ import annotations

import pandas as pd

from ..config import PATHS
from ..stats.core import win_rate
from .common import _pairs_cached, available_metrics, display, metric_scores, save_table

CONTROLS = ("zeroed", "swap", "fixed_template")


def _superclass() -> pd.DataFrame | None:
    p = PATHS.splits_dir / "e7.csv"
    if not p.exists():
        return None
    s = pd.read_csv(p)
    return s[["ecg_id", "superclass"]].drop_duplicates("ecg_id") if "superclass" in s.columns else None


def _w(real: pd.DataFrame, oth: pd.DataFrame) -> dict:
    d = real.merge(oth, on="ecg_id").dropna(subset=["s_real", "s_other"])
    nan = float("nan")
    r = win_rate(d) if len(d) else {"W": nan, "lo": nan, "hi": nan, "n": 0, "ties": nan}
    return {**r, "mean_score_real": float(d["s_real"].mean()) if len(d) else float("nan"),
            "mean_score_control": float(d["s_other"].mean()) if len(d) else float("nan")}


def run(metrics: list[str] | None = None) -> dict:
    metrics = metrics or available_metrics()
    p = _pairs_cached()
    e7 = p[p["dataset"] == "e7"].copy()
    if e7.empty:
        return {}
    e7[["model", "condition"]] = e7["which"].str.split("|", n=1, expand=True)
    sup = _superclass()
    rows, sup_rows = [], []
    for m in metrics:
        sc = metric_scores(m)[["pair_key", "score"]]
        d = e7.merge(sc, on="pair_key", how="left")
        fixed = d[d["model"] == "fixed_template"][["ecg_id", "score"]].rename(columns={"score": "s_other"})
        for model, g in d[d["model"] != "fixed_template"].groupby("model"):
            real = g[g["condition"] == "real"][["ecg_id", "score"]].rename(columns={"score": "s_real"})
            others = {c: g[g["condition"] == c][["ecg_id", "score"]].rename(columns={"score": "s_other"})
                      for c in ("zeroed", "swap")}
            others["fixed_template"] = fixed
            for cond in CONTROLS:
                rows.append({"metric": display(m), "model": model, "control": cond, **_w(real, others[cond])})
                if sup is not None:
                    rs = real.merge(sup, on="ecg_id", how="inner")
                    for sc_name, gs in rs.groupby("superclass"):
                        sup_rows.append({"metric": display(m), "model": model, "control": cond, "superclass": sc_name,
                                         **_w(gs[["ecg_id", "s_real"]], others[cond])})
    distinct = (e7[e7["model"] != "fixed_template"].groupby(["model", "condition"])["cand"]
                .agg(n_reports="size", n_distinct="nunique").reset_index())
    out = {"E7_T6": pd.DataFrame(rows), "E7_T6_by_superclass": pd.DataFrame(sup_rows), "E7_distinct_reports": distinct}
    for k, v in out.items():
        save_table(v, k)
    return out
