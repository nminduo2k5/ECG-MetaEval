"""E3 — sensitivity to severity (RQ2): drop = score(C+,R) - score(C-,R) vs severity -> Kendall tau-b
(main ordering and the alternative ordering); on 1/2/3-error chains: share of chains whose score does
not decrease."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import PATHS
from ..stats.core import kendall_tau_b, monotonicity_violation
from .common import _pairs_cached, alt_severity, available_metrics, display, metric_scores, save_table, severity_rank, triple_scores


def run(metrics: list[str] | None = None, split: str = "heldout") -> dict:
    metrics = metrics or available_metrics()
    tau_rows, mono_rows, drops = [], [], []
    p = _pairs_cached()
    multi = p[p["dataset"] == "multi"]
    for m in metrics:
        ts = triple_scores(m)
        ev = ts[(ts["split"] == split) & ts["severity"].isin(["minor", "significant", "critical"])].dropna(subset=["s_pos", "s_neg"])
        if ev.empty:
            continue
        drop = (ev["s_pos"] - ev["s_neg"]).to_numpy()
        sev = ev["severity"].map(severity_rank).to_numpy()
        sev_alt = np.array([severity_rank(alt_severity(t, l, s)) for t, l, s in zip(ev["error_type"], ev["level"], ev["severity"])])
        t, pv = kendall_tau_b(drop, sev)
        ta, pva = kendall_tau_b(drop, sev_alt)
        tau_rows.append({"metric": display(m), "tau_b": t, "p": pv, "tau_b_alt_order": ta, "p_alt": pva, "n": len(ev)})
        drops.append(pd.DataFrame({"metric": display(m), "severity": ev["severity"].to_numpy(), "drop": drop}))
        # chains
        sc = metric_scores(m)[["pair_key", "score"]]
        mm = multi.merge(sc, on="pair_key", how="left")
        mm = mm[mm["split"] == split]
        if len(mm):
            wide = mm.pivot_table(index="item_id", columns="which", values="score", aggfunc="first")
            wide = wide.rename(columns={"Cpos": "s0", "Cneg1": "s1", "Cneg2": "s2", "Cneg3": "s3"})
            r = monotonicity_violation(wide)
            mono_rows.append({"metric": display(m), **r})
    out = {"E3_tau": pd.DataFrame(tau_rows), "E3_monotonicity": pd.DataFrame(mono_rows),
           "E3_drops": pd.concat(drops, ignore_index=True) if drops else pd.DataFrame()}
    save_table(out["E3_tau"], f"E3_tau_{split}")
    save_table(out["E3_monotonicity"], f"E3_monotonicity_{split}")
    if len(out["E3_drops"]):
        out["E3_drops"].to_csv(PATHS.tables_dir / f"E3_drops_{split}.csv", index=False)
    return out
