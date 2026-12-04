"""E2 — detection by error type (RQ1, RQ3): D_p, ties, bootstrap CI by ECG per metric x error type x
realization; FAR on meaning-preserving controls with δ chosen on DEV ECGs. Reported on held-out ECGs
(dev shown as supplementary). Supplementary: the C+ = R design (shows how easily it is gamed).

Family 1 (RULES.md mục 9, giá trị tạm): one-sided bootstrap test D_p > 0.5 for every metric x error type
cell (realization = all), p = share of bootstrap replicates with D_p <= 0.5, Holm over all those cells."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..stats.core import decision, dp_ci, far_ci, holm
from .common import available_metrics, control_scores, display, far_threshold, save_table, triple_scores, wide


def run(metrics: list[str] | None = None, split: str = "heldout") -> dict:
    metrics = metrics or available_metrics()
    cell_rows, overall_rows, far_rows, sup_rows = [], [], [], []
    for m in metrics:
        ts = triple_scores(m)
        if ts["s_pos"].isna().all():
            continue
        delta = far_threshold(m, ts=ts)
        ev = ts[ts["split"] == split]
        o = dp_ci(ev)
        cs = control_scores(m)
        cs_ev = cs[cs["split"] == split]
        f = far_ci(cs_ev, delta)
        dec = decision(o["dp"], f["far"])
        overall_rows.append({"metric": display(m), "dp": o["dp"], "dp_lo": o["lo"], "dp_hi": o["hi"], "ties": o["ties"],
                             "far": f["far"], "far_lo": f["lo"], "far_hi": f["hi"], "delta": delta, "n": o["n"],
                             "passes_0.8_0.1": dec.passes,
                             "passes_dp0.7": o["dp"] >= 0.7 and f["far"] <= 0.1, "passes_dp0.9": o["dp"] >= 0.9 and f["far"] <= 0.1})
        for (et, real), g in ev.groupby(["error_type", "realization"]):
            r = dp_ci(g)
            cell_rows.append({"metric": display(m), "error_type": et, "realization": real, "dp": r["dp"], "lo": r["lo"],
                              "hi": r["hi"], "ties": r["ties"], "n": r["n"], "n_ecg": r["n_ecg"], "lo_le_0.5": r["lo"] <= 0.5})
        for et, g in ev.groupby("error_type"):
            r = dp_ci(g)
            p_chance = float(np.mean(np.asarray(r["boot"]) <= 0.5)) if "boot" in r else np.nan
            cell_rows.append({"metric": display(m), "error_type": et, "realization": "all", "dp": r["dp"], "lo": r["lo"],
                              "hi": r["hi"], "ties": r["ties"], "n": r["n"], "n_ecg": r["n_ecg"], "lo_le_0.5": r["lo"] <= 0.5,
                              "p_dp_gt_0.5": p_chance})
        for ct, g in cs_ev.groupby("control_type"):
            r = far_ci(g, delta)
            far_rows.append({"metric": display(m), "control_type": ct, "far": r["far"], "lo": r["lo"], "hi": r["hi"], "n": r["n"], "delta": delta})
        # supplementary: C+ = R
        sup = wide("ecgerr", "R_as_Cpos", "Cneg", m)
        sup = sup[sup["split"] == split]
        r = dp_ci(sup)
        sup_rows.append({"metric": display(m), "dp_Cpos_eq_R": r["dp"], "lo": r["lo"], "hi": r["hi"], "ties": r["ties"],
                         "dp_real_design": o["dp"]})
    cells = pd.DataFrame(cell_rows)
    if len(cells) and "p_dp_gt_0.5" in cells:
        prim = cells["realization"].eq("all") & cells["p_dp_gt_0.5"].notna()
        if prim.any():
            rej, padj = holm(cells.loc[prim, "p_dp_gt_0.5"].tolist())
            cells.loc[prim, "p_holm_family1"] = padj
            cells.loc[prim, "dp_gt_0.5_holm"] = rej
    out = {"E2_overall": pd.DataFrame(overall_rows), "E2_cells": cells,
           "E2_far_by_control": pd.DataFrame(far_rows), "E2_supp_CposEqR": pd.DataFrame(sup_rows)}
    for k, v in out.items():
        save_table(v, f"{k}_{split}")
    return out
