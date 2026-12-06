"""E3 — sensitivity to severity (RQ2): drop = score(C+,R) - score(C-,R) vs severity -> Kendall tau-b
(main ordering and the alternative ordering); on 1/2/3-error chains: share of chains whose score does
not decrease.

Every index has a 95% CI from 1.000 resamples of source ECGs (đề cương 7.3, Table 18): tau-b through
common.tau_ci, the monotonicity violation rate through a ratio bootstrap by ECG. tau-b is also reported
per realization (bảng T4: template and bank apart); E3_tau keeps the pooled row with realization 'all'.
The pooled row leaves out the cells excluded from conclusions (GREEN on the LLM part, FAM-EXC-GREEN, thầy duyệt
06/12/2026); H2 is decided on the lower 95% bound 'lo' of that row (decision.h2_decide_on = ci_lo)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import PATHS
from ..stats.core import monotonicity_violation, ratio_bootstrap
from .common import (EXCLUDED_NOTE, _pairs_cached, alt_severity, available_metrics, display, drop_excluded,
                     excluded_from_conclusions, metric_scores, save_table, severity_rank, tau_ci, triple_scores)

REALIZATIONS = ("template", "bank", "llm")


def chain_flags(wide: pd.DataFrame) -> pd.DataFrame:
    """Per chain (s0 = C+, s1..s3): strict = the score does not strictly decrease at every added error,
    weak = it increases somewhere (same rule as stats.core.monotonicity_violation). Chains with < 3 scores
    are dropped."""
    cols = [c for c in ("s0", "s1", "s2", "s3") if c in wide.columns]
    rows = []
    for idx, row in zip(wide.index, wide[cols].to_numpy(float)):
        row = row[~np.isnan(row)]
        if len(row) < 3:
            continue
        d = np.diff(row)
        rows.append({"index": idx, "strict": float(np.any(d >= 0)), "weak": float(np.any(d > 0))})
    return pd.DataFrame(rows, columns=["index", "strict", "weak"])


def tau_row(ev: pd.DataFrame) -> dict:
    drop = (ev["s_pos"] - ev["s_neg"]).to_numpy()
    sev = ev["severity"].map(severity_rank).to_numpy()
    sev_alt = np.array([severity_rank(alt_severity(t, l, s)) for t, l, s in zip(ev["error_type"], ev["level"], ev["severity"])])
    g = ev["ecg_id"].to_numpy()
    a, b = tau_ci(drop, sev, g), tau_ci(drop, sev_alt, g)
    return {"tau_b": a["tau"], "lo": a["lo"], "hi": a["hi"], "p": a["p"],
            "tau_b_alt_order": b["tau"], "lo_alt": b["lo"], "hi_alt": b["hi"], "p_alt": b["p"],
            "n": len(ev), "n_ecg": int(ev["ecg_id"].nunique())}


def run(metrics: list[str] | None = None, split: str = "heldout") -> dict:
    metrics = metrics or available_metrics()
    tau_rows, tau_real_rows, mono_rows, drops = [], [], [], []
    p = _pairs_cached()
    multi = p[p["dataset"] == "multi"]
    for m in metrics:
        ts = triple_scores(m)
        ev = ts[(ts["split"] == split) & ts["severity"].isin(["minor", "significant", "critical"])].dropna(subset=["s_pos", "s_neg"])
        if ev.empty:
            continue
        ev_c = drop_excluded(ev, m)
        if len(ev_c) >= 3:
            tau_rows.append({"metric": display(m), "realization": "all", **tau_row(ev_c),
                             "note": EXCLUDED_NOTE if len(ev_c) < len(ev) else ""})
        for real in REALIZATIONS:
            sub = ev[ev["realization"] == real] if "realization" in ev else ev.iloc[0:0]
            if len(sub) >= 3:
                excl = excluded_from_conclusions(m, real)
                tau_real_rows.append({"metric": display(m), "realization": real, **tau_row(sub),
                                      "excluded_from_conclusions": excl, "note": EXCLUDED_NOTE if excl else ""})
        drop = (ev["s_pos"] - ev["s_neg"]).to_numpy()
        drops.append(pd.DataFrame({"metric": display(m), "severity": ev["severity"].to_numpy(),
                                   "realization": ev["realization"].to_numpy() if "realization" in ev else None,
                                   "drop": drop}))
        # chains
        sc = metric_scores(m)[["pair_key", "score"]]
        mm = multi.merge(sc, on="pair_key", how="left")
        mm = mm[mm["split"] == split]
        if len(mm):
            wide = mm.pivot_table(index=["item_id", "ecg_id"], columns="which", values="score", aggfunc="first")
            wide = wide.rename(columns={"Cpos": "s0", "Cneg1": "s1", "Cneg2": "s2", "Cneg3": "s3"})
            r = monotonicity_violation(wide)
            fl = chain_flags(wide)
            ci = {}
            if len(fl):
                ecg = np.array([i[1] for i in fl["index"]])
                rs = ratio_bootstrap(ecg, fl["strict"].to_numpy())
                rw = ratio_bootstrap(ecg, fl["weak"].to_numpy())
                ci = {"lo": rs["lo"], "hi": rs["hi"], "lo_weak": rw["lo"], "hi_weak": rw["hi"], "n_ecg": int(len(set(ecg)))}
            mono_rows.append({"metric": display(m), **r, **ci})
    out = {"E3_tau": pd.DataFrame(tau_rows), "E3_tau_by_realization": pd.DataFrame(tau_real_rows),
           "E3_monotonicity": pd.DataFrame(mono_rows),
           "E3_drops": pd.concat(drops, ignore_index=True) if drops else pd.DataFrame()}
    save_table(out["E3_tau"], f"E3_tau_{split}")
    save_table(out["E3_tau_by_realization"], f"E3_tau_by_realization_{split}")
    save_table(out["E3_monotonicity"], f"E3_monotonicity_{split}")
    if len(out["E3_drops"]):
        out["E3_drops"].to_csv(PATHS.tables_dir / f"E3_drops_{split}.csv", index=False)
    return out
