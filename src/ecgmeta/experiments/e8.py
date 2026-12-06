"""E8 — reference language (RQ3). The same English candidate scored against (a) the English reference
and (b) the German reference with the same content. Difference (b) - (a) with bootstrap CI by ECG;
D_p with each reference, each with its 95% CI by ECG and tie rate; German-English as a meaning-preserving
control for FAR (drop >= δ; δ of E2, on the dev_tuning basis, quyết định 19).
BERTScore: xlm-roberta-large on the German side (metric bertscore_xlmr)."""
from __future__ import annotations

import pandas as pd

from ..stats.core import dp_ci, ratio_bootstrap
from .common import _pairs_cached, available_metrics, display, far_delta_basis, metric_scores, save_table


def run(metrics: list[str] | None = None) -> dict:
    metrics = metrics or available_metrics()
    p = _pairs_cached()
    e8 = p[p["dataset"] == "e8"]
    if e8.empty:
        return {}
    rows = []
    for m in metrics:
        sc = metric_scores(m)[["pair_key", "score"]]
        d = e8.merge(sc, on="pair_key", how="left")
        w = d.pivot_table(index=["item_id", "ecg_id", "split"], columns="which", values="score", aggfunc="first").reset_index()
        need = {"Cpos_en", "Cneg_en", "Cpos_de", "Cneg_de"}
        if not need <= set(w.columns):
            continue
        w = w.dropna(subset=list(need))
        diff = (w["Cpos_de"] - w["Cpos_en"]).to_numpy()
        r = ratio_bootstrap(w["ecg_id"].to_numpy(), diff)
        dp_en = dp_ci(w.rename(columns={"Cpos_en": "s_pos", "Cneg_en": "s_neg"}))
        dp_de = dp_ci(w.rename(columns={"Cpos_de": "s_pos", "Cneg_de": "s_neg"}))
        delta, delta_basis = far_delta_basis(m)
        fa = ((w["Cpos_en"] - w["Cpos_de"]) >= delta).astype(float) if delta == delta and delta > 0 else (w["Cpos_en"] > w["Cpos_de"]).astype(float)
        far = ratio_bootstrap(w["ecg_id"].to_numpy(), fa.to_numpy())
        rows.append({"metric": display(m), "mean_diff_de_minus_en": r["point"], "lo": r["lo"], "hi": r["hi"],
                     "dp_ref_en": dp_en["dp"], "dp_en_lo": dp_en["lo"], "dp_en_hi": dp_en["hi"], "dp_en_ties": dp_en["ties"],
                     "dp_ref_de": dp_de["dp"], "dp_de_lo": dp_de["lo"], "dp_de_hi": dp_de["hi"], "dp_de_ties": dp_de["ties"],
                     "far_de_en": far["point"], "far_lo": far["lo"], "far_hi": far["hi"], "delta": delta,
                     "delta_basis": delta_basis, "n": len(w)})
    out = {"E8": pd.DataFrame(rows)}
    save_table(out["E8"], "E8")
    return out
