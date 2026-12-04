"""E6 — ECGJudge vs baselines (RQ6, RQ7), bảng T5, on the 5.000 held-out triples (eval5000).

* D_p overall, by error-type split (dev / held-out types) and by realization
* paired bootstrap of D_p(ECGJudge) - D_p(baseline); H6: diff >= 0.05 -> one-sided p = P(diff <= 0.05);
  Holm over the 4 baselines (family 2)
* H7a: TOST, ECGJudge vs Struct-Rule on the TEMPLATE part, margin ±0.02 (90% CI)
* H7b: ECGJudge - Struct-Rule > 0 on the bank and LLM parts (where Struct-Rule has no built-in advantage)
* ablations (minus agent 2..6); cost: calls, tokens, seconds per report
Honest reading (mục 9): if H6 holds against same-information but not same-budget, the gain comes from
compute, not from the division of roles. If H7b fails, deterministic rules are enough."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import PATHS, thresholds
from ..metrics.all_metrics import ABLATIONS, ECGJUDGE_BASELINES
from ..metrics.runner import load_scores
from ..stats.core import dp_ci, holm, paired_dp_diff, tost_equivalent
from .common import default_variant, display, save_table, triple_scores


def _ev(metric: str) -> pd.DataFrame:
    ids = set(pd.read_csv(PATHS.splits_dir / "eval5000.csv")["triple_id"])
    ts = triple_scores(metric)
    return ts[ts["triple_id"].isin(ids)]


def run() -> dict:
    margin_h6 = float(thresholds()["decision"]["h6_margin"])
    judge = _ev("ecgjudge")
    rows, cmp_rows = [], []
    for m in ["ecgjudge"] + ECGJUDGE_BASELINES + ABLATIONS:
        try:
            d = _ev(m)
        except Exception:
            continue
        if d["s_pos"].isna().all():
            continue
        r = dp_ci(d)
        row = {"metric": display(m), "dp": r["dp"], "lo": r["lo"], "hi": r["hi"], "ties": r["ties"], "n": r["n"]}
        for es, g in d.groupby("error_split"):
            row[f"dp_types_{es}"] = dp_ci(g)["dp"]
        for real, g in d.groupby("realization"):
            row[f"dp_{real}"] = dp_ci(g)["dp"]
        rows.append(row)
    for b in ECGJUDGE_BASELINES:
        try:
            db = _ev(b)
        except Exception:
            continue
        pdiff = paired_dp_diff(judge, db, margin=margin_h6)
        cmp_rows.append({"baseline": display(b), "diff": pdiff["diff"], "lo": pdiff["lo"], "hi": pdiff["hi"],
                         "p_H6": pdiff["p_one_sided"], "n": pdiff["n"]})
    cmp = pd.DataFrame(cmp_rows)
    if len(cmp):
        rej, padj = holm(cmp["p_H6"].tolist())
        cmp["p_H6_holm"] = padj
        cmp["H6_supported"] = rej
    # H7a / H7b vs Struct-Rule
    h7 = []
    try:
        sr = _ev("struct_rule")
        jt, st = judge[judge["realization"] == "template"], sr[sr["realization"] == "template"]
        d = paired_dp_diff(jt, st)
        h7.append({"test": "H7a TOST template (ECGJudge - Struct-Rule)", "diff": d["diff"],
                   **{f"tost_{k}": v for k, v in tost_equivalent(d["boot"]).items()}})
        for real in ("bank", "llm"):
            d = paired_dp_diff(judge[judge["realization"] == real], sr[sr["realization"] == real], margin=0.0)
            h7.append({"test": f"H7b {real} (ECGJudge - Struct-Rule > 0)", "diff": d["diff"], "lo": d["lo"], "hi": d["hi"],
                       "p_one_sided": d["p_one_sided"]})
    except Exception as e:  # pragma: no cover
        h7.append({"test": "H7", "error": str(e)})
    # cost per report
    cost_rows = []
    for m in ["ecgjudge", "single_same_info", "single_with_tool", "single_same_budget"]:
        sc = load_scores(m, default_variant(m))
        if sc.empty:
            continue
        meta = pd.json_normalize(sc["meta"])
        cost_rows.append({"metric": m, "calls_per_report": meta.get("calls", pd.Series(dtype=float)).mean(),
                          "prompt_tokens": meta.get("prompt_tokens", pd.Series(dtype=float)).mean(),
                          "completion_tokens": meta.get("completion_tokens", pd.Series(dtype=float)).mean()})
    cost = pd.DataFrame(cost_rows)
    runs = PATHS.runs_csv
    if runs.exists() and len(cost):
        rr = pd.read_csv(runs)
        sec = {}
        for m in cost["metric"]:
            sub = rr[rr["task"] == f"metric:{m}"]
            if len(sub) and sub["n_requests"].sum() > 0:
                sec[m] = sub["seconds"].sum() / sub["n_requests"].sum()
        cost["seconds_per_report"] = cost["metric"].map(sec)
    out = {"E6_T5": pd.DataFrame(rows), "E6_vs_baselines": cmp, "E6_H7": pd.DataFrame(h7), "E6_cost": cost}
    # JSON failure rate of ECGJudge (target <= 5%)
    js = load_scores("ecgjudge", default_variant("ecgjudge"))
    if len(js):
        from ..io_utils import read_jsonl_dir

        failed = [bool((r.get("raw") or {}).get("failed_agents")) for r in read_jsonl_dir(PATHS.raw_dir / "ecgjudge" / default_variant("ecgjudge"))]
        out["E6_json_failure"] = pd.DataFrame([{"share_pairs_with_failed_agent": float(np.mean(failed)) if failed else np.nan}])
    for k, v in out.items():
        save_table(v, k)
    return out
