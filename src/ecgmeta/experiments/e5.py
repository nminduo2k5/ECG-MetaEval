"""E5 — LLM-judge properties (RQ5) on splits/eval5000.csv.

4 backbones x every LLM-judge rubric; 3 runs each (different seeds; identical outputs at temperature 0
are themselves a stability result) -> Krippendorff alpha (interval) over runs; number of distinct
score values used; D_p and FAR per backbone; compression comparison (same model, two quantisations);
medical vs general backbone of similar size."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import PATHS, models
from ..metrics.all_metrics import LLM_JUDGE_RUBRICS_E5
from ..stats.core import dp_ci, far_ci, krippendorff_alpha_interval, paired_dp_diff
from .common import control_scores, display, far_threshold, metric_scores, save_table, triple_scores


def _eval_ids() -> set[str]:
    return set(pd.read_csv(PATHS.splits_dir / "eval5000.csv")["triple_id"])


def run(rubrics: list[str] | None = None) -> dict:
    rubrics = rubrics or LLM_JUDGE_RUBRICS_E5
    mcfg = models()
    backbones = list(dict.fromkeys(mcfg["e5_backbones"] + mcfg["e5_compression_pair"]))
    n_runs = int(mcfg["e5_repeats"])
    ev_ids = _eval_ids()
    rows, alpha_rows, comp_rows = [], [], []
    for rb in rubrics:
        for bb in backbones:
            per_run = []
            for run in range(n_runs):
                var = f"{bb}/run{run}"
                if not (PATHS.raw_dir / rb / bb / f"run{run}").exists():
                    continue
                ts = triple_scores(rb, var)
                ev = ts[ts["triple_id"].isin(ev_ids)]
                if ev["s_pos"].isna().all():
                    continue
                r = dp_ci(ev)
                delta = far_threshold(rb, var, ts=ts)
                cs = control_scores(rb, var)
                f = far_ci(cs[cs["triple_id"].isin(ev_ids)], delta)
                vals = pd.concat([ev["s_pos"], ev["s_neg"]]).dropna()
                rows.append({"rubric": display(rb), "backbone": bb, "run": run, "dp": r["dp"], "lo": r["lo"], "hi": r["hi"],
                             "ties": r["ties"], "far": f["far"], "far_lo": f["lo"], "far_hi": f["hi"],
                             "n_distinct_scores": int(vals.round(6).nunique()), "n": r["n"]})
                sc = metric_scores(rb, var).set_index("pair_key")["score"]
                per_run.append(sc)
            if len(per_run) >= 2:
                keys = sorted(set.intersection(*[set(s.index) for s in per_run]))
                data = np.array([[s.get(k, np.nan) for k in keys] for s in per_run], float)
                identical = bool(np.all(np.nanstd(data, axis=0) == 0))
                alpha_rows.append({"rubric": display(rb), "backbone": bb, "n_runs": len(per_run), "n_pairs": len(keys),
                                   "krippendorff_alpha": krippendorff_alpha_interval(data), "all_runs_identical": identical})
        # compression: same model at two quantisations
        a, b = mcfg["e5_compression_pair"]
        if (PATHS.raw_dir / rb / a / "run0").exists() and (PATHS.raw_dir / rb / b / "run0").exists():
            ta, tb = triple_scores(rb, f"{a}/run0"), triple_scores(rb, f"{b}/run0")
            ta, tb = ta[ta["triple_id"].isin(ev_ids)], tb[tb["triple_id"].isin(ev_ids)]
            d = paired_dp_diff(ta, tb)
            comp_rows.append({"rubric": display(rb), "comparison": f"{a} - {b}", **{k: v for k, v in d.items() if k != "boot"}})
        a, b = mcfg["e5_medical_vs_general"]
        if (PATHS.raw_dir / rb / a / "run0").exists() and (PATHS.raw_dir / rb / b / "run0").exists():
            ta, tb = triple_scores(rb, f"{a}/run0"), triple_scores(rb, f"{b}/run0")
            ta, tb = ta[ta["triple_id"].isin(ev_ids)], tb[tb["triple_id"].isin(ev_ids)]
            d = paired_dp_diff(ta, tb)
            comp_rows.append({"rubric": display(rb), "comparison": f"{a} - {b} (y khoa - tổng quát)", **{k: v for k, v in d.items() if k != "boot"}})
    out = {"E5_backbones": pd.DataFrame(rows), "E5_stability": pd.DataFrame(alpha_rows), "E5_comparisons": pd.DataFrame(comp_rows)}
    for k, v in out.items():
        save_table(v, k)
    return out
