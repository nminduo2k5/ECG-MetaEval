"""E5 — LLM-judge properties (RQ5) on splits/eval5000.csv.

Reduced design (budget decision of 06/12/2026): the main backbone runs 3 times (different seeds; identical
outputs at temperature 0 are themselves a stability result) -> Krippendorff alpha (interval) over runs; every
other backbone runs once (run0); MedGemma scores only the subset named in configs/experiments.yaml
(e5.medgemma_subset, a csv of triple_ids under splits/). Runs 1-2 are never required for a non-main backbone.

* D_p, ties and FAR per backbone and run on the eval5000 triples each backbone scored ('eval5000'), and on the
  triples scored by EVERY backbone at run0 ('common'): backbones are compared on the common triples only
* FAR threshold δ: from the splits/dev_tuning.csv triples (dev ECGs, significant errors) for every backbone and
  run, main/run0 included, so FAR is comparable across backbones (falls back to all dev triples, with
  delta_basis = 'dev', when dev_tuning.csv is missing)
* number of distinct score values used
* H5 (đề cương L300): D_p per backbone for measurement types vs diagnostic types; paired differences along the
  size ladder (14B - 8B, 30B - 14B); compression comparison (same model, two quantisations); medical vs general
  backbone of similar size, with the pre-registered non-superiority bound: "y khoa không vượt tổng quát" when
  the upper 95% bound of D_p(medical) - D_p(general) < decision.h5_medical_nonsuperiority_margin (0.02)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import PATHS, experiments, models, thresholds
from ..metrics.all_metrics import LLM_JUDGE_RUBRICS_E5
from ..stats.core import dp_ci, far_ci, krippendorff_alpha_interval, paired_dp_diff
from .common import control_scores, display, far_threshold, metric_scores, save_table, triple_scores

MEAS_TYPES = ["interval", "qtc", "axis", "hr"]
DIAG_TYPES_DEFAULT = ["rhythm_sub", "bbb_swap", "avb_grade", "mi_location"]
SIZE_LADDER_DEFAULT = [["q14b_8bit", "main"], ["q30b_4bit", "q14b_8bit"]]   # (larger, smaller): 14B - 8B, 30B - 14B
NONSUP_MARGIN_DEFAULT = 0.02


def _ids(name: str) -> set[str] | None:
    p = PATHS.splits_dir / (name if name.endswith(".csv") else f"{name}.csv")
    return set(pd.read_csv(p)["triple_id"]) if p.exists() else None


def _eval_ids() -> set[str]:
    return set(pd.read_csv(PATHS.splits_dir / "eval5000.csv")["triple_id"])


def medgemma_subset() -> tuple[str | None, set[str] | None]:
    """(backbone, triple_ids) of the reduced MedGemma run, from experiments.yaml e5.medgemma_subset."""
    cfg = experiments().get("e5") or {}
    name = cfg.get("medgemma_subset")
    if not name:
        return None, None
    bb = cfg.get("medgemma_backbone", "medgemma27b_4bit")
    ids = _ids(str(name).replace("splits/", ""))
    if ids is None:
        print(f"[e5] e5.medgemma_subset = {name} not found under splits/: {bb} is used on every triple it scored")
    return bb, ids


def type_groups() -> dict[str, list[str]]:
    d = thresholds()["decision"]
    return {"measurement": list(d.get("h1_measurement_types", MEAS_TYPES)),
            "diagnostic": list(d.get("h1_diagnostic_types", DIAG_TYPES_DEFAULT))}


def _scored(ts: pd.DataFrame) -> set[str]:
    return set(ts.dropna(subset=["s_pos", "s_neg"])["triple_id"])


def _row_stats(ev: pd.DataFrame, cs: pd.DataFrame, delta: float) -> dict:
    r = dp_ci(ev)
    f = far_ci(cs, delta)
    vals = pd.concat([ev["s_pos"], ev["s_neg"]]).dropna()
    return {"dp": r["dp"], "lo": r["lo"], "hi": r["hi"], "ties": r["ties"], "far": f["far"], "far_lo": f["lo"],
            "far_hi": f["hi"], "delta": delta, "n_distinct_scores": int(vals.round(6).nunique()), "n": r["n"],
            "n_ecg": r.get("n_ecg", 0)}


def h5_rubric_summary(rubric: str, by_group: pd.DataFrame, ladder: pd.DataFrame, med: dict | None,
                      general_largest: str) -> dict:
    """Per-rubric H5 clauses (RULES.md mục 9): (a) larger is more sensitive = every ladder step has a 95% CI lower
    bound > 0 on all types; (b) still not enough for measurement errors = D_p on measurement types of the largest
    general backbone < dp_min; (c) medical not better = non-superiority bound met."""
    dp_min = float(thresholds()["decision"]["dp_min"])
    lad = ladder[(ladder["rubric"] == rubric) & (ladder["types"] == "all")] if len(ladder) else ladder
    a = bool((lad["lo"] > 0).all()) if len(lad) else None
    g = by_group[(by_group["rubric"] == rubric) & (by_group["backbone"] == general_largest)
                 & (by_group["types"] == "measurement")] if len(by_group) else by_group
    b = bool((g["dp"] < dp_min).all()) if len(g) else None
    c = bool(med["medical_not_better"]) if med and np.isfinite(med.get("hi", np.nan)) else None
    return {"rubric": rubric, "larger_more_sensitive": a, "measurement_below_dp_min": b, "medical_not_better": c,
            "n_ladder_steps": int(len(lad)), "general_largest": general_largest}


def run(rubrics: list[str] | None = None) -> dict:
    rubrics = rubrics or LLM_JUDGE_RUBRICS_E5
    mcfg = models()
    backbones = list(dict.fromkeys(mcfg["e5_backbones"] + mcfg["e5_compression_pair"]))
    n_runs = int(mcfg["e5_repeats"])
    main_bb = "main"
    ladder_pairs = mcfg.get("e5_size_ladder") or SIZE_LADDER_DEFAULT
    margin = float(thresholds()["decision"].get("h5_medical_nonsuperiority_margin", NONSUP_MARGIN_DEFAULT))
    ev_ids = _eval_ids()
    tune_ids = _ids("dev_tuning")
    med_bb, med_ids = medgemma_subset()
    groups = type_groups()
    rows, alpha_rows, comp_rows, group_rows, ladder_rows, h5_rows = [], [], [], [], [], []
    for rb in rubrics:
        run0: dict[str, pd.DataFrame] = {}      # backbone -> eval5000 rows at run0
        delta0: dict[str, float] = {}
        cs0: dict[str, pd.DataFrame] = {}       # backbone -> control rows of those triples at run0
        for bb in backbones:
            per_run = []
            # every backbone: run0; the main backbone: every repeat (the reduced design never needs runs 1-2 elsewhere)
            for run in range(n_runs if bb == main_bb else 1):
                var = f"{bb}/run{run}"
                if not (PATHS.raw_dir / rb / bb / f"run{run}").exists():
                    continue
                ts = triple_scores(rb, var)
                ev = ts[ts["triple_id"].isin(ev_ids)]
                if bb == med_bb and med_ids is not None:
                    ev = ev[ev["triple_id"].isin(med_ids)]
                if ev["s_pos"].isna().all():
                    continue
                if tune_ids is not None:
                    delta, basis = far_threshold(rb, var, ts=ts, ids=tune_ids), "dev_tuning"
                else:
                    delta, basis = far_threshold(rb, var, ts=ts), "dev"
                cs = control_scores(rb, var)
                cs = cs[cs["triple_id"].isin(set(ev["triple_id"]))]
                rows.append({"rubric": display(rb), "backbone": bb, "run": run, "basis": "eval5000",
                             "delta_basis": basis, **_row_stats(ev, cs, delta)})
                if run == 0:
                    run0[bb], delta0[bb], cs0[bb] = ev, delta, cs
                per_run.append(metric_scores(rb, var).set_index("pair_key")["score"])
            if len(per_run) >= 2:
                keys = sorted(set.intersection(*[set(s.index) for s in per_run]))
                data = np.array([[s.get(k, np.nan) for k in keys] for s in per_run], float)
                identical = bool(np.all(np.nanstd(data, axis=0) == 0))
                alpha_rows.append({"rubric": display(rb), "backbone": bb, "n_runs": len(per_run), "n_pairs": len(keys),
                                   "krippendorff_alpha": krippendorff_alpha_interval(data), "all_runs_identical": identical})
        bbs = [b for b in backbones if b in run0]
        if not bbs:
            continue
        # common triples: scored by every backbone at run0 (MedGemma subset included) -> backbone comparisons
        common = set.intersection(*[_scored(run0[b]) for b in bbs])
        for bb in bbs:
            ev = run0[bb][run0[bb]["triple_id"].isin(common)]
            cs = cs0[bb][cs0[bb]["triple_id"].isin(common)]
            rows.append({"rubric": display(rb), "backbone": bb, "run": 0, "basis": "common",
                         "delta_basis": "dev_tuning" if tune_ids is not None else "dev",
                         **_row_stats(ev, cs, delta0[bb]), "n_backbones_common": len(bbs)})
            for gname, types in [("all", None)] + list(groups.items()):
                sub = ev if types is None else ev[ev["error_type"].isin(types)]
                r = dp_ci(sub)
                group_rows.append({"rubric": display(rb), "backbone": bb, "types": gname, "dp": r["dp"], "lo": r["lo"],
                                   "hi": r["hi"], "ties": r["ties"], "n": r["n"]})
        # size ladder: paired differences on the common triples of the two backbones (inner join on triple_id)
        for big, small in ladder_pairs:
            if big not in run0 or small not in run0:
                continue
            for gname, types in [("all", None)] + list(groups.items()):
                ta, tb = run0[big], run0[small]
                if types is not None:
                    ta, tb = ta[ta["error_type"].isin(types)], tb[tb["error_type"].isin(types)]
                d = paired_dp_diff(ta, tb)
                ladder_rows.append({"rubric": display(rb), "comparison": f"{big} - {small}", "larger": big, "smaller": small,
                                    "types": gname, **{k: v for k, v in d.items() if k not in ("boot", "p_one_sided")}})
        # compression: same model at two quantisations
        a, b = mcfg["e5_compression_pair"]
        if a in run0 and b in run0:
            d = paired_dp_diff(run0[a], run0[b])
            comp_rows.append({"rubric": display(rb), "comparison": f"{a} - {b}", **{k: v for k, v in d.items() if k != "boot"}})
        med = None
        a, b = mcfg["e5_medical_vs_general"]
        if a in run0 and b in run0:
            d = paired_dp_diff(run0[a], run0[b])
            med = {k: v for k, v in d.items() if k != "boot"}
            med.update({"nonsuperiority_margin": margin,
                        "medical_not_better": bool(np.isfinite(med.get("hi", np.nan)) and med["hi"] < margin)})
            comp_rows.append({"rubric": display(rb), "comparison": f"{a} - {b} (y khoa - tổng quát)", **med})
        general_largest = ladder_pairs[-1][0] if ladder_pairs else b
        h5_rows.append({**h5_rubric_summary(display(rb), pd.DataFrame(group_rows), pd.DataFrame(ladder_rows), med,
                                            general_largest), "n_common": len(common)})
    out = {"E5_backbones": pd.DataFrame(rows), "E5_stability": pd.DataFrame(alpha_rows),
           "E5_comparisons": pd.DataFrame(comp_rows), "E5_by_type_group": pd.DataFrame(group_rows),
           "E5_size_ladder": pd.DataFrame(ladder_rows), "E5_H5": pd.DataFrame(h5_rows)}
    for k, v in out.items():
        save_table(v, k)
    return out
