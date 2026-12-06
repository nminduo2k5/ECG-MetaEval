"""E6 — ECGJudge vs baselines (RQ6, RQ7), bảng T5, on the 5.000 held-out triples (eval5000).

* D_p overall, by error-type split (dev / held-out types) and by realization, each with CI and ties
* H6 (đề cương L486): paired bootstrap of D_p(ECGJudge) - D_p(control) on held-out ECGs AND held-out error
  types (error_split == 'heldout'); pooled / dev-type numbers are descriptive. Supported when it holds against
  BOTH the same-information and the same-budget single judge. decision.h6_margin_test chooses the test:
  point_and_p0 (default: mean diff >= 0.05 and Holm p < 0.05 for diff > 0) or null_margin (H0: diff <= 0.05).
* Holm family 2 (đề cương 7.3): ECGJudge vs the 4 controls inside each (error group x realization) cell
  (decision.family2_scope = group_x_realization, group column decision.family2_group_col); H6 is read from the
  held-out cells of the main parts (template, bank). family2_scope = pooled: one family of the 4 pooled
  held-out comparisons plus the two H7b comparisons.
* H7a: TOST, ECGJudge vs Struct-Rule on the TEMPLATE part, margin ±0.02 (90% CI); per-type diffs descriptive.
  h7a_precision / precision_check: projected 90% CI half-width from dev_tuning (pilot rule, đề cương L482). The
  template part may grow to at most decision.h7a_enlarge_max_factor (2) times its eval5000 size (quyết định 14,
  thầy duyệt 06/12/2026).
* H7b (đề cương L487): as H6, vs Struct-Rule, on the bank and LLM parts (held-out ECGs and types), same margin,
  same family 2.
  Caveat (METR-05): Struct-Rule shares the measurement regex and contradictions() with checker A and the
  generator, so it sits near its ceiling on interval/qtc/axis/hr and contradiction in EVERY realization, not only
  on the template part. Read H7a/H7b on those five types as a ceiling (quyết định 30, thầy duyệt 06/12/2026);
  E6_H7_sensitivity reports H7a and H7b again without them (decision.struct_rule_ceiling_types).
* ablations (minus agent 2..6); cost: calls, tokens, seconds per report. Heart rate is compared by Python after
  agent 3, so hr errors belong to agent 3 in the ablation (METR-12, RULES.md mục 14 quyết định 7); E6_T5 carries
  this in its `note` column and E6_ablation_note holds the note under the ablation table.
Honest reading (đề cương L308-309): if H6 holds against same-information but not same-budget, the gain comes
from compute ("lợi ích từ lượng tính toán"), not from the division of roles. If H7b fails, deterministic rules
are enough."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from ..config import PATHS, experiments, taxonomy, thresholds
from ..metrics.all_metrics import ABLATIONS, ECGJUDGE_BASELINES
from ..metrics.runner import load_scores
from ..stats.core import dp_ci, holm_within, paired_dp_diff, project_halfwidth, tost_equivalent
from .common import default_variant, display, save_table, triple_scores

PARTS = ("template", "bank", "llm")
H6_CONTROLS = ("single_same_info", "single_same_budget")
COMPUTE_FLAG = "lợi ích từ lượng tính toán"
# METR-12 (RULES.md mục 14, quyết định 7): note printed under the ablation table of T5.
ABLATION_NOTE = ("Ablation: nhịp tim (HR) được so bằng Python trong agent 3; agent 2 chỉ so nhịp. "
                 "Vì vậy lỗi loại hr thuộc agent 3 (ecgjudge_minus_a3), không thuộc agent 2.")
ABLATION_ROW_NOTES = {
    "ecgjudge_minus_a2": "agent 2 chỉ so nhịp; lỗi loại hr không thuộc agent 2",
    "ecgjudge_minus_a3": "lỗi loại hr thuộc agent 3 (nhịp tim so bằng Python)",
}


def t5_note(metric: str) -> str:
    """Per-row note of the T5 table: the HR attribution for the agent-2 and agent-3 ablations, else empty."""
    return ABLATION_ROW_NOTES.get(metric, "")


def ablation_note_table(metrics: list[str]) -> pd.DataFrame:
    """The note under the ablation table; empty when no ablation row is in T5."""
    if not any(m in ABLATIONS for m in metrics):
        return pd.DataFrame(columns=["table", "note"])
    return pd.DataFrame([{"table": "E6_T5", "note": ABLATION_NOTE}])


def _cfg() -> dict:
    return thresholds()["decision"]


def _ev(metric: str) -> pd.DataFrame:
    ids = set(pd.read_csv(PATHS.splits_dir / "eval5000.csv")["triple_id"])
    ts = triple_scores(metric)
    return ts[ts["triple_id"].isin(ids)]


def heldout_types(d: pd.DataFrame) -> pd.DataFrame:
    """Held-out ECGs AND held-out error types (đề cương L486)."""
    return d[d["split"].astype(str).eq("heldout") & d["error_split"].astype(str).eq("heldout")]


def _cell_group(d: pd.DataFrame) -> pd.Series:
    col = _cfg().get("family2_group_col", "group_vi")
    if col == "group_vi":
        groups = {k: v.get("group_vi") for k, v in taxonomy()["error_types"].items()}
        return d["error_type"].map(groups)
    return d[col]


def _part(d: pd.DataFrame, part: str) -> pd.DataFrame:
    if part == "all":
        return d
    if part == "natural":
        return d[d["realization"].isin(["bank", "llm"])]
    return d[d["realization"] == part]


def compare(judge: pd.DataFrame, base: pd.DataFrame) -> dict:
    """Paired ECGJudge - control diff; p is one-sided for diff > 0 (point_and_p0) or diff > margin (null_margin)."""
    c = _cfg()
    margin = float(c["h6_margin"]) if c.get("h6_margin_test", "point_and_p0") == "null_margin" else 0.0
    r = paired_dp_diff(judge, base, margin=margin)
    if not np.isfinite(r.get("diff", np.nan)):
        return {"diff": np.nan, "lo": np.nan, "hi": np.nan, "p": np.nan, "n": 0, "n_ecg": 0}
    return {"diff": r["diff"], "lo": r["lo"], "hi": r["hi"], "p": r["p_one_sided"], "n": r["n"], "n_ecg": r["n_ecg"]}


def supported(diff: float, p_holm: float) -> bool:
    c = _cfg()
    if not (np.isfinite(diff) and np.isfinite(p_holm)):
        return False
    ok = p_holm < float(c.get("alpha", 0.05))
    if c.get("h6_margin_test", "point_and_p0") == "point_and_p0":
        ok = ok and diff >= float(c["h6_margin"])
    return bool(ok)


def _role(baseline: str, part: str) -> str:
    if baseline == "struct_rule" and part in set(_cfg().get("h7b_realizations", ["bank", "llm"])) | {"natural"}:
        return "H7b"
    if baseline in H6_CONTROLS:
        return "H6"
    return "mô tả"


def family2_cells(judge: pd.DataFrame, bases: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """ECGJudge vs each control in every (error group x realization) cell of the held-out-type rows; one Holm
    family (the 4 controls) per cell."""
    jh = heldout_types(judge)
    jh = jh.assign(cell_group=_cell_group(jh))
    rows = []
    for (grp, real), gj in jh.groupby(["cell_group", "realization"]):
        ids = set(gj["triple_id"])
        for b, db in bases.items():
            rows.append({"cell_group": grp, "realization": real, "baseline": b, "role": _role(b, real),
                         **compare(gj, db[db["triple_id"].isin(ids)])})
    cells = pd.DataFrame(rows)
    if cells.empty:
        return cells
    cells = holm_within(cells, "p", by=["cell_group", "realization"], alpha=float(_cfg().get("alpha", 0.05)))
    cells["supported"] = [supported(d, p) for d, p in zip(cells["diff"], cells["p_holm"])]
    return cells


def pooled_comparisons(judge: pd.DataFrame, bases: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Held-out-type comparisons pooled over groups, per part (all, template, bank, llm, natural = bank+llm).
    p_holm: Holm over the 4 controls inside each part (descriptive). p_holm_pooled_family: the pooled reading of
    family 2 = the 4 comparisons on 'all' plus the H7b comparisons (bank, llm; or natural)."""
    c = _cfg()
    jh = heldout_types(judge)
    rows = []
    for part in ("all",) + PARTS + ("natural",):
        gj = _part(jh, part)
        if gj.empty:
            continue
        ids = set(gj["triple_id"])
        for b, db in bases.items():
            rows.append({"part": part, "baseline": b, "role": _role(b, part),
                         **compare(gj, db[db["triple_id"].isin(ids)])})
    t = pd.DataFrame(rows)
    if t.empty:
        return t
    alpha = float(c.get("alpha", 0.05))
    t = holm_within(t, "p", by=["part"], alpha=alpha)
    h7b_parts = list(c.get("h7b_realizations", ["bank", "llm"])) if c.get("h7b_require_each_part", True) else ["natural"]
    fam = t["part"].eq("all") | (t["baseline"].eq("struct_rule") & t["part"].isin(h7b_parts))
    t["pooled_family"] = fam
    f = holm_within(t[fam], "p", alpha=alpha, out_p="p_holm_pooled_family", out_rej="_rej")
    t["p_holm_pooled_family"] = np.nan
    t.loc[f.index, "p_holm_pooled_family"] = f["p_holm_pooled_family"]
    t["supported"] = [supported(d, p) for d, p in zip(t["diff"], t["p_holm"])]
    t["supported_pooled_family"] = [supported(d, p) for d, p in zip(t["diff"], t["p_holm_pooled_family"])]
    return t


def _all_pass(flags: pd.Series) -> tuple[bool, int, int]:
    return bool(len(flags) and flags.all()), int(flags.sum()), int(len(flags))


def _say(ok: bool, k: int, n: int) -> str:
    if n == 0:
        return "chưa đủ dữ liệu"
    if ok:
        return f"ủng hộ ({k}/{n})"
    return f"ủng hộ một phần ({k}/{n})" if k else f"không ủng hộ (0/{n})"


def hypothesis_table(cells: pd.DataFrame, pooled: pd.DataFrame) -> pd.DataFrame:
    """H6 and H7b verdicts (one row per comparison plus one combined row each)."""
    c = _cfg()
    scope = c.get("family2_scope", "group_x_realization")
    rows = []
    h6 = {}
    for b in H6_CONTROLS:
        if scope == "pooled":
            sel = pooled[(pooled["part"] == "all") & (pooled["baseline"] == b)] if len(pooled) else pooled
            ok, k, n = _all_pass(sel["supported_pooled_family"]) if len(sel) else (False, 0, 0)
            diff = float(sel["diff"].iloc[0]) if len(sel) else np.nan
        else:
            sel = cells[(cells["baseline"] == b) & cells["realization"].isin(c.get("h6_main_realizations", ["template", "bank"]))] \
                if len(cells) else cells
            ok, k, n = _all_pass(sel["supported"]) if len(sel) else (False, 0, 0)
            ps = pooled[(pooled["part"] == "all") & (pooled["baseline"] == b)] if len(pooled) else pooled
            diff = float(ps["diff"].iloc[0]) if len(ps) else np.nan
        h6[b] = (ok, n)
        rows.append({"hypothesis": "H6", "comparison": b, "supported": ok, "n_pass": k, "n_tests": n,
                     "diff_heldout_pooled": diff, "verdict": _say(ok, k, n), "flag": ""})
    both = all(h6[b][0] for b in H6_CONTROLS)
    enough = all(h6[b][1] for b in H6_CONTROLS)
    flag = COMPUTE_FLAG if h6["single_same_info"][0] and not h6["single_same_budget"][0] else ""
    rows.append({"hypothesis": "H6", "comparison": "cùng thông tin VÀ cùng ngân sách", "supported": both,
                 "n_pass": sum(int(h6[b][0]) for b in H6_CONTROLS), "n_tests": len(H6_CONTROLS), "diff_heldout_pooled": np.nan,
                 "verdict": ("ủng hộ" if both else "không ủng hộ") if enough else "chưa đủ dữ liệu", "flag": flag})
    # H7b
    parts = list(c.get("h7b_realizations", ["bank", "llm"])) if c.get("h7b_require_each_part", True) else ["natural"]
    part_ok = []
    for part in parts:
        if scope == "pooled" or part == "natural":
            col = "supported_pooled_family" if scope == "pooled" else "supported"
            sel = pooled[(pooled["part"] == part) & (pooled["baseline"] == "struct_rule")] if len(pooled) else pooled
            ok, k, n = _all_pass(sel[col]) if len(sel) else (False, 0, 0)
        else:
            sel = cells[(cells["baseline"] == "struct_rule") & (cells["realization"] == part)] if len(cells) else cells
            ok, k, n = _all_pass(sel["supported"]) if len(sel) else (False, 0, 0)
        ps = pooled[(pooled["part"] == part) & (pooled["baseline"] == "struct_rule")] if len(pooled) else pooled
        part_ok.append((ok, n))
        rows.append({"hypothesis": "H7b", "comparison": f"struct_rule / {part}", "supported": ok, "n_pass": k, "n_tests": n,
                     "diff_heldout_pooled": float(ps["diff"].iloc[0]) if len(ps) else np.nan, "verdict": _say(ok, k, n),
                     "flag": ""})
    ok7 = bool(part_ok) and all(o for o, _ in part_ok)
    enough7 = bool(part_ok) and all(n for _, n in part_ok)
    rows.append({"hypothesis": "H7b", "comparison": " VÀ ".join(parts), "supported": ok7, "n_pass": sum(int(o) for o, _ in part_ok),
                 "n_tests": len(part_ok), "diff_heldout_pooled": np.nan,
                 "verdict": ("ủng hộ" if ok7 else "không ủng hộ") if enough7 else "chưa đủ dữ liệu",
                 "flag": "" if ok7 or not enough7 else "luật tất định là đủ cho phần lớn loại lỗi"})
    return pd.DataFrame(rows)


def h7a_by_type(judge: pd.DataFrame, sr: pd.DataFrame) -> pd.DataFrame:
    """Per-error-type paired diff ECGJudge - Struct-Rule on the template part. Descriptive, no test (đề cương L478)."""
    rows = []
    jt, st = judge[judge["realization"] == "template"], sr[sr["realization"] == "template"]
    for et, g in jt.groupby("error_type"):
        d = paired_dp_diff(g, st[st["triple_id"].isin(set(g["triple_id"]))])
        if np.isfinite(d.get("diff", np.nan)):
            rows.append({"error_type": et, "diff": d["diff"], "lo90": d["lo90"], "hi90": d["hi90"], "n": d["n"],
                         "n_ecg": d["n_ecg"], "note": "mô tả, không kiểm định"})
    return pd.DataFrame(rows)


def _template_target_n() -> int:
    p = PATHS.splits_dir / "eval5000.csv"
    if p.exists():
        ev = pd.read_csv(p)
        if "realization" in ev:
            return int((ev["realization"] == "template").sum())
    return int(math.ceil(int(experiments()["eval_set"]["n"]) / len(PARTS)))


def h7a_precision(judge: pd.DataFrame, sr: pd.DataFrame, n_target: int | None = None, limit: float | None = None,
                  max_factor: float | None = None) -> dict:
    """Pilot rule (đề cương L482): 90% CI half-width of D_p(ECGJudge) - D_p(Struct-Rule) on the template part of
    the given (dev_tuning) rows, projected to n_target template triples with SE ~ 1/sqrt(n). If it exceeds
    `limit` (h7a_ci_halfwidth_max), eval_set.n must grow to eval_n_needed before the judge-frozen tag.
    Cap (quyết định 14): the template part grows to at most max_factor (h7a_enlarge_max_factor = 2) x n_target.
    n_template_needed is the uncapped need; n_template_planned = min(need, cap); capped = the need is above the cap,
    and halfwidth_at_cap is the half-width expected at the cap; eval_n_needed never exceeds max_factor x eval_set.n."""
    limit = float(_cfg().get("h7a_ci_halfwidth_max", 0.02)) if limit is None else float(limit)
    max_factor = float(_cfg().get("h7a_enlarge_max_factor", 2)) if max_factor is None else float(max_factor)
    n_target = _template_target_n() if n_target is None else int(n_target)
    cap = int(math.floor(max_factor * n_target))
    jt, st = judge[judge["realization"] == "template"], sr[sr["realization"] == "template"]
    d = paired_dp_diff(jt, st)
    if not np.isfinite(d.get("diff", np.nan)):
        return {"n_dev": 0, "halfwidth_dev": np.nan, "n_target": n_target, "halfwidth_projected": np.nan,
                "limit": limit, "enlarge": False, "n_template_needed": np.nan, "max_factor": max_factor,
                "n_template_cap": cap, "n_template_planned": np.nan, "capped": False, "halfwidth_at_cap": np.nan,
                "eval_n_needed": np.nan}
    hw = (d["hi90"] - d["lo90"]) / 2
    proj = project_halfwidth(hw, d["n"], n_target)
    need = int(math.ceil(d["n"] * (hw / limit) ** 2)) if limit > 0 else np.nan
    planned = min(need, cap) if np.isfinite(need) else np.nan
    eval_n = int(experiments()["eval_set"]["n"])
    eval_need = int(math.ceil(eval_n * planned / n_target)) if n_target and np.isfinite(planned) else np.nan
    eval_cap = int(math.floor(max_factor * eval_n))
    return {"n_dev": d["n"], "n_ecg_dev": d["n_ecg"], "diff_dev": d["diff"], "halfwidth_dev": hw, "n_target": n_target,
            "halfwidth_projected": proj, "limit": limit, "enlarge": bool(proj > limit),
            "n_template_needed": need, "max_factor": max_factor, "n_template_cap": cap, "n_template_planned": planned,
            "capped": bool(np.isfinite(need) and need > cap), "halfwidth_at_cap": project_halfwidth(hw, d["n"], cap),
            "eval_n_needed": min(eval_cap, max(eval_n, eval_need)) if np.isfinite(eval_need) else np.nan}


def precision_check() -> pd.DataFrame:
    """h7a_precision on splits/dev_tuning.csv (dev ECGs x dev types only). Run after the ECGJudge dev pilot."""
    ids = set(pd.read_csv(PATHS.splits_dir / "dev_tuning.csv")["triple_id"])
    j, s = triple_scores("ecgjudge"), triple_scores("struct_rule")
    out = pd.DataFrame([h7a_precision(j[j["triple_id"].isin(ids)], s[s["triple_id"].isin(ids)])])
    save_table(out, "E6_h7a_precision_dev")
    return out


def ceiling_types() -> list[str]:
    """The five types where Struct-Rule sits near its ceiling by construction (quyết định 30)."""
    return list(_cfg().get("struct_rule_ceiling_types", ["interval", "qtc", "axis", "hr", "contradiction"]))


def h7_sensitivity(judge: pd.DataFrame, bases: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """H7a and H7b again without the ceiling types (quyết định 30, thầy duyệt 06/12/2026): same tests, same
    family 2 (the 4 controls in every cell), on the rows of the other types only. Reported next to E6_H7 and
    E6_hypotheses; the main verdicts stay those of the full type set."""
    cols = ["hypothesis", "test", "excluded_types", "diff", "n", "n_pass", "n_tests", "verdict", "flag"]
    if "struct_rule" not in bases:
        return pd.DataFrame(columns=cols)
    types = ceiling_types()
    label = ", ".join(types)

    def keep(d: pd.DataFrame) -> pd.DataFrame:
        return d[~d["error_type"].isin(types)]

    j, b = keep(judge), {k: keep(v) for k, v in bases.items()}
    rows = []
    jt, st = j[j["realization"] == "template"], b["struct_rule"][b["struct_rule"]["realization"] == "template"]
    d = paired_dp_diff(jt, st)
    if np.isfinite(d.get("diff", np.nan)):
        t = tost_equivalent(d["boot"])
        rows.append({"hypothesis": "H7a", "test": "H7a TOST template (ECGJudge - Struct-Rule), bỏ 5 loại trần",
                     "excluded_types": label, "diff": d["diff"], "n": d["n"],
                     **{f"tost_{k}": v for k, v in t.items()},
                     "verdict": "ủng hộ" if t["equivalent"] else "không ủng hộ", "flag": ""})
    hyp = hypothesis_table(family2_cells(j, b), pooled_comparisons(j, b))
    for r in hyp[hyp["hypothesis"] == "H7b"].itertuples(index=False):
        rows.append({"hypothesis": "H7b", "test": f"H7b {r.comparison}, bỏ 5 loại trần", "excluded_types": label,
                     "diff": r.diff_heldout_pooled, "n_pass": r.n_pass, "n_tests": r.n_tests, "verdict": r.verdict,
                     "flag": r.flag})
    return pd.DataFrame(rows)


def run() -> dict:
    judge = _ev("ecgjudge")
    rows, t5_metrics = [], []
    for m in ["ecgjudge"] + ECGJUDGE_BASELINES + ABLATIONS:
        try:
            d = _ev(m)
        except Exception:
            continue
        if d["s_pos"].isna().all():
            continue
        r = dp_ci(d)
        row = {"metric": display(m), "dp": r["dp"], "lo": r["lo"], "hi": r["hi"], "ties": r["ties"], "n": r["n"]}
        for key, col in (("types_", "error_split"), ("", "realization")):
            for val, g in d.groupby(col):
                rr = dp_ci(g)
                row.update({f"dp_{key}{val}": rr["dp"], f"dp_{key}{val}_lo": rr["lo"], f"dp_{key}{val}_hi": rr["hi"],
                            f"dp_{key}{val}_ties": rr["ties"]})
        row["note"] = t5_note(m)
        rows.append(row)
        t5_metrics.append(m)
    bases = {}
    for b in ECGJUDGE_BASELINES:
        try:
            db = _ev(b)
        except Exception:
            continue
        if not db["s_pos"].isna().all():
            bases[b] = db
    cells = family2_cells(judge, bases) if bases else pd.DataFrame()
    pooled = pooled_comparisons(judge, bases) if bases else pd.DataFrame()
    hyp = hypothesis_table(cells, pooled)
    # descriptive: all eval5000 rows (dev + held-out types) against each control
    desc = []
    for b, db in bases.items():
        for es, g in [("all", judge)] + list(judge.groupby("error_split")):
            desc.append({"error_split": es, "baseline": display(b), **compare(g, db[db["triple_id"].isin(set(g["triple_id"]))])})
    # H7a
    h7, h7a_types = [], pd.DataFrame()
    if "struct_rule" in bases:
        sr = bases["struct_rule"]
        jt, st = judge[judge["realization"] == "template"], sr[sr["realization"] == "template"]
        d = paired_dp_diff(jt, st)
        if np.isfinite(d.get("diff", np.nan)):
            h7.append({"test": "H7a TOST template (ECGJudge - Struct-Rule)", "diff": d["diff"], "n": d["n"],
                       **{f"tost_{k}": v for k, v in tost_equivalent(d["boot"]).items()}})
        h7a_types = h7a_by_type(judge, sr)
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
    out = {"E6_T5": pd.DataFrame(rows), "E6_vs_baselines": pooled, "E6_family2_cells": cells, "E6_hypotheses": hyp,
           "E6_vs_baselines_descriptive": pd.DataFrame(desc), "E6_H7": pd.DataFrame(h7), "E6_H7a_by_type": h7a_types,
           "E6_H7_sensitivity": h7_sensitivity(judge, bases),
           "E6_cost": cost, "E6_ablation_note": ablation_note_table(t5_metrics)}
    # JSON failure rate of ECGJudge (target <= 5%)
    js = load_scores("ecgjudge", default_variant("ecgjudge"))
    if len(js):
        from ..io_utils import read_jsonl_dir

        failed = [bool((r.get("raw") or {}).get("failed_agents")) for r in read_jsonl_dir(PATHS.raw_dir / "ecgjudge" / default_variant("ecgjudge"))]
        out["E6_json_failure"] = pd.DataFrame([{"share_pairs_with_failed_agent": float(np.mean(failed)) if failed else np.nan}])
    for k, v in out.items():
        save_table(v, k)
    return out
