"""E2 — detection by error type (RQ1, RQ3): D_p, ties, bootstrap CI by ECG per metric x error type x
realization; FAR on meaning-preserving controls with δ from the significant triples of splits/dev_tuning.csv for
every metric (quyết định 19, thầy duyệt 06/12/2026: the basis of ECGJudge and E5; column delta_basis; every dev
triple while dev_tuning.csv is missing). Reported on held-out ECGs (dev shown as supplementary). Supplementary:
the C+ = R design (shows how easily it is gamed).

Main result (đề cương L327, L329): the TEMPLATE part. A conclusion is a main conclusion only if it also holds
on the BANK part (column holds_template_and_bank). The LLM part is secondary; realization 'all' (the three
parts pooled) is descriptive only.

Family 1 (đề cương 7.3, RULES.md mục 9): one-sided bootstrap test D_p > 0.5 for every metric x error type
cell, separately for each realization; p = share of bootstrap replicates with D_p <= 0.5. Members = the RQ1
metric set (FINAL_METRICS; single judges, ablations and bertscore_xlmr are reported unadjusted). Holm inside
each error type (decision.family1_scope). A metric "phát hiện được" a type when the Holm-adjusted p is below
decision.detect_alpha_one_sided = 0.025, i.e. the Holm-adjusted 95% CI lower bound is above 0.5.

"Đáng tin" (đề cương L485): per error type, D_p of that type >= 0.8 and the metric's FAR <= 0.1 (FAR of the
same realization). The pooled pass in E2_overall is descriptive only.

Supplementary tables: D_p per error group (Bảng 13 'Nhóm'), D_p by direction for negation / certainty,
D_p per rewrite model on the LLM part (self-preference, descriptive), the FAR of C+ vs R (not pooled into
FAR), and the wording distance C+ vs C- per realization (LLM rewrites C+ and C- independently).

Omission (ECGE-06, RULES.md mục 14): triples whose dropped code comes from the secondary codes (the type-level
fallback of errors.omission_pool, omission_tier == 'secondary') are left out of every D_p table and reported
only in E2_omission_tier (descriptive), next to the primary-tier (MI / ischemia / injury) triples. Their
meaning-preserving controls stay in FAR (a control does not depend on the error).

Bank check (ECGE-08, RULES.md mục 16): for the types in taxonomy.yaml bank_template_at_error_site the bank part
uses template text at the error site, so "holds on the bank part" is not a real check there. E2_detection marks
them (bank_template_at_error_site, bank_check); holds_template_and_real_bank and trusted_template_and_real_bank
are False for them, whatever the bank numbers say. For those types the LLM part is the second check (quyết định
24, thầy duyệt 06/12/2026): second_check = 'llm', and holds_template_and_second_check /
trusted_template_and_second_check read the LLM part; for the other types second_check = 'bank'.

GREEN (FAM-EXC-GREEN, quyết định 34, thầy duyệt 06/12/2026): its cells on the LLM part get role 'mô tả', are not
family-1 members and are never a second check (common.EXCLUDED_FROM_CONCLUSIONS)."""
from __future__ import annotations

import difflib
import json

import numpy as np
import pandas as pd

from ..config import PATHS, taxonomy, thresholds
from ..ecgerr.errors import omission_tier
from ..metrics.all_metrics import FINAL_METRICS
from ..stats.core import decision, dp_ci, far_ci, holm_within, p_greater, subset_dp_diff
from .common import (EXCLUDED_NOTE, _pairs_cached, available_metrics, control_scores, display, excluded_from_conclusions,
                     far_delta_basis, save_table, triple_scores, wide)

PARTS = ("template", "bank", "llm")
ROLE = {"template": "chính", "bank": "kiểm tra chính", "llm": "phụ", "all": "mô tả"}
BANK_REAL = "ngân hàng thật"
BANK_TEMPLATE = "bank = template tại vị trí lỗi"
_CERT_RANK = {"possible": 0, "probable": 1, "definite": 2}


def _cfg() -> dict:
    return thresholds()["decision"]


def _base(metric: str) -> str:
    return str(metric).split("@")[0]


def group_of(error_type: str) -> str | None:
    return taxonomy()["error_types"].get(error_type, {}).get("group_vi")


def bank_template_scope(error_type: str) -> str:
    """'all' / 'partly' if the bank part uses template text at the error site for this type (taxonomy.yaml
    bank_template_at_error_site, RULES.md mục 16), else ''."""
    return str((taxonomy().get("bank_template_at_error_site") or {}).get(error_type) or "")


def bank_check_label(error_type: str) -> str:
    scope = bank_template_scope(error_type)
    if not scope:
        return BANK_REAL
    return BANK_TEMPLATE + (" (một phần)" if scope == "partly" else "")


def second_check_part(error_type: str, metric: str | None = None) -> str | None:
    """Part that checks a template conclusion: 'bank' where the bank part is real text at the error site, 'llm'
    for the bank_template_at_error_site types (quyết định 24). None when that part is excluded from conclusions
    for this metric (GREEN on the LLM part)."""
    part = "llm" if bank_template_scope(error_type) else "bank"
    if metric is not None and excluded_from_conclusions(metric, part):
        return None
    return part


def direction(error_type: str, detail) -> str | None:
    """Direction of a negation (old->new: absent->present / present->absent) or certainty (up / down) error."""
    if error_type not in ("negation", "certainty") or detail is None:
        return None
    if isinstance(detail, str):
        try:
            detail = json.loads(detail)
        except ValueError:
            return None
    if not isinstance(detail, dict):
        return None
    old, new = detail.get("old"), detail.get("new")
    if error_type == "negation":
        return f"{old}->{new}" if old and new else None
    ro, rn = _CERT_RANK.get(str(old)), _CERT_RANK.get(str(new))
    if ro is None or rn is None or ro == rn:
        return None
    return "up" if rn > ro else "down"


def _triple_meta() -> pd.DataFrame:
    """triple_id -> rewrite_model, direction, omission_tier (from ecgerr/triples.parquet; empty if it is missing)."""
    p = PATHS.ecgerr_dir / "triples.parquet"
    cols = ["triple_id", "rewrite_model", "direction_err", "omission_tier"]
    if not p.exists():
        return pd.DataFrame(columns=cols)
    t = pd.read_parquet(p)
    out = pd.DataFrame({"triple_id": t["triple_id"]})
    out["rewrite_model"] = t["rewrite_model"] if "rewrite_model" in t else None
    det = t["error_detail"] if "error_detail" in t else pd.Series([None] * len(t), index=t.index)
    out["direction_err"] = [direction(et, d) for et, d in zip(t["error_type"], det)]
    out["omission_tier"] = [omission_tier(d) if et == "omission" else None for et, d in zip(t["error_type"], det)]
    return out[cols]


def split_omission_tier(ev: pd.DataFrame, meta: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(main rows, secondary-tier omission rows). Main rows = every row except omission triples with
    omission_tier == 'secondary'; those are reported only in E2_omission_tier (ECGE-06)."""
    if ev.empty or meta.empty or "omission_tier" not in meta:
        return ev, ev.iloc[0:0]
    tier = ev["triple_id"].map(meta.drop_duplicates("triple_id").set_index("triple_id")["omission_tier"])
    sec = tier.eq("secondary").to_numpy() & ev["error_type"].eq("omission").to_numpy()
    return ev[~sec], ev[sec]


def _dp_row(r: dict) -> dict:
    return {"dp": r["dp"], "lo": r["lo"], "hi": r["hi"], "ties": r["ties"], "n": r["n"], "n_ecg": r["n_ecg"]}


def _passes(dp_value: float, far_value: float) -> dict:
    lo_s, hi_s = (_cfg().get("dp_sensitivity") or [0.7, 0.9])[:2]
    ok = np.isfinite(dp_value) and np.isfinite(far_value)
    return {"passes_0.8_0.1": bool(ok and decision(dp_value, far_value).passes),
            "passes_dp0.7": bool(ok and decision(dp_value, far_value, dp_min=lo_s).passes),
            "passes_dp0.9": bool(ok and decision(dp_value, far_value, dp_min=hi_s).passes)}


def family1(cells: pd.DataFrame) -> pd.DataFrame:
    """Holm family 1 on the p_dp_gt_0.5 column; one family per (realization, error type) by default."""
    c = _cfg()
    alpha = float(c.get("detect_alpha_one_sided", 0.025))
    by = ["realization", "error_type"] if c.get("family1_scope", "per_error_type") == "per_error_type" else ["realization"]
    out = cells.copy()
    excl = np.array([excluded_from_conclusions(m, r) for m, r in zip(out["metric_id"], out["realization"])], bool)
    out["family1_member"] = out["metric_id"].map(_base).isin(FINAL_METRICS) & out["p_dp_gt_0.5"].notna() & ~excl
    out["p_holm_family1"] = np.nan
    out["dp_gt_0.5_holm"] = False
    mem = out[out["family1_member"]]
    if len(mem):
        h = holm_within(mem, "p_dp_gt_0.5", by=by, alpha=alpha, out_p="p_holm_family1", out_rej="dp_gt_0.5_holm")
        out.loc[h.index, "p_holm_family1"] = h["p_holm_family1"]
        out.loc[h.index, "dp_gt_0.5_holm"] = h["dp_gt_0.5_holm"]
    out["dp_gt_0.5_holm"] = out["dp_gt_0.5_holm"].astype(bool)
    # metrics outside the family: unadjusted test at the same one-sided level (reported, not a conclusion)
    out["dp_gt_0.5_unadjusted"] = out["p_dp_gt_0.5"] < alpha
    return out


def detection_summary(cells: pd.DataFrame) -> pd.DataFrame:
    """One row per metric x error type: detected / trusted on each part, and the main-conclusion columns
    holds_template_and_bank (detection) and trusted_template_and_bank (D_p >= 0.8 and FAR <= 0.1)."""
    if cells.empty:
        return pd.DataFrame()
    rows = []
    for (m, mid, et), g in cells.groupby(["metric", "metric_id", "error_type"], sort=False):
        row = {"metric": m, "metric_id": mid, "error_type": et, "group_vi": group_of(et),
               "family1_member": bool(g["family1_member"].any())}
        for real in PARTS + ("all",):
            r = g[g["realization"] == real]
            if r.empty:
                row[f"dp_{real}"], row[f"detected_{real}"], row[f"trusted_{real}"] = np.nan, False, False
                continue
            r = r.iloc[0]
            row[f"dp_{real}"] = r["dp"]
            row[f"detected_{real}"] = bool(r["dp_gt_0.5_holm"]) if r["family1_member"] else bool(r["dp_gt_0.5_unadjusted"])
            row[f"trusted_{real}"] = bool(r["passes_0.8_0.1"])
        row["holds_template_and_bank"] = row["detected_template"] and row["detected_bank"]
        row["trusted_template_and_bank"] = row["trusted_template"] and row["trusted_bank"]
        # ECGE-08: where the bank part is template text at the error site, the bank part is not a second check
        scope = bank_template_scope(et)
        row["bank_template_at_error_site"] = bool(scope)
        row["bank_template_scope"] = scope
        row["bank_check"] = bank_check_label(et)
        row["holds_template_and_real_bank"] = row["holds_template_and_bank"] and not scope
        row["trusted_template_and_real_bank"] = row["trusted_template_and_bank"] and not scope
        # quyết định 24: the LLM part is the second check where the bank part is template text at the error site
        sc = second_check_part(et, mid)
        row["second_check"] = sc or "không có"
        row["detected_second_check"] = bool(row[f"detected_{sc}"]) if sc else False
        row["holds_template_and_second_check"] = bool(row["detected_template"] and row["detected_second_check"])
        row["trusted_template_and_second_check"] = bool(row["trusted_template"] and (row[f"trusted_{sc}"] if sc else False))
        rows.append(row)
    return pd.DataFrame(rows)


def wording_distance(a: str, b: str) -> float:
    """Normalised token edit distance 1 - ratio (difflib) between two texts."""
    ta, tb = str(a).split(), str(b).split()
    if not ta and not tb:
        return 0.0
    return float(1.0 - difflib.SequenceMatcher(a=ta, b=tb, autojunk=False).ratio())


def wording_table(split: str) -> pd.DataFrame:
    """Mean wording distance C+ vs C- per error type x realization. On the template part C+ and C- differ only
    at the error, so excess_over_template estimates the wording change outside the error span."""
    p = _pairs_cached()
    p = p[(p["dataset"] == "ecgerr") & (p["split"] == split) & p["which"].isin(["Cpos", "Cneg"])]
    if p.empty:
        return pd.DataFrame()
    w = p.pivot_table(index=["item_id", "error_type", "realization"], columns="which", values="cand", aggfunc="first").reset_index()
    w = w.dropna(subset=["Cpos", "Cneg"])
    w["dist"] = [wording_distance(a, b) for a, b in zip(w["Cpos"], w["Cneg"])]
    t = w.groupby(["error_type", "realization"])["dist"].agg(mean="mean", median="median", n="size").reset_index()
    base = t[t["realization"] == "template"].set_index("error_type")["mean"]
    t["excess_over_template"] = t["mean"] - t["error_type"].map(base)
    allt = w.groupby("realization")["dist"].agg(mean="mean", median="median", n="size").reset_index().assign(error_type="all")
    allt["excess_over_template"] = allt["mean"] - float(w.loc[w["realization"] == "template", "dist"].mean()) \
        if (w["realization"] == "template").any() else np.nan
    return pd.concat([t, allt[t.columns]], ignore_index=True)


def run(metrics: list[str] | None = None, split: str = "heldout") -> dict:
    metrics = metrics or available_metrics()
    p_method = str(_cfg().get("family1_p_method", "bootstrap"))
    meta = _triple_meta()
    cell_rows, overall_rows, far_rows, sup_rows, grp_rows, dir_rows, rw_rows, tier_rows = [], [], [], [], [], [], [], []
    for m in metrics:
        ts = triple_scores(m)
        if ts["s_pos"].isna().all():
            continue
        delta, delta_basis = far_delta_basis(m, ts=ts)
        ev_all = ts[ts["split"] == split]
        ev, ev_sec = split_omission_tier(ev_all, meta)
        o = dp_ci(ev)
        cs = control_scores(m)
        cs_ev = cs[cs["split"] == split]
        far = {"all": far_ci(cs_ev, delta)}
        for real in PARTS:
            far[real] = far_ci(cs_ev[cs_ev["realization"] == real], delta)
        f = far["all"]
        overall_rows.append({"metric": display(m), "metric_id": m, "dp": o["dp"], "dp_lo": o["lo"], "dp_hi": o["hi"],
                             "ties": o["ties"], "far": f["far"], "far_lo": f["lo"], "far_hi": f["hi"],
                             **{f"far_{real}": far[real]["far"] for real in PARTS},
                             "delta": delta, "delta_basis": delta_basis, "n": o["n"], **_passes(o["dp"], f["far"]),
                             "note": "mô tả (gộp mọi loại lỗi); quy tắc đáng tin xét theo từng loại lỗi ở E2_cells"})
        # cells: metric x error type x realization (+ 'all' = parts pooled, descriptive)
        for (et, real), g in list(ev.groupby(["error_type", "realization"])) + \
                [((et, "all"), g) for et, g in ev.groupby("error_type")]:
            r = dp_ci(g)
            far_r = far.get(real, far["all"])["far"]
            excl = excluded_from_conclusions(m, real)
            cell_rows.append({"metric": display(m), "metric_id": m, "error_type": et, "group_vi": group_of(et),
                              "realization": real, "role": "mô tả" if excl else ROLE.get(real, ""),
                              "excluded_from_conclusions": excl, "note": EXCLUDED_NOTE if excl else "",
                              **_dp_row(r), "lo_le_0.5": r["lo"] <= 0.5,
                              "p_dp_gt_0.5": p_greater(r.get("boot", []), 0.5, point=r["dp"], method=p_method),
                              "far": far_r, **_passes(r["dp"], far_r)})
        # error groups (Bảng 13 'Nhóm'): pooled and per main part
        evg = ev.assign(group_vi=ev["error_type"].map(group_of))
        for gname, g in evg.groupby("group_vi"):
            grp_rows.append({"metric": display(m), "metric_id": m, "group_vi": gname, "realization": "all", **_dp_row(dp_ci(g))})
            for real in ("template", "bank"):
                gr = g[g["realization"] == real]
                if len(gr):
                    grp_rows.append({"metric": display(m), "metric_id": m, "group_vi": gname, "realization": real,
                                     **_dp_row(dp_ci(gr))})
        # omission by code tier (ECGE-06): primary tier is in the main tables, secondary tier only here
        if len(ev_sec):
            om = pd.concat([ev[ev["error_type"] == "omission"].assign(omission_tier="primary"),
                            ev_sec.assign(omission_tier="secondary")], ignore_index=True)
            for tier, g in om.groupby("omission_tier"):
                for real, gr in [("all", g)] + list(g.groupby("realization")):
                    tier_rows.append({"metric": display(m), "metric_id": m, "omission_tier": tier, "realization": real,
                                      "in_main_tables": tier == "primary", **_dp_row(dp_ci(gr))})
        # direction of negation / certainty errors
        evm = ev.merge(meta, on="triple_id", how="left") if len(meta) else ev.assign(rewrite_model=None, direction_err=None)
        dd = evm[evm["direction_err"].notna()]
        for (et, dr), g in dd.groupby(["error_type", "direction_err"]):
            for real, gr in [("all", g)] + list(g.groupby("realization")):
                dir_rows.append({"metric": display(m), "metric_id": m, "error_type": et, "direction": dr,
                                 "realization": real, **_dp_row(dp_ci(gr))})
        # self-preference: LLM part by rewrite model (descriptive)
        llm = evm[(evm["realization"] == "llm") & evm["rewrite_model"].notna()].reset_index(drop=True)
        if len(llm):
            main_model = llm["rewrite_model"].value_counts().idxmax()
            for rm, g in llm.groupby("rewrite_model"):
                row = {"metric": display(m), "metric_id": m, "rewrite_model": rm, "is_main_rewriter": rm == main_model,
                       **_dp_row(dp_ci(g))}
                if rm != main_model:
                    d = subset_dp_diff(llm, llm["rewrite_model"].eq(rm), llm["rewrite_model"].eq(main_model))
                    row.update({"diff_vs_main": d["diff"], "diff_lo": d["lo"], "diff_hi": d["hi"]})
                rw_rows.append(row)
        # FAR by control type, pooled and per realization
        for ct, g in cs_ev.groupby("control_type"):
            for real, gr in [("all", g)] + list(g.groupby("realization")):
                r = far_ci(gr, delta)
                far_rows.append({"metric": display(m), "control_type": ct, "realization": real, "far": r["far"],
                                 "lo": r["lo"], "hi": r["hi"], "n": r["n"], "delta": delta, "delta_basis": delta_basis,
                                 "in_pooled_far": True})
        # C+ vs R: drop = score(R,R) - score(C+,R), same δ; reported outside the pooled FAR
        cr = wide("ecgerr", "R_as_Cpos", "Cpos", m)
        cr = cr[cr["split"] == split].rename(columns={"s_neg": "s_ctrl"})
        if len(cr) and cr[["s_pos", "s_ctrl"]].notna().all(axis=1).any():
            r = far_ci(cr, delta)
            far_rows.append({"metric": display(m), "control_type": "cpos_vs_r", "realization": "all", "far": r["far"],
                             "lo": r["lo"], "hi": r["hi"], "n": r["n"], "delta": delta, "delta_basis": delta_basis,
                             "in_pooled_far": False})
        # supplementary: C+ = R
        sup = wide("ecgerr", "R_as_Cpos", "Cneg", m)
        sup = sup[sup["split"] == split]
        r = dp_ci(sup)
        sup_rows.append({"metric": display(m), "dp_Cpos_eq_R": r["dp"], "lo": r["lo"], "hi": r["hi"], "ties": r["ties"],
                         "dp_real_design": o["dp"]})
    cells = pd.DataFrame(cell_rows)
    if len(cells):
        cells = family1(cells)
    out = {"E2_overall": pd.DataFrame(overall_rows), "E2_cells": cells,
           "E2_detection": detection_summary(cells) if len(cells) else pd.DataFrame(),
           "E2_groups": pd.DataFrame(grp_rows), "E2_direction": pd.DataFrame(dir_rows),
           "E2_rewrite_model": pd.DataFrame(rw_rows), "E2_far_by_control": pd.DataFrame(far_rows),
           "E2_supp_CposEqR": pd.DataFrame(sup_rows), "E2_wording_distance": wording_table(split),
           "E2_omission_tier": pd.DataFrame(tier_rows)}
    for k, v in out.items():
        save_table(v, f"{k}_{split}")
    return out
