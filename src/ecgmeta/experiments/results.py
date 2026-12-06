"""Write RESULTS.md (mục 13, gói gửi thầy 20/12) from the tables in outputs/tables/.

The hypotheses H1-H9 are summarised as "ủng hộ / ủng hộ một phần / không ủng hộ / chưa đủ dữ liệu" with the
numbers that decide each. Wording follows đề cương mục 5 (bảng RQ-H) and the decision rules of mục 7.3; the
operational criteria are the pre-registered keys of configs/thresholds.yaml (decision block) and RULES.md mục 9.
Main conclusions come from the template part and must also hold on the bank part (đề cương L329). Where the bank
part is template text at the error site (taxonomy.yaml bank_template_at_error_site), the LLM part is the second
check (quyết định 24, thầy duyệt 06/12/2026; e2.second_check_part, column second_check of E2_detection). GREEN on
the LLM part never enters a verdict (FAM-EXC-GREEN).
H5 (RULES.md mục 9): three clauses, (1) along the size ladder 14B - 8B and 30B - 14B every step has a 95% CI lower
bound > 0 and the largest general backbone still has D_p < dp_min on measurement types, (2) the medical backbone
is not better than the general one of similar size (non-superiority bound, E5), (3) some model pair swaps between
two backbones under the same rubric (E9); swaps between metrics are descriptive only.
H8: ranking of the final metrics by -τ thật vs by D_p on ECGErr (E9).
t3_table(): bảng T3 (metric list) from configs/models.yaml and the metric registry."""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

from ..config import REPO_ROOT, thresholds
from ..io_utils import git_commit, read_table
from ..metrics.all_metrics import FINAL_METRICS

HYP = {
    "H1": "Metric chữ có D_p gần 0,5 với lỗi đổi bệnh và lỗi số đo; metric nhãn bắt được lỗi chẩn đoán nhưng bỏ sót "
          "lỗi số đo và vị trí chuyển đạo (phần template, giữ được trên ngân hàng câu)",
    "H2": "Ngoài ECGJudge và Struct-Rule, không metric nào đạt Kendall τb ≥ 0,5 giữa mức tụt điểm và mức nghiêm trọng",
    "H3": "Metric chữ có FAR cao nhất; LLM-judge cỡ 8B có FAR trên 0,1",
    "H4": "Metric chữ phạt sai lệch trong dung sai ngang với sai lệch vượt ngưỡng; metric nhãn không phản ứng với cả "
          "ba mức; LLM-judge chỉ phân biệt khi độ lệch lớn",
    "H5": "Backbone lớn hơn nhạy hơn nhưng chưa đủ với lỗi số đo; backbone y khoa không vượt backbone tổng quát cùng "
          "cỡ; ít nhất một cặp mô hình đổi thứ hạng khi đổi backbone (giữ nguyên metric)",
    "H6": "ECGJudge tăng D_p trung bình ≥ 0,05 (p Holm < 0,05, họ 2) so với cả judge đơn cùng thông tin lẫn judge đơn "
          "cùng ngân sách, trên ECG held-out và loại lỗi held-out",
    "H7a": "Trên phần template, ECGJudge và Struct-Rule tương đương trong biên ±0,02 D_p (TOST, CI 90%)",
    "H7b": "Như H6, so với Struct-Rule: ECGJudge hơn ≥ 0,05 D_p trên phần ngân hàng câu và phần LLM "
           "(ECG held-out, loại lỗi held-out)",
    "H8": "Thứ hạng metric trên báo cáo thật có nhãn (theo −τ thật) tương quan dương với thứ hạng trên ECGErr "
          "(Kendall ≥ 0,6)",
    "H9": "Template cố định (\"Sinus rhythm. Normal ECG.\") đạt điểm gần hoặc cao hơn báo cáo từ mô hình thật dưới "
          "metric chữ (CI 95% của W chứa 0,5 hoặc nằm dưới 0,5)",
}

# metric families of the final list (RULES.md mục 6.1), used by H3 "metric chữ có FAR cao nhất"
FAMILY = {"bleu4": "chữ", "rougeL": "chữ", "meteor": "chữ", "ciderD": "chữ", "bertscore": "nhúng",
          "scp_f1": "nhãn", "f1_ecgbert": "nhãn", "ce_f1": "nhãn",
          "report_score": "LLM-judge ECG", "gem_grounded": "LLM-judge ECG", "deepecgtok": "LLM-judge ECG",
          "ecg_llm": "LLM-judge ECG", "green": "chuyển từ X-quang", "crimson": "chuyển từ X-quang",
          "ratescore": "chuyển từ X-quang", "struct_rule": "luật", "ecgjudge": "đa agent"}
NA = "chưa đủ dữ liệu"


def _d() -> dict:
    return thresholds()["decision"]


def _t(name: str) -> pd.DataFrame | None:
    return read_table(name)


def _md(df: pd.DataFrame | None, n: int = 40) -> str:
    if df is None or df.empty:
        return "_(chưa có)_\n"
    try:
        return df.head(n).to_markdown(index=False, floatfmt=".3f") + "\n"
    except ImportError:
        return "```\n" + df.head(n).to_string(index=False) + "\n```\n"


def metric_id(df: pd.DataFrame) -> pd.Series:
    """Registry name of each row: the metric_id column if present, else the display name without suffixes."""
    if "metric_id" in df.columns:
        return df["metric_id"].astype(str).str.split("@").str[0]
    # strip any label "(bản tái tạo ...)" added by experiments.common.display, then the "@backbone/run" part
    return df["metric"].astype(str).str.replace(r" \(.*$", "", regex=True).str.split("@").str[0]


def _verdict(clauses: list[bool | None]) -> str:
    """All clauses true -> ủng hộ; some -> ủng hộ một phần; none -> không ủng hộ; a missing clause -> NA."""
    if not clauses or any(c is None for c in clauses):
        return NA
    if all(clauses):
        return "ủng hộ"
    return "ủng hộ một phần" if any(clauses) else "không ủng hộ"


def near_chance(dp: float, lo: float = np.nan, hi: float = np.nan, halfwidth: float | None = None) -> bool:
    """'Gần 0,5' (H1, H4): the 95% CI contains 0.5, or |D_p - 0.5| <= h1_near_chance_halfwidth."""
    hw = float(_d().get("h1_near_chance_halfwidth", 0.05)) if halfwidth is None else halfwidth
    in_ci = bool(np.isfinite(lo) and np.isfinite(hi) and lo <= 0.5 <= hi)
    return in_ci or bool(np.isfinite(dp) and abs(dp - 0.5) <= hw)


def _detected(r) -> bool:
    if "family1_member" in r and bool(r["family1_member"]) and "dp_gt_0.5_holm" in r:
        return bool(r["dp_gt_0.5_holm"])
    if "dp_gt_0.5_unadjusted" in r and pd.notna(r["dp_gt_0.5_unadjusted"]):
        return bool(r["dp_gt_0.5_unadjusted"])
    return bool(r["lo"] > 0.5)


def second_check_rows(c: pd.DataFrame) -> pd.DataFrame:
    """E2 cells of the second check of each (metric, error type): the bank part where it is real bank text, the
    LLM part for the bank-at-site types (quyết định 24). Needs column m_id. GREEN's LLM part is never one."""
    from .e2 import second_check_part

    want = np.array([second_check_part(et, m) or "" for et, m in zip(c["error_type"], c["m_id"])], dtype=object)
    return c[c["realization"].astype(str).to_numpy(dtype=object) == want]


def h1_verdict(cells: pd.DataFrame | None) -> str:
    """Both clauses on the template part and on the second check (real bank, or LLM for the bank-at-site types)."""
    if cells is None or cells.empty:
        return NA
    d = _d()
    c = cells.assign(m_id=metric_id(cells))
    types_a = list(d["h1_diagnostic_types"]) + list(d["h1_measurement_types"])
    out, ca, cb = [], [], []
    for part, p in (("template", c[c["realization"] == "template"]),
                    ("kiểm tra lại (bank thật; LLM với loại bank = template)", second_check_rows(c))):
        a = p[p["m_id"].isin(d["text_metrics"]) & p["error_type"].isin(types_a)]
        na = [near_chance(r.dp, r.lo, r.hi) for r in a.itertuples(index=False)]
        lab = p[p["m_id"].isin(d["label_metrics"])]
        det = [_detected(r) for _, r in lab[lab["error_type"].isin(d["h1_label_detect_types"])].iterrows()]
        miss = [not _detected(r) for _, r in lab[lab["error_type"].isin(d["h1_label_miss_types"])].iterrows()]
        ca.append(all(na) if na else None)
        cb.append(all(det) and all(miss) if det and miss else None)
        out.append(f"{part}: chữ gần 0,5 {sum(na)}/{len(na)} ô; nhãn bắt lỗi chẩn đoán {sum(det)}/{len(det)}, "
                   f"bỏ sót số đo/vị trí {sum(miss)}/{len(miss)}")
    clause_a = None if any(x is None for x in ca) else all(ca)
    clause_b = None if any(x is None for x in cb) else all(cb)
    return f"{_verdict([clause_a, clause_b])} ({'; '.join(out)})"


def h2_verdict(tau: pd.DataFrame | None) -> str:
    if tau is None or tau.empty:
        return NA
    d = _d()
    t = tau.assign(m_id=metric_id(tau))
    t = t[t["m_id"].isin(FINAL_METRICS)]
    if d.get("h2_decide_on", "point") == "ci_lo":
        if "lo" not in t.columns:   # do not fall back to the point estimate silently
            return f"{NA} (h2_decide_on = ci_lo nhưng bảng E3_tau chưa có cận dưới CI 'lo')"
        col = "lo"
    else:
        col = "tau_b"
    thr = float(d["h2_tau_b_min"])
    others = t[~t["m_id"].isin(d["h2_excluded"])]
    if others.empty:
        return NA
    reach = others[others[col] >= thr]["m_id"].tolist()
    ref = t[t["m_id"].isin(d["h2_excluded"])]
    ref_txt = ", ".join(f"{r.m_id} τb={r.tau_b:.2f}" for r in ref.itertuples(index=False))
    head = "ủng hộ" if not reach else "không ủng hộ"
    return (f"{head}: {len(reach)}/{len(others)} metric ngoài {'/'.join(d['h2_excluded'])} có τb ≥ {thr}"
            + (f" ({', '.join(reach)})" if reach else "") + (f"; {ref_txt}" if ref_txt else ""))


def h3_verdict(overall: pd.DataFrame | None) -> str:
    if overall is None or overall.empty:
        return NA
    d = _d()
    o = overall.assign(m_id=metric_id(overall))
    o = o[o["m_id"].isin(FINAL_METRICS)].assign(fam=lambda x: x["m_id"].map(FAMILY))
    parts = [p for p in d.get("family1_realizations", ["template", "bank"]) if f"far_{p}" in o.columns]
    cols = [f"far_{p}" for p in parts] or ["far"]
    ca, cb, txt = [], [], []
    every = d.get("h3_highest_rule", "family_mean") == "every_metric"
    for col in cols:
        fam = o.groupby("fam")[col].mean().dropna()
        if every:
            is_text = o["m_id"].isin(d["text_metrics"])
            tx, oth = o.loc[is_text, col].dropna(), o.loc[~is_text, col].dropna()
            ca.append(bool(tx.min() > oth.max()) if len(tx) and len(oth) else None)
        elif "chữ" not in fam or len(fam) < 2:
            ca.append(None)
        else:
            ca.append(bool(fam["chữ"] > fam.drop("chữ").max()))
        llm = o[o["m_id"].isin(d["llm8b_metrics"])][col].dropna()
        cb.append(bool((llm > float(d["h3_llm8b_far_min"])).all()) if len(llm) else None)
        txt.append(f"{col}: FAR chữ TB={fam.get('chữ', np.nan):.3f}, họ khác cao nhất="
                   f"{(fam.drop('chữ').max() if 'chữ' in fam and len(fam) > 1 else np.nan):.3f}; "
                   f"LLM-judge 8B > {d['h3_llm8b_far_min']}: {int((llm > float(d['h3_llm8b_far_min'])).sum())}/{len(llm)}")
    clause_a = None if any(x is None for x in ca) else all(ca)
    clause_b = None if any(x is None for x in cb) else all(cb)
    return f"{_verdict([clause_a, clause_b])} ({'; '.join(txt)})"


def _weighted(df: pd.DataFrame) -> float:
    df = df[df["n"] > 0]
    return float((df["detection"] * df["n"]).sum() / df["n"].sum()) if len(df) else np.nan


def h4_verdict(by_delta: pd.DataFrame | None, l0: pd.DataFrame | None) -> str:
    if by_delta is None or by_delta.empty or l0 is None or l0.empty:
        return NA
    d = _d()
    hw = float(d.get("h1_near_chance_halfwidth", 0.05))
    bd = by_delta.assign(m_id=metric_id(by_delta))
    lz = l0.assign(m_id=metric_id(l0)).set_index("m_id")
    pen_col = "l0_penalty_delta" if "l0_penalty_delta" in lz.columns else "l0_penalty_strict"

    def dp_level(m, lev):
        return _weighted(bd[(bd["m_id"] == m) & (bd["level"] == lev)])

    a = [abs(float(lz.loc[m, pen_col]) - dp_level(m, "L2")) <= float(d["h4_text_equal_tol"])
         for m in d["text_metrics"] if m in lz.index and np.isfinite(dp_level(m, "L2"))]
    b = [near_chance(dp_level(m, "L1"), halfwidth=hw) and near_chance(dp_level(m, "L2"), halfwidth=hw)
         and float(lz.loc[m, pen_col]) <= hw
         for m in d["label_metrics"] if m in lz.index and np.isfinite(dp_level(m, "L2"))]
    c = []
    for m in d["llm8b_metrics"]:
        g = bd[(bd["m_id"] == m) & bd["level"].isin(["L1", "L2"])]
        if g.empty:
            continue
        lows, highs = [], []
        for _, gf in g.groupby("field"):
            per = gf.groupby("abs_delta")[["detection", "n"]].apply(_weighted).dropna().sort_index()
            if len(per) >= 2:
                lows.append(per.iloc[0])
                highs.append(per.iloc[-1])
        if lows:
            lo_, hi_ = float(np.mean(lows)), float(np.mean(highs))
            c.append(hi_ - lo_ >= float(d["h4_llm_delta_gain_min"]) and lo_ < float(d["dp_min"]))
    clauses = [all(x) if x else None for x in (a, b, c)]
    return (f"{_verdict(clauses)} (chữ phạt L0 ngang L2: {sum(a)}/{len(a)}; nhãn không phản ứng: {sum(b)}/{len(b)}; "
            f"LLM-judge chỉ bắt khi |Δ| lớn: {sum(c)}/{len(c)})")


def h9_verdict(t6: pd.DataFrame | None) -> str:
    if t6 is None or t6.empty:
        return NA
    t = t6.assign(m_id=metric_id(t6))
    t = t[(t["control"] == "fixed_template") & t["m_id"].isin(_d()["text_metrics"])]
    if t.empty:
        return NA
    ok = t["lo"] <= 0.5
    head = "ủng hộ" if ok.all() else ("ủng hộ một phần" if ok.any() else "không ủng hộ")
    return f"{head}: {int(ok.sum())}/{len(t)} ô (metric chữ × mô hình) có cận dưới CI 95% của W ≤ 0,5"


def _hyp_rows(hyp: pd.DataFrame, h: str) -> str | None:
    sub = hyp[hyp["hypothesis"] == h]
    if sub.empty:
        return None
    final = sub.iloc[-1]
    parts = "; ".join(f"{r.comparison}: {r.verdict}" for r in sub.iloc[:-1].itertuples(index=False))
    flag = f" — {final['flag']}" if isinstance(final.get("flag"), str) and final["flag"] else ""
    return f"{final['verdict']}{flag} ({parts})"


def _flag(x) -> bool | None:
    """CSV round trip of an optional boolean: NaN / empty -> None."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return None
    if isinstance(x, str):
        return {"true": True, "false": False}.get(x.strip().lower())
    return bool(x)


def _all_rubrics(col: pd.Series) -> bool | None:
    vals = [f for f in (_flag(x) for x in col) if f is not None]
    return all(vals) if vals else None


def h5_verdict(e5h5: pd.DataFrame | None, s9: pd.DataFrame | None) -> str:
    """Clause 1: larger_more_sensitive and measurement_below_dp_min on every rubric with data; clause 2:
    medical_not_better on every rubric; clause 3: H5_supported of E9 (swap between backbones, same rubric)."""
    c1 = c2 = c3 = None
    txt = []
    if e5h5 is not None and len(e5h5):
        a, b = _all_rubrics(e5h5["larger_more_sensitive"]), _all_rubrics(e5h5["measurement_below_dp_min"])
        c1 = None if a is None or b is None else (a and b)
        c2 = _all_rubrics(e5h5["medical_not_better"])
        txt.append(f"lớn hơn nhạy hơn: {a}; số đo vẫn < dp_min: {b}; y khoa không vượt: {c2} "
                   f"({len(e5h5)} rubric)")
    if s9 is not None and len(s9) and "H5_supported" in s9.columns:
        r = s9.iloc[0]
        c3 = _flag(r.get("H5_supported"))
        txt.append(f"đổi thứ hạng khi đổi backbone: {c3} {r.get('H5_backbone_swaps', '')}")
    return f"{_verdict([c1, c2, c3])} ({'; '.join(txt) or 'chưa có bảng E5_H5 / E9_summary'})"


def h8_verdict(s9: pd.DataFrame | None) -> str:
    if s9 is None or not len(s9) or "H8_kendall_rank_tau" not in s9.columns:
        return NA
    r = s9.iloc[0]
    t = r.get("H8_kendall_rank_tau")
    if t is None or not np.isfinite(t):
        return NA
    thr = float(_d().get("h8_rank_tau_min", 0.6))
    n = r.get("H8_n_metrics")
    return (f"{'ủng hộ' if t >= thr else 'không ủng hộ'}: Kendall giữa thứ hạng theo −τ thật và theo D_p ECGErr = "
            f"{t:.3f} (ngưỡng {thr}" + (f", {int(n)} metric cuối" if n == n and n is not None else "") + ")")


# ---------------------------------------------------------------- T3 (metric list, đề cương TABLE 22)
# Parameter counts in billions (model cards). models.yaml may override with params_total_b / params_active_b.
PARAMS_B = {"Qwen/Qwen3-8B": (8.2, 8.2), "Qwen/Qwen3-14B": (14.8, 14.8), "Qwen/Qwen3-14B-AWQ": (14.8, 14.8),
            "Qwen/Qwen3-30B-A3B-GPTQ-Int4": (30.5, 3.3), "google/medgemma-27b-text-it": (27.0, 27.0),
            "StanfordAIMI/GREEN-RadLlama2-7b": (7.0, 7.0), "rajpurkarlab/medgemma-4b-it-crimson": (4.3, 4.3),
            "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext": (0.11, 0.11),
            "FacebookAI/xlm-roberta-large": (0.56, 0.56)}
QUANT_TEXT = {"none": "không nén", "fp8": "8-bit fp8 (nén lúc nạp)", "awq": "4-bit AWQ", "gptq": "4-bit GPTQ",
              "bitsandbytes": "4-bit bitsandbytes NF4 (nén lúc nạp, không phải AWQ/GPTQ)"}
ORIGIN = {"green": "gốc (mã và mô hình của tác giả)", "crimson": "gốc (mã và mô hình của tác giả)",
          "ratescore": "gốc (mã và mô hình của tác giả)", "scp_f1": "của bài này", "struct_rule": "của bài này",
          "ecgjudge": "của bài này (đề xuất)"}
BACKBONE_METRICS = ["ce_f1", "report_score", "gem_grounded", "deepecgtok", "ecg_llm", "ecgjudge"]


def _model_row(spec: dict) -> dict:
    hf = spec.get("hf_id")
    tot, act = PARAMS_B.get(hf, (None, None))
    tot, act = spec.get("params_total_b", tot), spec.get("params_active_b", act)
    q = str(spec.get("quantization", "none") or "none")
    return {"backbone": hf, "revision": spec.get("revision"), "params_total_b": tot, "params_active_b": act,
            "moe": bool(tot and act and act < tot), "quantization": QUANT_TEXT.get(q, q),
            "dtype": spec.get("dtype")}


def t3_table(save: bool = True) -> pd.DataFrame:
    """One row per final metric (main backbone) plus one row per E5 rubric x other backbone: họ, backbone, kích
    thước (total and active parameters), mức nén, gốc / tái tạo label (experiments.common.RECONSTRUCTION_LABEL)."""
    from ..config import models
    from .common import RECONSTRUCTION_LABEL, display

    mc = models()
    judges, enc, tr = mc["judges"], mc["encoders"], mc["transfer_metrics"]
    rows = []

    def add(metric: str, spec: dict | None, note: str = "", backbone_key: str = "") -> None:
        base = {"metric": metric, "family": FAMILY.get(metric, "khác"), "backbone_key": backbone_key or None,
                "backbone": None, "revision": None, "params_total_b": None, "params_active_b": None, "moe": False,
                "quantization": "—", "dtype": None}
        if spec:
            base.update(_model_row(spec))
        lab = RECONSTRUCTION_LABEL.get(metric)
        rows.append({**base, "origin": lab or ORIGIN.get(metric, "gốc"), "note": note})

    for m in FINAL_METRICS:
        if m in BACKBONE_METRICS:
            add(m, judges["main"], backbone_key="main")
        elif m == "bertscore":
            add(m, enc["bert_biomed"], "BERTScore, biến thể y sinh")
        elif m in ("green", "crimson"):
            add(m, tr[m])
        elif m == "ratescore":
            add(m, None, f"gói {tr['ratescore'].get('package')}")
        elif m in ("scp_f1", "struct_rule"):
            add(m, None, "bộ trích nhãn B (huấn luyện PTB-XL fold 1–8) + regex số đo")
        elif m == "f1_ecgbert":
            add(m, None, "bộ phân loại tự huấn luyện trên PTB-XL fold 1–8")
        else:
            add(m, None, "thư viện chuẩn")
    add("bertscore_xlmr", enc["xlmr"], "E8, tham chiếu tiếng Đức")
    from ..metrics.all_metrics import LLM_JUDGE_RUBRICS_E5

    for bb in dict.fromkeys(list(mc["e5_backbones"]) + list(mc["e5_compression_pair"])):
        if bb == "main":
            continue
        for m in LLM_JUDGE_RUBRICS_E5:
            add(f"{m}@{bb}", judges[bb], "E5", backbone_key=bb)
            rows[-1]["family"] = FAMILY.get(m, "khác")
            rows[-1]["origin"] = RECONSTRUCTION_LABEL.get(m) or rows[-1]["origin"]
    t = pd.DataFrame(rows)
    t.insert(0, "metric_id", t["metric"])
    t["metric"] = t["metric"].map(display)       # every table carries the label (scripts/13_self_check.py)
    if save:
        from .common import save_table

        save_table(t, "T3_metrics")
    return t


def verdicts() -> dict[str, str]:
    v = {k: NA for k in HYP}
    v["H1"] = h1_verdict(_t("E2_cells_heldout"))
    v["H2"] = h2_verdict(_t("E3_tau_heldout"))
    v["H3"] = h3_verdict(_t("E2_overall_heldout"))
    v["H4"] = h4_verdict(_t("E4_ecgerr_by_delta"), _t("E4_ecgerr_l0"))
    s9 = _t("E9_summary")
    v["H8"] = h8_verdict(s9)
    v["H5"] = h5_verdict(_t("E5_H5"), s9)
    hyp = _t("E6_hypotheses")
    if hyp is not None and len(hyp):
        v["H6"] = _hyp_rows(hyp, "H6") or NA
        v["H7b"] = _hyp_rows(hyp, "H7b") or NA
    h7 = _t("E6_H7")
    if h7 is not None and len(h7) and "test" in h7:
        a = h7[h7["test"].astype(str).str.startswith("H7a")]
        if len(a) and "tost_equivalent" in a:
            v["H7a"] = (f"{'ủng hộ' if bool(a.iloc[0]['tost_equivalent']) else 'không ủng hộ'} "
                        f"(CI90 [{a.iloc[0]['tost_lo']:.3f}, {a.iloc[0]['tost_hi']:.3f}], biên ±{a.iloc[0]['tost_margin']})")
    v["H9"] = h9_verdict(_t("E7_T6"))
    return v


def write() -> str:
    d = thresholds()["decision"]
    v = verdicts()
    parts = [f"# RESULTS — ECG-MetaEval\n\nSinh tự động bởi `python scripts/12_analyze.py --results` lúc "
             f"{dt.datetime.now():%Y-%m-%d %H:%M}, commit `{git_commit()}`.\n\n",
             f"Quy tắc quyết định (RULES.md): D_p ≥ {d['dp_min']} và FAR ≤ {d['far_max']} (báo cáo thêm 0,7 và 0,9); "
             f"H6 ≥ {d['h6_margin']}; TOST ±{d['h7a_equivalence_margin']} (CI 90%); bootstrap {d['bootstrap_n']} lần theo ECG; "
             f"α = {d.get('alpha', 0.05)}; \"phát hiện được\" = Holm một phía α = {d.get('detect_alpha_one_sided', 0.025)} "
             f"(cận dưới CI 95% > 0,5), họ 1 = {d.get('family1_scope')}, họ 2 = {d.get('family2_scope')}. "
             "Kết luận chính lấy từ phần template và phải đứng được trên phần ngân hàng câu; với loại lỗi mà "
             "ngân hàng dùng câu template tại vị trí lỗi, phần LLM là phép kiểm thứ hai. GREEN trên phần LLM "
             "chỉ mô tả (FAM-EXC-GREEN).\n\n",
             "## Tóm tắt giả thuyết\n\n| Giả thuyết | Nội dung | Kết quả |\n|---|---|---|\n"]
    parts += [f"| {k} | {HYP[k]} | {v[k]} |\n" for k in HYP]
    try:
        t3_table()
    except Exception as e:  # T3 is descriptive; a missing models.yaml key must not stop RESULTS.md
        print(f"[results] T3 not written: {e}")
    for title, name in [("T2 — ECGErr (E1)", "E1_T2"), ("T3 — danh sách metric", "T3_metrics"),
                        ("E1 — kiểm tra thủ công", "E1_manual"),
                        ("T4 — D_p và FAR tổng (E2, mô tả)", "E2_overall_heldout"),
                        ("T4 — phát hiện / đáng tin theo loại lỗi (E2)", "E2_detection_heldout"),
                        ("T4 — theo nhóm lỗi (E2)", "E2_groups_heldout"), ("E3 — τb", "E3_tau_heldout"),
                        ("E3 — τb theo cách hiện thực hóa", "E3_tau_by_realization_heldout"),
                        ("E3 — vi phạm đơn điệu", "E3_monotonicity_heldout"), ("E4 — chênh lệch ngưỡng PTB-XL vs MIMIC", "E4_ptbxl_vs_mimic"),
                        ("E4 — phạt L0 (PTB-XL)", "E4_ecgerr_l0"), ("E4 — QTc theo giới (phụ)", "E4_ecgerr_qtc_sex"),
                        ("E5 — backbone", "E5_backbones"), ("E5 — độ ổn định", "E5_stability"),
                        ("E5 — số đo vs chẩn đoán", "E5_by_type_group"), ("E5 — theo cỡ mô hình", "E5_size_ladder"),
                        ("E5 — so sánh nén / y khoa", "E5_comparisons"), ("E5 — H5", "E5_H5"),
                        ("T5 — ECGJudge (E6)", "E6_T5"), ("E6 — H6/H7b", "E6_hypotheses"), ("E6 — so với đối chứng (loại lỗi held-out)", "E6_vs_baselines"),
                        ("E6 — họ 2 theo ô", "E6_family2_cells"), ("E6 — H7", "E6_H7"),
                        ("E6 — H7a/H7b bỏ 5 loại Struct-Rule gần trần (độ nhạy)", "E6_H7_sensitivity"),
                        ("E6 — H7a theo loại lỗi (mô tả)", "E6_H7a_by_type"),
                        ("E6 — chi phí", "E6_cost"), ("T6 — recitation (E7)", "E7_T6"),
                        ("T6 — theo superclass (E7)", "E7_T6_by_superclass"), ("E8 — ngôn ngữ tham chiếu", "E8"),
                        ("T7 — lỗi thật (E9)", "E9_T7"), ("E9 — tỷ lệ lỗi theo mô hình (Wilson)", "E9_error_rates"),
                        ("E9 — thứ hạng mô hình theo rubric × backbone", "E9_model_rankings_by_backbone"),
                        ("E9 — cặp đổi thứ hạng khi đổi backbone", "E9_backbone_swaps"), ("E9 — tóm tắt", "E9_summary")]:
        parts.append(f"\n## {title}\n\n")
        parts.append(_md(_t(name)))
        if name == "E6_T5":  # METR-12 (RULES.md quyết định 7): one text, kept in e6
            from .e6 import ABLATION_NOTE

            parts.append(f"\n_{ABLATION_NOTE}_\n")
    parts.append("\n## Hình\n\nF1 (sơ đồ quy trình và ECGJudge) vẽ tay.\n\n" + "".join(f"- `figures/{n}.png`\n" for n in
                 ["F2_heatmap", "F3_detection_by_delta", "F4_drop_by_severity", "F5_judges", "F6_recitation",
                  "S1_retention", "S3_threshold_gap", "S4_severity"]))
    parts.append("\n_Metric có hậu tố \"(bản tái tạo ...)\" là bản tái tạo (đề cương L578): chạy lại với backbone mở "
                 "hoặc tự huấn luyện, không phải kết quả của tác giả gốc._\n")
    txt = "".join(parts)
    (REPO_ROOT / "RESULTS.md").write_text(txt, encoding="utf-8")
    return txt
