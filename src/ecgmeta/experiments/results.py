"""Write RESULTS.md (mục 13, gói gửi thầy 20/12) from the tables in outputs/tables/.

The hypotheses H1-H9 are summarised as "ủng hộ / không ủng hộ / chưa đủ dữ liệu" with the number that
decides each. Wording of each hypothesis must be checked against the đề cương (TODO before 19/12)."""
from __future__ import annotations

import datetime as dt

import pandas as pd

from ..config import REPO_ROOT, thresholds
from ..io_utils import git_commit, read_table

HYP = {
    "H1": "Metric chữ (BLEU/ROUGE) gần mức ngẫu nhiên (D_p ≈ 0,5) trên lỗi đổi bệnh",
    "H2": "Mức tụt điểm tăng theo mức nghiêm trọng (τb > 0)",
    "H3": "Kết luận đứng được trên ngân hàng câu thật / LLM viết lại / tham chiếu tiếng Đức",
    "H4": "Metric phân biệt L2 với L1 (chênh lệch ngưỡng > 0), cùng hướng trên PTB-XL và MIMIC",
    "H5": "Thứ hạng 3 mô hình đổi theo metric / backbone",
    "H6": "ECGJudge hơn mỗi đối chứng ít nhất 0,05 D_p (Holm, họ 2)",
    "H7a": "ECGJudge tương đương Struct-Rule trên phần template (TOST ±0,02)",
    "H7b": "ECGJudge hơn Struct-Rule trên phần ngân hàng câu / LLM",
    "H8": "Thứ hạng metric theo |τ thật| và theo D_p trên ECGErr tương quan (Kendall ≥ 0,6)",
    "H9": "Metric cho điểm báo cáo từ ECG thật cao hơn đối chứng (W > 0,5) — audit recitation",
}


def _t(name: str) -> pd.DataFrame | None:
    return read_table(name)


def _md(df: pd.DataFrame | None, n: int = 40) -> str:
    if df is None or df.empty:
        return "_(chưa có)_\n"
    try:
        return df.head(n).to_markdown(index=False, floatfmt=".3f") + "\n"
    except ImportError:
        return "```\n" + df.head(n).to_string(index=False) + "\n```\n"


def verdicts() -> dict[str, str]:
    v = {k: "chưa đủ dữ liệu" for k in HYP}
    cells = _t("E2_cells_heldout")
    if cells is not None:
        sub = cells[(cells["realization"] == "all") & cells["metric"].isin(["bleu4", "rougeL"]) &
                    cells["error_type"].isin(["rhythm_sub", "mi_location", "bbb_swap", "avb_grade"])]
        if len(sub):
            ok = bool((sub["lo"] <= 0.5).mean() >= 0.5)
            v["H1"] = f"{'ủng hộ' if ok else 'không ủng hộ'} (D_p trung bình {sub['dp'].mean():.3f})"
    tau = _t("E3_tau_heldout")
    if tau is not None and len(tau):
        v["H2"] = f"{(tau['tau_b'] > 0).sum()}/{len(tau)} metric có τb > 0"
    gap = _t("E4_ptbxl_vs_mimic")
    if gap is not None and len(gap):
        v["H4"] = f"{int(((gap['gap_ptbxl'] > 0) & gap['same_sign']).sum())}/{len(gap)} metric có chênh lệch > 0 và cùng hướng"
    s9 = _t("E9_summary")
    if s9 is not None and len(s9):
        r = s9.iloc[0]
        v["H8"] = f"Kendall giữa hai thứ hạng = {r.get('H8_kendall_rank_tau', float('nan')):.3f} -> {'ủng hộ' if r.get('H8_supported') else 'không ủng hộ'}"
        v["H5"] = f"{'ủng hộ' if r.get('H5_supported') else 'không ủng hộ'}: {r.get('H5_model_pairs_that_swap')}"
    cmp_ = _t("E6_vs_baselines")
    if cmp_ is not None and len(cmp_):
        v["H6"] = "; ".join(f"{r.baseline}: Δ={r.diff:.3f}, p_Holm={r.p_H6_holm:.3f} ({'ủng hộ' if r.H6_supported else 'không'})"
                            for r in cmp_.itertuples(index=False))
    h7 = _t("E6_H7")
    if h7 is not None and len(h7):
        a = h7[h7["test"].str.startswith("H7a")]
        if len(a) and "tost_equivalent" in a:
            v["H7a"] = f"{'tương đương' if bool(a.iloc[0]['tost_equivalent']) else 'không tương đương'} (CI90 [{a.iloc[0]['tost_lo']:.3f}, {a.iloc[0]['tost_hi']:.3f}])"
        b = h7[h7["test"].str.startswith("H7b")]
        if len(b):
            v["H7b"] = "; ".join(f"{r.test}: Δ={r.diff:.3f}, p={r.p_one_sided:.3f}" for r in b.itertuples(index=False))
    t6 = _t("E7_T6")
    if t6 is not None and len(t6):
        v["H9"] = f"{int((t6['lo'] > 0.5).sum())}/{len(t6)} ô (metric × mô hình × đối chứng) có cận dưới CI của W > 0,5"
    e8 = _t("E8")
    if e8 is not None and len(e8):
        v["H3"] = f"E8: {int((e8['hi'] < 0).sum())}/{len(e8)} metric tụt điểm khi tham chiếu là tiếng Đức (CI < 0)"
    return v


def write() -> str:
    d = thresholds()["decision"]
    v = verdicts()
    parts = [f"# RESULTS — ECG-MetaEval\n\nSinh tự động bởi `python scripts/12_analyze.py --results` lúc "
             f"{dt.datetime.now():%Y-%m-%d %H:%M}, commit `{git_commit()}`.\n\n",
             f"Quy tắc quyết định (RULES.md): D_p ≥ {d['dp_min']} và FAR ≤ {d['far_max']} (báo cáo thêm 0,7 và 0,9); "
             f"H6 ≥ {d['h6_margin']}; TOST ±{d['h7a_equivalence_margin']} (CI 90%); bootstrap {d['bootstrap_n']} lần theo ECG.\n\n",
             "## Tóm tắt giả thuyết\n\n| Giả thuyết | Nội dung | Kết quả |\n|---|---|---|\n"]
    parts += [f"| {k} | {HYP[k]} | {v[k]} |\n" for k in HYP]
    for title, name in [("T2 — ECGErr (E1)", "E1_T2"), ("E1 — kiểm tra thủ công", "E1_manual"),
                        ("T4 — D_p và FAR tổng (E2)", "E2_overall_heldout"), ("E3 — τb", "E3_tau_heldout"),
                        ("E3 — vi phạm đơn điệu", "E3_monotonicity_heldout"), ("E4 — chênh lệch ngưỡng PTB-XL vs MIMIC", "E4_ptbxl_vs_mimic"),
                        ("E4 — phạt L0 (PTB-XL)", "E4_ecgerr_l0"), ("E5 — backbone", "E5_backbones"), ("E5 — độ ổn định", "E5_stability"),
                        ("T5 — ECGJudge (E6)", "E6_T5"), ("E6 — so với đối chứng", "E6_vs_baselines"), ("E6 — H7", "E6_H7"),
                        ("E6 — chi phí", "E6_cost"), ("T6 — recitation (E7)", "E7_T6"), ("E8 — ngôn ngữ tham chiếu", "E8"),
                        ("T7 — lỗi thật (E9)", "E9_T7"), ("E9 — tóm tắt", "E9_summary")]:
        parts.append(f"\n## {title}\n\n")
        parts.append(_md(_t(name)))
    parts.append("\n## Hình\n\n" + "".join(f"- `figures/{n}.png`\n" for n in
                 ["F1_retention", "F2_heatmap", "F3_threshold_gap", "F4_severity", "F5_judges", "F6_recitation"]))
    parts.append("\n_Metric có hậu tố \"(bản tái tạo)\" là bản tái tạo, không phải mã/trọng số gốc._\n")
    txt = "".join(parts)
    (REPO_ROOT / "RESULTS.md").write_text(txt, encoding="utf-8")
    return txt
