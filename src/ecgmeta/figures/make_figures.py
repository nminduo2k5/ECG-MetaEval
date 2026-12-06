"""Figures F2-F6 and supplementary S1, S3, S4 (static, for the paper) from outputs/tables/*.csv.

Palette: the validated reference palette (dataviz skill, light mode). Categorical slots in fixed order
blue, orange, aqua, yellow; at most 3 colour series on any all-pairs form (dot plots), 4 only with a
second encoding (marker shape). Diverging blue <-> red with a grey midpoint at D_p = 0.5 (chance).
Thin marks, hairline solid grid, legend for >= 2 series, every number also in the CSV table next to it.

Figure list of đề cương TABLE 22:
F1  pipeline overview and ECGJudge architecture: a diagram drawn by hand (not generated here)
F2  heatmap D_p, error type x metric (E2); hatched cell = CI lower bound <= 0.5
F3  detection rate of measurement errors by deviation, L0 / L1 / L2 as separate series, one panel per metric (E4)
F4  mean score drop per severity level, one panel per metric, Kendall tau-b [95% CI] as annotation (E3)
F5  ECGJudge vs baselines and ablations with calls per report (E6) + rubric x backbone (E5)
F6  recitation win rate per metric x control, one panel per model (E7)
Supplementary:
S1  ECGErr retention by error type x realization (E1)
S3  threshold gap D_p(L2) - D_p(L1) per metric, PTB-XL and MIMIC panels (E4)
S4  severity: Kendall tau-b per metric + monotonicity violation (E3)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import PATHS, thresholds
from ..io_utils import read_table

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
MARKERS = ["o", "s", "D", "^"]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
DIV_NEG = ["#8f1f20", "#ec4647", "#f6b3b3"]          # red arm (low D_p)
DIV_MID = "#efefef"
DIV_POS = ["#cce3fd", "#257de0", "#0e3d7e"]          # blue arm (high D_p)


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "sans-serif", "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
        "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "grid.linestyle": "-", "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlecolor": INK, "savefig.dpi": 200,
    })
    return plt


def _read(name: str) -> pd.DataFrame | None:
    return read_table(name)


def _save(fig, name: str) -> None:
    PATHS.figures_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(PATHS.figures_dir / f"{name}.{ext}", bbox_inches="tight")


def _forest(ax, labels, point, lo, hi, color=SERIES[0], ref: float | None = None, marker="o", offset=0.0, label=None):
    y = np.arange(len(labels)) + offset
    ax.hlines(y, lo, hi, color=color, lw=1.5)
    ax.plot(point, y, marker, color=color, ms=6, mec="white", mew=1.0, label=label, lw=0)
    if ref is not None:
        ax.axvline(ref, color=AXIS, lw=1.0)
    ax.set_yticks(np.arange(len(labels)))
    ax.set_yticklabels(labels)
    ax.grid(axis="y", visible=False)


def _base(metric: str) -> str:
    return str(metric).split(" (", 1)[0].split("@")[0]


def _grid(plt, n: int, ncols: int = 4, w: float = 2.6, h: float = 2.1):
    ncols = max(1, min(ncols, n))
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(w * ncols, h * nrows + 0.8), squeeze=False)
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    return fig, axes


def s1_retention() -> None:
    t = _read("E1_T2_long")
    if t is None:
        return
    plt = _plt()
    types = sorted(t["error_type"].unique())
    reals = [r for r in ("template", "bank", "llm") if r in set(t["realization"])]
    fig, ax = plt.subplots(figsize=(6.4, 0.32 * len(types) + 1.2))
    for i, real in enumerate(reals):
        sub = t[t["realization"] == real].set_index("error_type").reindex(types)
        y = np.arange(len(types)) + (i - (len(reals) - 1) / 2) * 0.22
        ax.plot(sub["retention"], y, MARKERS[i], color=SERIES[i], ms=6, mec="white", mew=1.0, label=real, lw=0)
    ax.axvline(0.8, color=INK2, lw=1.0, label="ngưỡng 80%")   # in the legend: a text label hits the title
    ax.set_yticks(np.arange(len(types)))
    ax.set_yticklabels(types)
    ax.set_xlim(0, 1.02)
    ax.set_xlabel("Tỷ lệ giữ lại sau bộ kiểm tra A")
    ax.set_title("S1. ECGErr: tỷ lệ giữ lại theo loại lỗi × cách hiện thực hóa", loc="left")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower left", ncol=len(reals) + 1, bbox_to_anchor=(0, -0.28))
    _save(fig, "S1_retention")
    plt.close(fig)


def second_check_cells(cells: pd.DataFrame, detection: pd.DataFrame | None = None) -> pd.DataFrame:
    """E2 cells of the part that checks each template cell: column second_check of E2_detection when it is there,
    else e2.second_check_part (bank for real bank text, llm for the bank-at-site types; GREEN's LLM part never)."""
    from ..experiments.e2 import second_check_part

    key = "metric_id" if "metric_id" in cells.columns else "metric"
    if detection is not None and {"second_check", "error_type", key} <= set(detection.columns):
        part = detection.drop_duplicates([key, "error_type"]).set_index([key, "error_type"])["second_check"]
        want = [part.get((m, et), "") for m, et in zip(cells[key], cells["error_type"])]
    else:
        want = [second_check_part(et, _base(m)) or "" for m, et in zip(cells[key], cells["error_type"])]
    return cells[cells["realization"].astype(str).to_numpy(dtype=object) == np.array(want, dtype=object)]


def f2_heatmap(split: str = "heldout") -> None:
    t = _read(f"E2_cells_{split}")
    if t is None:
        return
    plt = _plt()
    from matplotlib.colors import LinearSegmentedColormap

    # main result = template, checked on a second part (đề cương L327-329): the real bank part, or the LLM part for
    # the types whose bank part is template text at the error site (quyết định 24; E2_detection.second_check).
    # 'all' only when no template rows.
    main = "template" if (t["realization"] == "template").any() else "all"
    t_all = t
    t = t[t["realization"] == main]
    mat = t.pivot(index="error_type", columns="metric", values="dp")
    low = t.pivot(index="error_type", columns="metric", values="lo_le_0.5").reindex_like(mat)
    # dagger: the second check reaches the other detection conclusion (lower CI bound <= 0.5 or not)
    sc = second_check_cells(t_all, _read(f"E2_detection_{split}")) if main == "template" else t_all.iloc[0:0]
    bank_low = (sc.pivot(index="error_type", columns="metric", values="lo_le_0.5").reindex_like(mat)
                if len(sc) else None)
    llm_types = set(sc.loc[sc["realization"] == "llm", "error_type"]) if len(sc) else set()
    cmap = LinearSegmentedColormap.from_list("div", DIV_NEG + [DIV_MID] + DIV_POS)
    fig, ax = plt.subplots(figsize=(0.55 * mat.shape[1] + 2.5, 0.38 * mat.shape[0] + 1.6))
    im = ax.imshow(mat.to_numpy(float), cmap=cmap, vmin=0.0, vmax=1.0, aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat.iat[i, j]
            if np.isnan(v):
                continue
            if bool(low.iat[i, j]):
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, hatch="////", edgecolor="#9c9c9c", lw=0))
            dark = v > 0.85 or v < 0.15
            bl = bank_low.iat[i, j] if bank_low is not None else None
            mark = "†" if bl is not None and not pd.isna(bl) and bool(bl) != bool(low.iat[i, j]) else ""
            ax.text(j, i, f"{v:.2f}{mark}", ha="center", va="center", fontsize=7, color="white" if dark else INK)
    ax.set_xticks(range(mat.shape[1]))
    ax.set_xticklabels(mat.columns, rotation=60, ha="right")
    ax.set_yticks(range(mat.shape[0]))
    ax.set_yticklabels([f"{et} *" if et in llm_types else et for et in mat.index])
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label("D_p (0,5 = ngẫu nhiên)")
    cb.outline.set_visible(False)
    part = "phần template" if main == "template" else "gộp 3 cách hiện thực hóa"
    note = ("; †: phép kiểm thứ hai cho kết luận khác (ngân hàng thật; * = phần LLM, vì ngân hàng dùng câu "
            "template tại vị trí lỗi)") if bank_low is not None else ""
    ax.set_title(f"F2. D_p theo loại lỗi × metric, {part} (ECG held-out); ô gạch chéo: cận dưới CI ≤ 0,5{note}",
                 loc="left")
    _save(fig, "F2_heatmap")
    plt.close(fig)


LEVELS = ["L0", "L1", "L2"]


def detection_by_tolerance(bd: pd.DataFrame) -> pd.DataFrame:
    """E4 by-delta rows -> metric, level, x = |Δ| / L0 tolerance of the field, detection (n-weighted over fields)."""
    tol = thresholds()["tolerances"]
    d = bd.dropna(subset=["detection", "abs_delta"]).copy()
    d = d[d["n"] > 0]
    d["x"] = (d["abs_delta"] / d["field"].map(tol).astype(float)).round(2)
    d["wd"] = d["detection"] * d["n"]
    g = d.groupby(["metric", "level", "x"], as_index=False)[["wd", "n"]].sum()
    g["detection"] = g["wd"] / g["n"]
    return g.drop(columns="wd")


def f3_detection_by_delta() -> None:
    bd = _read("E4_ecgerr_by_delta")
    if bd is None:
        return
    plt = _plt()
    g = detection_by_tolerance(bd)
    metrics = sorted(g["metric"].unique())
    fig, axes = _grid(plt, len(metrics))
    for ax, m in zip(axes.flat, metrics):
        for i, lev in enumerate(LEVELS):
            s = g[(g["metric"] == m) & (g["level"] == lev)].sort_values("x")
            if len(s):
                ax.plot(s["x"], s["detection"], marker=MARKERS[i], color=SERIES[i], ms=4, lw=1.2, mec="white",
                        mew=0.6, label=lev)
        ax.axhline(0.5, color=AXIS, lw=1.0)
        ax.axvline(1.0, color=INK2, lw=0.8, ls=":")
        ax.set_ylim(0, 1.02)
        ax.set_title(m, loc="left", fontsize=8)
        ax.set_xlabel("|Δ| / dung sai L0", fontsize=7)
    axes.flat[0].set_ylabel("Tỷ lệ phát hiện")
    axes.flat[0].legend(loc="lower right", fontsize=7)
    fig.suptitle("F3. Tỷ lệ phát hiện lỗi số đo theo độ lệch, tách L0 / L1 / L2 (E4, PTB-XL held-out)",
                 x=0.02, ha="left", fontweight="bold", color=INK)
    fig.tight_layout()
    _save(fig, "F3_detection_by_delta")
    plt.close(fig)


def s3_threshold_gap() -> None:
    a, b = _read("E4_ecgerr_gap"), _read("E4_mimic_gap")
    if a is None:
        return
    plt = _plt()
    panels = [("PTB-XL", a)] + ([("MIMIC-IV-ECG", b)] if b is not None and len(b) else [])
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 4.0), sharey=True, squeeze=False)
    order = None
    for ax, (name, d) in zip(axes[0], panels):
        d = d[d["field"] == "all"].set_index("metric")
        order = order or sorted(d.index, key=lambda m: d.at[m, "gap"] if m in d.index else 0)
        d = d.reindex(order)
        _forest(ax, order, d["gap"], d["lo"], d["hi"], ref=0.0)
        ax.set_title(name, loc="left")
        ax.set_xlabel("D_p(L2) − D_p(L1), cùng Δ")
    fig.suptitle("S3. Chênh lệch ngưỡng của lỗi số đo (E4)", x=0.02, ha="left", fontweight="bold", color=INK)
    fig.tight_layout()
    _save(fig, "S3_threshold_gap")
    plt.close(fig)


SEVERITIES = ["minor", "significant", "critical"]


def f4_drop_by_severity(split: str = "heldout") -> None:
    drops, tau = _read(f"E3_drops_{split}"), _read(f"E3_tau_{split}")
    if drops is None:
        return
    plt = _plt()
    if "realization" in drops.columns and tau is not None and "realization" in tau.columns:
        tau = tau[tau["realization"] == "all"]
    agg = (drops.groupby(["metric", "severity"])["drop"].agg(["mean", "std", "count"]).reset_index())
    agg["se"] = agg["std"] / np.sqrt(agg["count"].clip(lower=1))
    metrics = sorted(agg["metric"].unique())
    fig, axes = _grid(plt, len(metrics))
    tt = tau.set_index("metric") if tau is not None else None
    for ax, m in zip(axes.flat, metrics):
        s = agg[agg["metric"] == m].set_index("severity").reindex(SEVERITIES)
        x = np.arange(len(SEVERITIES))
        ax.errorbar(x, s["mean"], yerr=1.96 * s["se"], fmt="o", color=SERIES[0], ms=5, mec="white", mew=0.8,
                    elinewidth=1.2, capsize=0)
        ax.plot(x, s["mean"], color=SERIES[0], lw=1.0)
        ax.axhline(0, color=AXIS, lw=1.0)
        ax.set_xticks(x)
        ax.set_xticklabels(["nhẹ", "đáng kể", "nguy hiểm"], fontsize=7)
        ax.grid(axis="x", visible=False)
        ax.set_title(m, loc="left", fontsize=8)
        if tt is not None and m in tt.index:
            r = tt.loc[m]
            ci = f" [{r['lo']:.2f}, {r['hi']:.2f}]" if "lo" in tt.columns and pd.notna(r.get("lo")) else ""
            ax.text(0.02, 0.96, f"τb = {r['tau_b']:.2f}{ci}", transform=ax.transAxes, va="top", fontsize=7, color=INK2)
    axes.flat[0].set_ylabel("Mức tụt điểm TB (C+ − C−)")
    fig.suptitle("F4. Mức tụt điểm theo mức nghiêm trọng (E3, ECG held-out; thanh = CI 95% xấp xỉ)",
                 x=0.02, ha="left", fontweight="bold", color=INK)
    fig.tight_layout()
    _save(fig, "F4_drop_by_severity")
    plt.close(fig)


def s4_severity(split: str = "heldout") -> None:
    tau, mono = _read(f"E3_tau_{split}"), _read(f"E3_monotonicity_{split}")
    if tau is None:
        return
    plt = _plt()
    n = 2 if mono is not None and len(mono) else 1
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 0.3 * len(tau) + 1.5), squeeze=False)
    if "realization" in tau.columns:
        tau = tau[tau["realization"] == "all"]
    tau = tau.sort_values("tau_b")
    ax = axes[0][0]
    ax.barh(tau["metric"], tau["tau_b"], color=SERIES[0], height=0.6)
    ax.axvline(0, color=AXIS, lw=1.0)
    ax.set_xlabel("Kendall τb (mức tụt điểm ~ mức nghiêm trọng)")
    ax.set_title("τb", loc="left")
    ax.grid(axis="y", visible=False)
    if n == 2:
        m = mono.set_index("metric").reindex(tau["metric"])
        ax2 = axes[0][1]
        ax2.barh(m.index, m["violation_strict"], color=SERIES[0], height=0.6)
        ax2.set_xlim(0, 1)
        ax2.set_xlabel("Tỷ lệ bộ 1/2/3 lỗi mà điểm không giảm dần")
        ax2.set_title("Vi phạm đơn điệu", loc="left")
        ax2.set_yticklabels([])
        ax2.grid(axis="y", visible=False)
    fig.suptitle("S4. Độ nhạy với mức nghiêm trọng (E3)", x=0.02, ha="left", fontweight="bold", color=INK)
    fig.tight_layout()
    _save(fig, "S4_severity")
    plt.close(fig)


def f5_judges() -> None:
    t5, e5, cost = _read("E6_T5"), _read("E5_backbones"), _read("E6_cost")
    if t5 is None and e5 is None:
        return
    calls = ({_base(m): c for m, c in zip(cost["metric"], cost["calls_per_report"])}
             if cost is not None and "calls_per_report" in cost.columns else {})
    plt = _plt()
    n = int(t5 is not None) + int(e5 is not None and len(e5) > 0)
    fig, axes = plt.subplots(1, n, figsize=(4.6 * n, 4.2), squeeze=False)
    k = 0
    if t5 is not None:
        d = t5.sort_values("dp")
        labels = [f"{m} ({calls[_base(m)]:.1f} lần gọi/báo cáo)" if pd.notna(calls.get(_base(m), np.nan)) else m
                  for m in d["metric"]]
        _forest(axes[0][k], labels, d["dp"], d["lo"], d["hi"], ref=0.5)
        axes[0][k].set_xlabel("D_p (5.000 bộ ba held-out)")
        axes[0][k].set_title("ECGJudge, đối chứng, ablation (E6); số lần gọi từ E6_cost", loc="left")
        k += 1
    if e5 is not None and len(e5):
        d = e5[e5["run"] == 0]
        if "basis" in d.columns:            # backbones compared on the triples every backbone scored
            d = d[d["basis"] == "common"] if (d["basis"] == "common").any() else d[d["basis"] == "eval5000"]
        rubrics = sorted(d["rubric"].unique())
        bbs = list(dict.fromkeys(d["backbone"]))[:4]
        ax = axes[0][k]
        for i, bb in enumerate(bbs):
            s = d[d["backbone"] == bb].set_index("rubric").reindex(rubrics)
            y = np.arange(len(rubrics)) + (i - (len(bbs) - 1) / 2) * 0.18
            ax.hlines(y, s["lo"], s["hi"], color=SERIES[i], lw=1.2)
            ax.plot(s["dp"], y, MARKERS[i], color=SERIES[i], ms=5.5, mec="white", mew=0.8, lw=0, label=bb)
        ax.axvline(0.5, color=AXIS, lw=1.0)
        ax.set_yticks(np.arange(len(rubrics)))
        ax.set_yticklabels(rubrics)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("D_p")
        ax.set_title("Rubric × backbone (E5, bộ ba chung)", loc="left")
        ax.legend(loc="lower left", bbox_to_anchor=(0, -0.32), ncol=2)
    fig.suptitle("F5. LLM-judge và ECGJudge", x=0.02, ha="left", fontweight="bold", color=INK)
    fig.tight_layout()
    _save(fig, "F5_judges")
    plt.close(fig)


def f6_recitation() -> None:
    t = _read("E7_T6")
    if t is None:
        return
    plt = _plt()
    models_ = sorted(t["model"].unique())
    controls = ["zeroed", "swap", "fixed_template"]
    metrics = sorted(t["metric"].unique())
    fig, axes = plt.subplots(1, len(models_), figsize=(3.6 * len(models_), 0.3 * len(metrics) + 1.8), sharey=True, squeeze=False)
    for ax, model in zip(axes[0], models_):
        for i, c in enumerate(controls):
            s = t[(t["model"] == model) & (t["control"] == c)].set_index("metric").reindex(metrics)
            y = np.arange(len(metrics)) + (i - 1) * 0.22
            ax.hlines(y, s["lo"], s["hi"], color=SERIES[i], lw=1.2)
            ax.plot(s["W"], y, MARKERS[i], color=SERIES[i], ms=5.5, mec="white", mew=0.8, lw=0, label=c)
        ax.axvline(0.5, color=AXIS, lw=1.0)
        ax.set_xlim(0, 1)
        ax.set_yticks(np.arange(len(metrics)))
        ax.set_yticklabels(metrics)
        ax.grid(axis="y", visible=False)
        ax.set_title(model, loc="left")
        ax.set_xlabel("Win rate W (ECG thật > đối chứng)")
    axes[0][0].legend(loc="lower left", bbox_to_anchor=(0, -0.3), ncol=3)
    fig.suptitle("F6. Audit recitation (E7)", x=0.02, ha="left", fontweight="bold", color=INK)
    fig.tight_layout()
    _save(fig, "F6_recitation")
    plt.close(fig)


def make_all() -> dict[str, str]:
    """Draw every figure whose tables exist (F1 is drawn by hand). Returns {figure function: error} for the ones
    that failed."""
    failed: dict[str, str] = {}
    for f in (f2_heatmap, f3_detection_by_delta, f4_drop_by_severity, f5_judges, f6_recitation,
              s1_retention, s3_threshold_gap, s4_severity):
        try:
            f()
        except Exception as e:  # keep going; report which figure failed
            failed[f.__name__] = f"{type(e).__name__}: {e}"
            print(f"[figures] {f.__name__} failed: {e}")
    return failed
