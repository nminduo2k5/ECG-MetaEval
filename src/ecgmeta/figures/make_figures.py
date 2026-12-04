"""Figures F1-F6 (static, for the paper) from outputs/tables/*.csv.

Palette: the validated reference palette (dataviz skill, light mode). Categorical slots in fixed order
blue, orange, aqua, yellow; at most 3 colour series on any all-pairs form (dot plots), 4 only with a
second encoding (marker shape). Diverging blue <-> red with a grey midpoint at D_p = 0.5 (chance).
Thin marks, hairline solid grid, legend for >= 2 series, every number also in the CSV table next to it.

F1  ECGErr retention by error type x realization (E1)
F2  heatmap D_p, error type x metric (E2); hatched cell = CI lower bound <= 0.5
F3  threshold gap D_p(L2) - D_p(L1) per metric, PTB-XL and MIMIC panels (E4)
F4  severity: Kendall tau-b per metric + monotonicity violation (E3)
F5  ECGJudge vs baselines and ablations (E6) + rubric x backbone (E5)
F6  recitation win rate per metric x control, one panel per model (E7)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import PATHS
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


def f1_retention() -> None:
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
    ax.set_title("F1. ECGErr: tỷ lệ giữ lại theo loại lỗi × cách hiện thực hóa", loc="left")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower left", ncol=len(reals) + 1, bbox_to_anchor=(0, -0.28))
    _save(fig, "F1_retention")
    plt.close(fig)


def f2_heatmap(split: str = "heldout") -> None:
    t = _read(f"E2_cells_{split}")
    if t is None:
        return
    plt = _plt()
    from matplotlib.colors import LinearSegmentedColormap

    t = t[t["realization"] == "all"]
    mat = t.pivot(index="error_type", columns="metric", values="dp")
    low = t.pivot(index="error_type", columns="metric", values="lo_le_0.5").reindex_like(mat)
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
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color="white" if dark else INK)
    ax.set_xticks(range(mat.shape[1]))
    ax.set_xticklabels(mat.columns, rotation=60, ha="right")
    ax.set_yticks(range(mat.shape[0]))
    ax.set_yticklabels(mat.index)
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label("D_p (0,5 = ngẫu nhiên)")
    cb.outline.set_visible(False)
    ax.set_title("F2. D_p theo loại lỗi × metric (ECG held-out); ô gạch chéo: cận dưới CI ≤ 0,5", loc="left")
    _save(fig, "F2_heatmap")
    plt.close(fig)


def f3_threshold_gap() -> None:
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
    fig.suptitle("F3. Chênh lệch ngưỡng của lỗi số đo (E4)", x=0.02, ha="left", fontweight="bold", color=INK)
    fig.tight_layout()
    _save(fig, "F3_threshold_gap")
    plt.close(fig)


def f4_severity(split: str = "heldout") -> None:
    tau, mono = _read(f"E3_tau_{split}"), _read(f"E3_monotonicity_{split}")
    if tau is None:
        return
    plt = _plt()
    n = 2 if mono is not None and len(mono) else 1
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 0.3 * len(tau) + 1.5), squeeze=False)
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
    fig.suptitle("F4. Độ nhạy với mức nghiêm trọng (E3)", x=0.02, ha="left", fontweight="bold", color=INK)
    fig.tight_layout()
    _save(fig, "F4_severity")
    plt.close(fig)


def f5_judges() -> None:
    t5, e5 = _read("E6_T5"), _read("E5_backbones")
    if t5 is None and e5 is None:
        return
    plt = _plt()
    n = int(t5 is not None) + int(e5 is not None and len(e5) > 0)
    fig, axes = plt.subplots(1, n, figsize=(4.6 * n, 4.2), squeeze=False)
    k = 0
    if t5 is not None:
        d = t5.sort_values("dp")
        _forest(axes[0][k], d["metric"].tolist(), d["dp"], d["lo"], d["hi"], ref=0.5)
        axes[0][k].set_xlabel("D_p (5.000 bộ ba held-out)")
        axes[0][k].set_title("ECGJudge, đối chứng, ablation (E6)", loc="left")
        k += 1
    if e5 is not None and len(e5):
        d = e5[e5["run"] == 0]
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
        ax.set_title("Rubric × backbone (E5)", loc="left")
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
    """Draw every figure whose tables exist. Returns {figure function: error} for the ones that failed."""
    failed: dict[str, str] = {}
    for f in (f1_retention, f2_heatmap, f3_threshold_gap, f4_severity, f5_judges, f6_recitation):
        try:
            f()
        except Exception as e:  # keep going; report which figure failed
            failed[f.__name__] = f"{type(e).__name__}: {e}"
            print(f"[figures] {f.__name__} failed: {e}")
    return failed
