"""Render a 12-lead ECG image from the signal (standard 3x4 layout + lead II rhythm strip, 25 mm/s,
10 mm/mV, red grid). PREFER each model's own plotting script (mục 3, Kiểm tra 3) so the image matches its
training distribution; use this only when a model has none, and record which one was used."""
from __future__ import annotations

from pathlib import Path

import numpy as np

LEAD_ORDER = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]
LAYOUT = [["I", "AVR", "V1", "V4"], ["II", "AVL", "V2", "V5"], ["III", "AVF", "V3", "V6"]]


def _lead_index(sig_names: list[str]) -> dict[str, int]:
    return {n.upper(): i for i, n in enumerate(sig_names)}


def plot_12lead(signal: np.ndarray, fs: int, sig_names: list[str], out_path: Path, dpi: int = 100,
                title: str | None = None) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    idx = _lead_index(sig_names)
    seg = int(2.5 * fs)
    n = signal.shape[0]
    width_s, rows = 10.0, 4
    fig_w, fig_h = width_s * 25 / 25.4 * 1.0, rows * 3.0 * 10 / 25.4 * 1.2
    fig, ax = plt.subplots(figsize=(fig_w * 1.1, fig_h * 1.1), dpi=dpi)
    # grid: 1 mm = 0.04 s horizontally, 0.1 mV vertically
    ax.set_xlim(0, width_s)
    ax.set_ylim(-rows * 3.0 + 1.5, 1.5)
    for x in np.arange(0, width_s + 1e-9, 0.04):
        ax.axvline(x, color="#f4c2c2", lw=0.3 if round(x / 0.04) % 5 else 0.7, zorder=0)
    for y in np.arange(-rows * 3.0 + 1.5, 1.5 + 1e-9, 0.1):
        ax.axhline(y, color="#f4c2c2", lw=0.3 if round(y / 0.1) % 5 else 0.7, zorder=0)
    t_seg = np.arange(seg) / fs
    for r, row in enumerate(LAYOUT):
        off = -r * 3.0
        for c, lead in enumerate(row):
            i = idx.get(lead)
            if i is None:
                continue
            a, b = c * seg, min((c + 1) * seg, n)
            ax.plot(c * 2.5 + t_seg[: b - a], signal[a:b, i] + off, color="black", lw=0.6)
            ax.text(c * 2.5 + 0.05, off + 0.8, lead.replace("AV", "aV"), fontsize=8)
    i2 = idx.get("II")
    if i2 is not None:
        m = min(n, int(width_s * fs))
        ax.plot(np.arange(m) / fs, signal[:m, i2] - 3 * 3.0, color="black", lw=0.6)
        ax.text(0.05, -3 * 3.0 + 0.8, "II", fontsize=8)
    ax.set_axis_off()
    if title:
        ax.set_title(title, fontsize=8)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    return out_path
