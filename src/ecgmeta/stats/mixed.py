"""Mixed logistic model (robustness analysis, mục 10):
    detected ~ metric + error_type + realization + (1 | ecg_id)      [E4: + scale(delta) + crosses_threshold]
Preferred: R lme4::glmer (scripts/mixed_model.R, data written by export_for_r).
Python fallback: statsmodels BinomialBayesMixedGLM — an approximate Bayesian (variational) estimate;
report it as such. Ties are dropped (detected undefined)."""
from __future__ import annotations

import subprocess
from pathlib import Path

import pandas as pd

from ..config import PATHS, REPO_ROOT


def detection_frame(df: pd.DataFrame) -> pd.DataFrame:
    """df: metric, error_type, realization, ecg_id, s_pos, s_neg [, delta, crosses_threshold]."""
    d = df.dropna(subset=["s_pos", "s_neg"]).copy()
    d = d[d["s_pos"] != d["s_neg"]]
    d["detected"] = (d["s_pos"] > d["s_neg"]).astype(int)
    return d


def export_for_r(d: pd.DataFrame, name: str) -> Path:
    PATHS.tables_dir.mkdir(parents=True, exist_ok=True)
    p = PATHS.tables_dir / f"mixed_{name}.csv"
    d.to_csv(p, index=False)
    return p


def run_r(name: str, e4: bool = False) -> Path | None:
    script = REPO_ROOT / "scripts" / "mixed_model.R"
    inp = PATHS.tables_dir / f"mixed_{name}.csv"
    out = PATHS.tables_dir / f"mixed_{name}_glmer.txt"
    try:
        subprocess.run(["Rscript", str(script), str(inp), str(out), "e4" if e4 else "main"], check=True, timeout=3600)
        return out
    except (FileNotFoundError, subprocess.CalledProcessError) as e:
        print(f"[mixed] R not available or failed ({e}); use fit_python()")
        return None


def fit_python(d: pd.DataFrame, e4: bool = False):
    from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM

    formula = "detected ~ C(metric) + C(error_type) + C(realization)"
    if e4:
        d = d.copy()
        d["delta_z"] = (d["delta"].abs() - d["delta"].abs().mean()) / d["delta"].abs().std()
        d["crosses"] = d["crosses_threshold"].astype(int)
        formula += " + delta_z + crosses"
    model = BinomialBayesMixedGLM.from_formula(formula, {"ecg": "0 + C(ecg_id)"}, d)
    res = model.fit_vb()
    return res
