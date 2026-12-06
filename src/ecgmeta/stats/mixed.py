"""Mixed logistic model (robustness analysis, mục 10):
    detected ~ metric + error_type + realization + (1 | ecg_id)      [E4: + delta_norm + crosses_threshold]
Preferred: R lme4::glmer (scripts/mixed_model.R, data written by export_for_r).
Python fallback: statsmodels BinomialBayesMixedGLM — an approximate Bayesian (variational) estimate;
report it as such. Ties are dropped (detected undefined).

E4 "độ lệch chuẩn hóa" (đề cương 7.3): delta_norm = |Δ| / L0 tolerance of the field (thresholds.yaml
tolerances), so one unit = one tolerance in every field (ms, degrees and bpm are not pooled raw). The field comes
from the 'field' column, else from the error type (interval -> PR/QRS share 10 ms, qtc -> QTc, axis -> AXIS,
hr -> HR)."""
from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import PATHS, REPO_ROOT, thresholds

TYPE_FIELD = {"interval": "QRS", "qtc": "QTc", "axis": "AXIS", "hr": "HR"}


def detection_frame(df: pd.DataFrame) -> pd.DataFrame:
    """df: metric, error_type, realization, ecg_id, s_pos, s_neg [, delta, crosses_threshold]."""
    d = df.dropna(subset=["s_pos", "s_neg"]).copy()
    d = d[d["s_pos"] != d["s_neg"]]
    d["detected"] = (d["s_pos"] > d["s_neg"]).astype(int)
    return d


def add_normalized_delta(d: pd.DataFrame) -> pd.DataFrame:
    """delta_norm = |delta| / tolerance(field). Rows whose field has no tolerance get NaN."""
    tol = thresholds()["tolerances"]
    field = d["field"] if "field" in d.columns else pd.Series(index=d.index, dtype=object)
    if (field.isna() & d["error_type"].eq("interval")).any() and tol.get("PR") != tol.get("QRS"):
        raise ValueError("PR and QRS tolerances differ: pass a 'field' column to normalise interval errors")
    field = field.where(field.notna(), d["error_type"].map(TYPE_FIELD))
    out = d.copy()
    out["delta_norm"] = pd.to_numeric(out["delta"], errors="coerce").abs() / field.map(tol).astype(float)
    return out


def export_for_r(d: pd.DataFrame, name: str) -> Path:
    PATHS.tables_dir.mkdir(parents=True, exist_ok=True)
    if "delta" in d.columns and "delta_norm" not in d.columns:
        d = add_normalized_delta(d)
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
        d = add_normalized_delta(d) if "delta_norm" not in d.columns else d.copy()
        d = d[np.isfinite(d["delta_norm"])]
        d["crosses"] = d["crosses_threshold"].astype(int)
        formula += " + delta_norm + crosses"
    model = BinomialBayesMixedGLM.from_formula(formula, {"ecg": "0 + C(ecg_id)"}, d)
    res = model.fit_vb()
    return res
