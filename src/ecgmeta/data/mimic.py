"""MIMIC-IV-ECG v1.0 machine measurements (only the two CSV files; no waveforms).

Derived fields (ghi vào RULES.md):
    PR  = qrs_onset - p_onset            (ms)
    QRS = qrs_end   - qrs_onset          (ms)
    QT  = t_end     - qrs_onset          (ms)
    HR  = 60000 / rr_interval            (bpm, rr in ms)
    QTc = QT / sqrt(RR / 1000)           (Bazett, RR in s)
    AXIS = qrs_axis                      (degrees)
Column names must be confirmed against machine_measurements_data_dictionary.csv.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import PATHS, thresholds

COLS = {
    "subject_id": "subject_id",
    "study_id": "study_id",
    "rr": "rr_interval",
    "p_onset": "p_onset",
    "p_end": "p_end",
    "qrs_onset": "qrs_onset",
    "qrs_end": "qrs_end",
    "t_end": "t_end",
    "p_axis": "p_axis",
    "qrs_axis": "qrs_axis",
    "t_axis": "t_axis",
}
SENTINELS = {29999, 29999.0}
AXIS_KEYS = {"p_axis", "qrs_axis", "t_axis"}  # a negative axis is a real value; a negative time point is not


def mimic_dir() -> Path:
    return PATHS.mimic_dir


@lru_cache(maxsize=1)
def load_machine_measurements() -> pd.DataFrame:
    path = mimic_dir() / "machine_measurements.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. See scripts/01_download_data.sh")
    return pd.read_csv(path, low_memory=False)


def data_dictionary() -> pd.DataFrame:
    return pd.read_csv(mimic_dir() / "machine_measurements_data_dictionary.csv")


def report_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith("report_")]


def derive_measurements(df: pd.DataFrame | None = None) -> pd.DataFrame:
    df = load_machine_measurements() if df is None else df
    missing = [v for v in COLS.values() if v not in df.columns]
    if missing:
        raise KeyError(f"MIMIC columns missing: {missing}. Check machine_measurements_data_dictionary.csv")
    num = {k: pd.to_numeric(df[v], errors="coerce") for k, v in COLS.items() if k not in ("subject_id", "study_id")}
    for k, s in num.items():
        bad = s.isin(SENTINELS) | ((s < 0) & (k not in AXIS_KEYS))
        num[k] = s.where(~bad)
    out = pd.DataFrame({"subject_id": df[COLS["subject_id"]].astype(int), "study_id": df[COLS["study_id"]].astype(int)})
    out["PR"] = num["qrs_onset"] - num["p_onset"]
    out["QRS"] = num["qrs_end"] - num["qrs_onset"]
    out["QT"] = num["t_end"] - num["qrs_onset"]
    out["HR"] = 60000.0 / num["rr"]
    out["QTc"] = out["QT"] / np.sqrt(num["rr"] / 1000.0)
    out["AXIS"] = num["qrs_axis"]
    for f, (lo, hi) in thresholds()["plausible_ranges"].items():
        if f in out.columns:
            out.loc[(out[f] < lo) | (out[f] > hi), f] = np.nan
    for f in ["HR", "PR", "QRS", "QT", "QTc", "AXIS"]:
        out[f"{f}_valid"] = out[f].notna()
    rc = report_columns(df)
    out["machine_report"] = df[rc].apply(
        lambda r: " ".join(str(x).strip().rstrip(".") + "." for x in r if isinstance(x, str) and x.strip()), axis=1
    )
    return out
