"""PTB-XL+ v1.0.1 loaders: measurement features of 12SL / Uni-G / ECGDeli and 12SL statements."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import MEAS_FIELDS, PATHS, ptbxl_plus_columns, thresholds


def plus_dir() -> Path:
    return PATHS.ptbxl_plus_dir


def feature_description() -> pd.DataFrame:
    return pd.read_csv(plus_dir() / "features" / "feature_description.csv")


def find_candidate_columns(patterns: dict[str, list[str]] | None = None) -> dict[str, list[str]]:
    """Search feature_description.csv + feature file headers for likely measurement columns."""
    patterns = patterns or {
        "HR": ["hr", "heart", "rate", "rr"],
        "PR": ["pr_", "pq", "pr int"],
        "QRS": ["qrs_dur", "qrs dur", "qrs_int"],
        "QT": ["qt_int", "qt int", "qt_"],
        "QTc": ["qtc", "corr", "bazett"],
        "AXIS": ["axis"],
    }
    names: list[str] = []
    try:
        fd = feature_description()
        names += [str(x) for x in fd.iloc[:, 0].tolist()]
    except FileNotFoundError:
        pass
    for algo in ptbxl_plus_columns()["algorithms"].values():
        p = plus_dir() / algo["file"]
        if p.exists():
            names += pd.read_csv(p, nrows=0).columns.tolist()
    names = sorted(set(names))
    out = {}
    for field, pats in patterns.items():
        out[field] = [n for n in names if any(pt in n.lower() for pt in pats)][:40]
    return out


@lru_cache(maxsize=None)
def load_features(algo: str) -> pd.DataFrame:
    """Return DataFrame indexed by ecg_id with the standard fields HR, PR, QRS, QT, QTc, AXIS."""
    cfg = ptbxl_plus_columns()
    acfg = cfg["algorithms"][algo]
    path = plus_dir() / acfg["file"]
    if not path.exists():
        raise FileNotFoundError(f"{path} not found (PTB-XL+ not downloaded?)")
    header = pd.read_csv(path, nrows=0).columns.tolist()
    idcol = cfg.get("id_column", "ecg_id")
    want = {f: c for f, c in acfg["columns"].items() if c and c != "TODO"}
    missing = [c for c in want.values() if c not in header]
    if missing:
        cands = find_candidate_columns()
        raise KeyError(
            f"Columns {missing} not in {path.name}. Edit configs/ptbxl_plus_columns.yaml. "
            f"Candidates: {cands}"
        )
    df = pd.read_csv(path, usecols=[idcol, *want.values()]).set_index(idcol)
    df = df.rename(columns={v: k for k, v in want.items()})
    for f in MEAS_FIELDS:
        if f not in df.columns:
            df[f] = np.nan
    df = df[MEAS_FIELDS].apply(pd.to_numeric, errors="coerce")
    # drop physiologically impossible values
    for f, (lo, hi) in thresholds()["plausible_ranges"].items():
        if f in df.columns:
            df.loc[(df[f] < lo) | (df[f] > hi), f] = np.nan
    return df


def merged_measurements(ecg_ids: pd.Index | None = None) -> pd.DataFrame:
    """Per field: mean of the primary pair (12SL, Uni-G) where both agree within tolerance.

    Returns columns <F>_12sl, <F>_unig, <F> (mean or NaN) and <F>_valid (bool) per field.
    The agreement filter is applied per field, not per record (mục 3, Kiểm tra 1).
    """
    a_name, b_name = ptbxl_plus_columns()["primary_pair"]
    a, b = load_features(a_name), load_features(b_name)
    idx = a.index.union(b.index) if ecg_ids is None else pd.Index(ecg_ids)
    a, b = a.reindex(idx), b.reindex(idx)
    tol = thresholds()["agreement_tolerances"]
    out = pd.DataFrame(index=idx)
    for f in MEAS_FIELDS:
        out[f"{f}_{a_name}"] = a[f]
        out[f"{f}_{b_name}"] = b[f]
        both = a[f].notna() & b[f].notna()
        agree = both & ((a[f] - b[f]).abs() <= tol.get(f, np.inf))
        out[f"{f}_valid"] = agree
        out[f] = np.where(agree, (a[f] + b[f]) / 2.0, np.nan)
    return out


def load_12sl_statements() -> pd.DataFrame:
    cfg = ptbxl_plus_columns()["statements"]
    return pd.read_csv(plus_dir() / cfg["file"])


def load_snomed_mappings() -> tuple[pd.DataFrame, pd.DataFrame]:
    """(SCP -> SNOMED ids, 12SL -> FullText + SNOMED ids). Read with the csv module: ptbxlToSNOMED.csv has
    ragged rows that pandas rejects. The bridge itself is in data/snomed_bridge.py."""
    from .snomed_bridge import read_12sl_mapping, read_scp_mapping

    scp = read_scp_mapping()
    text, ids = read_12sl_mapping()
    return (pd.DataFrame({"acronym": list(scp), "snomed_ids": [sorted(v) for v in scp.values()]}),
            pd.DataFrame({"acronym": list(text), "full_text": list(text.values()),
                          "snomed_ids": [ids[a] for a in text]}))
