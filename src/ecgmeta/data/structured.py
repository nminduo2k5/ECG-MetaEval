"""Step 1 of ECGErr (mục 5.1): one structured record per ECG.

{"ecg_id": 129, "patient_id": 123, "split": "heldout", "age": 41, "sex": "M", "strat_fold": 9,
 "superclass": "NORM",
 "scp": [{"code": "SR", "likelihood": 0}, {"code": "NORM", "likelihood": 100}],
 "meas": {"HR": 63, "PR": 160, "QRS": 94, "QT": 380, "QTc": 412, "AXIS": 45},
 "meas_valid": {"HR": true, ...}}
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from ..config import MEAS_FIELDS, PATHS
from . import ptbxl, ptbxl_plus


def _sex(v: Any) -> str:
    # PTB-XL: sex 0 = male, 1 = female
    try:
        return "M" if int(v) == 0 else "F"
    except (TypeError, ValueError):
        return "U"


def build_records(ecg_ids: Iterable[int] | None = None, split_map: dict[int, str] | None = None) -> list[dict]:
    db = ptbxl.load_database()
    st = ptbxl.load_scp_statements()
    ids = db.index if ecg_ids is None else pd.Index(list(ecg_ids))
    meas = ptbxl_plus.merged_measurements(ids)
    split_map = split_map or {}
    out = []
    for eid in ids:
        row = db.loc[eid]
        m = meas.loc[eid] if eid in meas.index else None
        values, valid = {}, {}
        for f in MEAS_FIELDS:
            ok = bool(m is not None and bool(m[f"{f}_valid"]))
            valid[f] = ok
            if ok and not math.isnan(m[f]):
                values[f] = int(round(float(m[f])))
        out.append(
            {
                "ecg_id": int(eid),
                "patient_id": int(row["patient_id"]),
                "split": split_map.get(int(eid), "none"),
                "age": None if pd.isna(row["age"]) else int(row["age"]),
                "sex": _sex(row["sex"]),
                "strat_fold": int(row["strat_fold"]),
                "superclass": ptbxl.main_superclass(row["scp_codes"], st),
                "scp": [{"code": c, "likelihood": float(l)} for c, l in row["scp_codes"].items()],
                "meas": values,
                "meas_valid": valid,
                "report": row["report"] if isinstance(row.get("report"), str) else "",
                "heart_axis": row.get("heart_axis", None) if not pd.isna(row.get("heart_axis", None)) else None,
            }
        )
    return out


def save_records(records: list[dict], path: Path | None = None) -> Path:
    path = path or (PATHS.ecgerr_dir / "structured.jsonl")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return path


def load_records(path: Path | None = None) -> dict[int, dict]:
    path = path or (PATHS.ecgerr_dir / "structured.jsonl")
    out = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            out[int(r["ecg_id"])] = r
    return out
