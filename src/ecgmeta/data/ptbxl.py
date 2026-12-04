"""PTB-XL v1.0.3 loaders (mục 2.3)."""
from __future__ import annotations

import ast
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import PATHS

SUPERCLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]

# 555 reports end with an annotator's note such as "Edit: IMI 80, CRBBB, (IMI 100, CRBBB, LAFB)". It is not
# cardiologist text and it names SCP codes, so it must never reach a reference, a bank sentence or a training text.
_EDIT_NOTE = re.compile(r"\s*Edit:.*$", re.S)
# The `report` field is cut at 255 characters: 535 reports have exactly 255 and stop mid-sentence.
REPORT_FIELD_LIMIT = 255


def clean_report(text: object) -> str:
    """PTB-XL `report` without the trailing annotator note ('' for a missing report)."""
    return _EDIT_NOTE.sub("", text).strip() if isinstance(text, str) else ""


def report_truncated(text: object) -> bool:
    """The cleaned report fills the 255-character field and does not end a sentence: its last sentence is cut."""
    body = clean_report(text)
    return len(body) >= REPORT_FIELD_LIMIT and body[-1:] not in (".", "!", "?")


def ptbxl_dir() -> Path:
    return PATHS.ptbxl_dir


@lru_cache(maxsize=1)
def load_database() -> pd.DataFrame:
    """ptbxl_database.csv. `report` is the CLEANED text (clean_report); the original stays in `report_raw`, and
    `report_truncated` flags reports cut by the 255-character field."""
    path = ptbxl_dir() / "ptbxl_database.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Download PTB-XL first (scripts/01_download_data.sh).")
    db = pd.read_csv(path, index_col="ecg_id")
    db["scp_codes"] = db["scp_codes"].apply(ast.literal_eval)
    db["patient_id"] = db["patient_id"].astype(int)
    db["report_raw"] = db["report"]
    db["report"] = db["report_raw"].map(clean_report)
    db["report_truncated"] = db["report_raw"].map(report_truncated)
    return db


@lru_cache(maxsize=1)
def load_scp_statements() -> pd.DataFrame:
    path = ptbxl_dir() / "scp_statements.csv"
    st = pd.read_csv(path, index_col=0)
    for c in ("diagnostic", "form", "rhythm"):
        if c in st.columns:
            st[c] = st[c].fillna(0).astype(float).astype(int)
    return st


def code_kinds() -> dict[str, list[str]]:
    st = load_scp_statements()
    return {k: st.index[st[k] == 1].tolist() for k in ("diagnostic", "form", "rhythm")}


def main_superclass(scp_codes: dict[str, float], statements: pd.DataFrame | None = None) -> str | None:
    """Superclass of the diagnostic code with the highest likelihood (mục 4.1)."""
    st = load_scp_statements() if statements is None else statements
    best, best_l = None, -1.0
    for code, lik in scp_codes.items():
        if code in st.index and st.at[code, "diagnostic"] == 1:
            cls = st.at[code, "diagnostic_class"]
            if isinstance(cls, str) and float(lik) > best_l:
                best, best_l = cls, float(lik)
    return best


def labels_for_heads(scp_codes: dict[str, float], statements: pd.DataFrame | None = None) -> dict[str, set[str]]:
    """Labels for the four F1-ECGBERT heads: superclass, subclass, rhythm, form."""
    st = load_scp_statements() if statements is None else statements
    out = {"superclass": set(), "subclass": set(), "rhythm": set(), "form": set()}
    for code in scp_codes:
        if code not in st.index:
            continue
        row = st.loc[code]
        if row.get("diagnostic", 0) == 1:
            if isinstance(row.get("diagnostic_class"), str):
                out["superclass"].add(row["diagnostic_class"])
            if isinstance(row.get("diagnostic_subclass"), str):
                out["subclass"].add(row["diagnostic_subclass"])
        if row.get("rhythm", 0) == 1:
            out["rhythm"].add(code)
        if row.get("form", 0) == 1:
            out["form"].add(code)
    return out


def load_signal(ecg_id: int, sampling_rate: int = 500) -> tuple[np.ndarray, dict]:
    """Return (signal [n_samples, 12], meta) via wfdb."""
    import wfdb  # local import: optional dependency

    db = load_database()
    col = "filename_hr" if sampling_rate == 500 else "filename_lr"
    rec = wfdb.rdrecord(str(ptbxl_dir() / db.at[ecg_id, col]))
    return rec.p_signal.astype(np.float32), {"fs": rec.fs, "sig_name": rec.sig_name, "units": rec.units}
