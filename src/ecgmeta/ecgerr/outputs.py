"""Writing ECGErr outputs without ever losing an earlier one (golden rule 3, plan 0.3).

save(df, name) writes ecgerr/<name>. If the file exists it is first copied to ecgerr/archive/<run stamp>/<name>,
one stamp per process, so every rerun (pilot after a fix, bank rebuild...) leaves the previous outputs next to
each other and retention before / after a change can always be recomputed.
"""
from __future__ import annotations

import shutil
from functools import lru_cache
from pathlib import Path

import pandas as pd

from ..config import PATHS


def out_path(name: str) -> Path:
    PATHS.ecgerr_dir.mkdir(parents=True, exist_ok=True)
    return PATHS.ecgerr_dir / name


@lru_cache(maxsize=1)
def run_stamp() -> str:
    return pd.Timestamp.now().strftime("%Y%m%d-%H%M%S")


def save(df: pd.DataFrame, name: str) -> Path:
    path = out_path(name)
    if path.exists():
        arch = PATHS.ecgerr_dir / "archive" / run_stamp()
        arch.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, arch / name)
    df.to_parquet(path, index=False)
    return path
