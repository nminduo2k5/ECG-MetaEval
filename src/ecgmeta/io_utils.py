"""Raw-output bookkeeping (golden rule 3: keep every raw output, never overwrite)."""
from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
import platform
import subprocess
from pathlib import Path
from typing import Any, Iterable, Iterator

from .config import PATHS, REPO_ROOT


def now_tag() -> str:
    return dt.datetime.now().strftime("%Y%m%dT%H%M%S")


def timestamped(path: Path | str, suffix: str = ".jsonl") -> Path:
    """outputs/raw/bleu -> outputs/raw/bleu/20261209T101500.jsonl (never overwrites)."""
    base = Path(path)
    base.mkdir(parents=True, exist_ok=True)
    out = base / f"{now_tag()}{suffix}"
    i = 1
    while out.exists():
        out = base / f"{now_tag()}_{i}{suffix}"
        i += 1
    return out


def pair_key(candidate: str, reference: str) -> str:
    h = hashlib.sha1()
    h.update(candidate.encode("utf-8"))
    h.update(b"\x00\x1f\x00")
    h.update(reference.encode("utf-8"))
    return h.hexdigest()[:20]


def text_key(*parts: str) -> str:
    h = hashlib.sha1()
    for p in parts:
        h.update(str(p).encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()[:20]


def write_jsonl(path: Path | str, rows: Iterable[dict[str, Any]], mode: str = "a") -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, mode, encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False, default=_json_default) + "\n")
            n += 1
    return n


def read_jsonl(path: Path | str) -> Iterator[dict[str, Any]]:
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue  # truncated last line from an interrupted run


def read_jsonl_dir(directory: Path | str) -> Iterator[dict[str, Any]]:
    d = Path(directory)
    if not d.exists():
        return
    for p in sorted(d.glob("*.jsonl")):
        yield from read_jsonl(p)


def _json_default(o: Any) -> Any:
    try:
        import numpy as np

        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, np.bool_):
            return bool(o)
    except ImportError:  # pragma: no cover
        pass
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serialisable: {type(o)}")


def read_table(name: str):
    """outputs/tables/<name>.csv as a DataFrame, or None when the table is missing or has no rows
    (e.g. the MIMIC tables before MIMIC-IV-ECG is run: pandas writes them as an empty file)."""
    import pandas as pd

    p = PATHS.tables_dir / f"{name}.csv"
    if not p.exists() or p.stat().st_size == 0:
        return None
    try:
        df = pd.read_csv(p)
    except pd.errors.EmptyDataError:
        return None
    return df if len(df) else None


def git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, timeout=10
        )
        sha = out.stdout.strip() or "nogit"
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], cwd=REPO_ROOT, capture_output=True, text=True, timeout=10
        ).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except Exception:
        return "nogit"


RUNS_COLUMNS = [
    "timestamp", "task", "model", "revision", "quantization", "vllm_version", "max_model_len",
    "concurrency", "seed", "temperature", "n_requests", "seconds", "git_commit", "output", "notes",
]


def log_run(**fields: Any) -> None:
    """Append one row to outputs/runs.csv (mục 11)."""
    path = PATHS.runs_csv
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {c: fields.get(c, "") for c in RUNS_COLUMNS}
    row["timestamp"] = row["timestamp"] or dt.datetime.now().isoformat(timespec="seconds")
    row["git_commit"] = row["git_commit"] or git_commit()
    extra = {k: v for k, v in fields.items() if k not in RUNS_COLUMNS}
    if extra:
        row["notes"] = (str(row["notes"]) + " " + json.dumps(extra, default=str)).strip()
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=RUNS_COLUMNS)
        if new:
            w.writeheader()
        w.writerow(row)


def vllm_version() -> str:
    try:
        import vllm  # type: ignore

        return vllm.__version__
    except Exception:
        return "n/a"


def machine_info() -> str:
    return f"{platform.node()} {platform.system()} py{platform.python_version()}"
