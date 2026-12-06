"""Raw-output bookkeeping (golden rule 3: keep every raw output, never overwrite)."""
from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
import os
import platform
import re
import subprocess
from pathlib import Path
from typing import Any, Iterable, Iterator

from .config import PATHS, REPO_ROOT


def now_tag() -> str:
    """UTC time stamp with a Z suffix: files written on Colab/Kaggle (UTC) and at home (UTC+7) sort together."""
    return dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")


_SESSION_SAFE = re.compile(r"[^A-Za-z0-9_.-]+")


def session_id() -> str:
    """The GPU session writing outputs (ECGMETA_SESSION, set by `python -m ecgmeta.runtime session-start`), or
    'local' for runs at home and in tests."""
    return _SESSION_SAFE.sub("-", os.environ.get("ECGMETA_SESSION", "").strip()) or "local"


def detect_platform() -> str:
    """kaggle | colab | local (where this process runs)."""
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or Path("/kaggle/working").exists():
        return "kaggle"
    if os.environ.get("COLAB_RELEASE_TAG") or os.environ.get("COLAB_GPU") is not None:
        return "colab"
    return "local"


def timestamped(path: Path | str, suffix: str = ".jsonl") -> Path:
    """outputs/raw/bleu -> outputs/raw/bleu/20261209T101500Z_<session>.jsonl (never overwrites). Every session
    writes its own new files, so files copied between machines never collide and a resumed session never appends
    to a file another machine also holds."""
    base = Path(path)
    base.mkdir(parents=True, exist_ok=True)
    sess = session_id()
    out = base / f"{now_tag()}_{sess}{suffix}"
    i = 1
    while out.exists():
        out = base / f"{now_tag()}_{sess}_{i}{suffix}"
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
    """HEAD sha, with '-dirty' when a TRACKED file differs from it (untracked files such as outputs, logs and
    session state do not make a run dirty)."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, timeout=10
        )
        sha = out.stdout.strip() or "nogit"
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPO_ROOT, capture_output=True, text=True,
            timeout=10
        ).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except Exception:
        return "nogit"


RUNS_COLUMNS = [
    "timestamp", "task", "model", "revision", "quantization", "vllm_version", "max_model_len",
    "concurrency", "seed", "temperature", "n_requests", "seconds", "git_commit", "output", "notes",
    # provenance of the GPU runtime (src/ecgmeta/runtime.py); empty for CPU metrics
    "gpu", "dtype", "tp", "numerics", "profile", "server_id", "session_id", "platform", "batch_size",
    "max_num_seqs", "server_args",
]


def runs_csv_path() -> Path:
    """outputs/runs.csv at home; outputs/runs/<session>.csv inside a GPU session, so no file is shared (and
    rewritten) by two machines. sync_home appends the session rows to outputs/runs.csv."""
    sess = session_id()
    if sess == "local":
        return PATHS.runs_csv
    return PATHS.runs_csv.parent / "runs" / f"{sess}.csv"


def log_run(**fields: Any) -> None:
    """Append one row to the runs table (mục 11; proposal L507: model version, quantisation, vLLM version, batch
    size). A file written with an older column list keeps its header; fields it lacks go to `notes`."""
    path = runs_csv_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = RUNS_COLUMNS
    if path.exists() and path.stat().st_size:
        with open(path, newline="", encoding="utf-8") as fh:
            header = next(csv.reader(fh), None)
        if header:
            columns = header
    fields = {"session_id": session_id(), "platform": detect_platform(),
              "profile": os.environ.get("ECGMETA_PROFILE", ""), **fields}
    row = {c: fields.get(c, "") for c in columns}
    row["timestamp"] = row.get("timestamp") or dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    row["git_commit"] = row.get("git_commit") or git_commit()
    extra = {k: v for k, v in fields.items() if k not in columns and v not in ("", None)}
    if extra:
        row["notes"] = (str(row.get("notes", "")) + " " + json.dumps(extra, default=str)).strip()
    new = not path.exists() or not path.stat().st_size
    with open(path, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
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
