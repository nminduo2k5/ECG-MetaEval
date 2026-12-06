"""Model-specific inputs for E7 / E9 report generation (Kiểm tra 3; RULES.md mục 14).

Each report generator sees the ECG the way it was trained: an image drawn by its own plotting code (a render
profile, `render_profiles` in configs/models.yaml) and, for models that also read the signal, the PTB-XL WFDB
record at 500 Hz.

    real   : the ECG's own records500 record and its image
    zeroed : ONE all-zero WFDB record (12 x 5000, 500 Hz, PTB-XL lead order, fmt 16, 1000/mV, baseline 0) and its
             image. Every zeroed item gets this same input, so a deterministic model writes one report for all.
    swap   : the partner's real record and image (splits/e7_swap.csv), i.e. exactly the partner's real input.

The plotting tool runs in its own Python (`--render-py`, e.g. a Python 3.10 venv with the tool's pinned
requirements), called by absolute path with absolute input and output folders. Only images that are missing are
drawn, so a rerun after a dropped session draws the rest. index.csv records every image with its sha256.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import pandas as pd

from ..config import PATHS, models
from ..io_utils import now_tag

ZERO_RECORD = "zero_hr"
PTBXL_LEADS = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]
INDEX_COLUMNS = ["condition", "record", "ecg_id", "image", "image_sha256", "wfdb", "wfdb_sha256", "profile",
                 "tool_commit", "rendered"]


def sha256_file(path: Path | str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def record_sha256(record: Path | str) -> str:
    """sha256 over a WFDB record's .hea and .dat (what a model that reads the signal gets)."""
    h = hashlib.sha256()
    for ext in (".hea", ".dat"):
        h.update(sha256_file(f"{record}{ext}").encode())
    return h.hexdigest()


def record_name(ecg_id: int) -> str:
    """PTB-XL records500 stem, e.g. 9 -> 00009_hr. The plotting tools name the image <stem>-0.png."""
    return f"{int(ecg_id):05d}_hr"


def swap_map() -> dict[int, int]:
    sw = pd.read_csv(PATHS.splits_dir / "e7_swap.csv")
    return {int(a): int(b) for a, b in zip(sw["ecg_id"], sw["swap_ecg_id"])}


def profile_dir(profile: str) -> Path:
    return PATHS.generation_dir / "inputs" / profile


def write_zero_record(directory: Path, fs: int = 500, n_samples: int = 5000) -> Path:
    """All-zero 12-lead record in PTB-XL's own format; returns the record path without extension."""
    import numpy as np
    import wfdb

    directory.mkdir(parents=True, exist_ok=True)
    if not (directory / f"{ZERO_RECORD}.dat").exists():
        wfdb.wrsamp(ZERO_RECORD, fs=fs, units=["mV"] * 12, sig_name=list(PTBXL_LEADS),
                    p_signal=np.zeros((n_samples, 12)), fmt=["16"] * 12, adc_gain=[1000.0] * 12, baseline=[0] * 12,
                    write_dir=str(directory))
    return directory / ZERO_RECORD


def _link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    try:
        os.symlink(src.resolve(), dst)
    except OSError:  # Windows without symlink rights, or a file system without links
        shutil.copy2(src, dst)


def stage_records(ecg_ids: list[int], directory: Path) -> dict[int, Path]:
    """Flat folder of records500 files named <stem>.hea/.dat (the tools mirror input subfolders, so the input must
    be flat). Returns ecg_id -> record path without extension."""
    from ..data.ptbxl import load_database, ptbxl_dir

    db = load_database()
    directory.mkdir(parents=True, exist_ok=True)
    out = {}
    for eid in ecg_ids:
        src = ptbxl_dir() / str(db.at[int(eid), "filename_hr"])
        for ext in (".hea", ".dat"):
            _link_or_copy(Path(f"{src}{ext}"), directory / f"{record_name(eid)}{ext}")
        out[int(eid)] = directory / record_name(eid)
    return out


def image_path(profile: str, condition: str, record: str) -> Path:
    return profile_dir(profile) / "images" / condition / f"{record}-0.png"


def tool_commit(tool_dir: Path) -> str | None:
    r = subprocess.run(["git", "-C", str(tool_dir), "rev-parse", "HEAD"], capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else None


def needed_records(ecg_ids: list[int], conditions: list[str]) -> dict[str, list[tuple[str, int | None]]]:
    """condition -> [(record, ecg_id)] the conditions need. swap needs the partners' REAL images."""
    real = set()
    if "real" in conditions:
        real |= {int(e) for e in ecg_ids}
    if "swap" in conditions:
        sw = swap_map()
        real |= {sw[int(e)] for e in ecg_ids}
    out: dict[str, list[tuple[str, int | None]]] = {}
    if real:
        out["real"] = [(record_name(e), e) for e in sorted(real)]
    if "zeroed" in conditions:
        out["zeroed"] = [(ZERO_RECORD, None)]
    return out


def load_index(profile: str) -> pd.DataFrame:
    p = profile_dir(profile) / "index.csv"
    return pd.read_csv(p, dtype={"record": str}) if p.exists() else pd.DataFrame(columns=INDEX_COLUMNS)


def render(profile: str, ecg_ids: list[int], conditions: list[str], render_py: str, tool_dir: Path,
           fs: int = 500) -> pd.DataFrame:
    """Draw the images a profile is missing for these ECGs and conditions, then update and return index.csv.
    tool_dir is the checkout of the profile's repo (its pinned commit is checked); the script is <subdir>/<script>."""
    cfg = models()["render_profiles"][profile]
    tool_dir = Path(tool_dir).resolve()
    script = tool_dir / cfg.get("subdir", "") / cfg["script"]
    if not script.exists():
        raise SystemExit(f"{profile}: không thấy {script} (chạy scripts/generators/setup_render.sh trước)")
    commit = tool_commit(tool_dir)
    if cfg.get("commit") and commit and commit != cfg["commit"]:
        raise SystemExit(f"{profile}: {tool_dir} đang ở commit {commit}, configs/models.yaml ghim {cfg['commit']}")
    root = profile_dir(profile)
    wfdb_dirs = {"real": root / "wfdb" / "real", "zeroed": root / "wfdb" / "zeroed"}
    zero = write_zero_record(wfdb_dirs["zeroed"], fs=fs)
    rows = []
    for cond, recs in needed_records(ecg_ids, conditions).items():
        if cond == "real":
            staged = stage_records([e for _, e in recs], wfdb_dirs["real"])
            records = {record_name(e): staged[e] for e in staged}
        else:
            records = {ZERO_RECORD: zero}
        missing = [r for r in records if not image_path(profile, cond, r).exists()]
        if missing:
            (root / "stage").mkdir(parents=True, exist_ok=True)   # only the missing records: the tool draws a folder
            stage = Path(tempfile.mkdtemp(prefix=f"{cond}_{now_tag()}_", dir=root / "stage"))
            for r in missing:
                for ext in (".hea", ".dat"):
                    _link_or_copy(Path(f"{records[r]}{ext}"), stage / f"{r}{ext}")
            out = image_path(profile, cond, "x").parent
            out.mkdir(parents=True, exist_ok=True)
            cmd = [render_py, str(script), "-i", str(stage.resolve()), "-o", str(out.resolve()),
                   *[str(a) for a in cfg.get("args", [])]]
            log = root / f"render_{stage.name}.log"
            with open(log, "w", encoding="utf-8") as lf:
                lf.write(" ".join(cmd) + "\n")
                lf.flush()
                p = subprocess.run(cmd, cwd=script.parent, stdout=lf, stderr=subprocess.STDOUT, text=True)
            still = [r for r in missing if not image_path(profile, cond, r).exists()]
            if p.returncode != 0 or still:
                raise SystemExit(f"{profile}/{cond}: công cụ vẽ thoát mã {p.returncode}, thiếu {len(still)} ảnh; "
                                 f"xem {log}")
            shutil.rmtree(stage, ignore_errors=True)
        for r, rec in records.items():
            img = image_path(profile, cond, r)
            rows.append({"condition": cond, "record": r,
                         "ecg_id": None if cond == "zeroed" else int(r.split("_")[0]),
                         "image": str(img), "image_sha256": sha256_file(img), "wfdb": str(rec),
                         "wfdb_sha256": record_sha256(rec), "profile": profile, "tool_commit": commit,
                         "rendered": r in missing})
    new = pd.DataFrame(rows, columns=INDEX_COLUMNS)
    old = load_index(profile)
    idx = (pd.concat([old, new]) if len(old) else new).drop_duplicates(["condition", "record"], keep="last")
    root.mkdir(parents=True, exist_ok=True)
    idx.to_csv(root / "index.csv", index=False)
    return idx


def model_manifest(model_key: str, ecg_ids: list[int], conditions: list[str]) -> pd.DataFrame:
    """Manifest for a model with a render profile: every item points at the model's own image and, if the model
    reads the signal, the WFDB record. swap items carry the partner's real input; zeroed items the zero record."""
    cfg = models()["report_generators"][model_key]
    profile = cfg["render"]
    uses_wfdb = "wfdb" in cfg.get("inputs", ["image"])
    idx = load_index(profile).set_index(["condition", "record"])
    sw = swap_map() if "swap" in conditions else {}
    rows, missing = [], []
    for eid in ecg_ids:
        eid = int(eid)
        for cond in conditions:
            src = sw[eid] if cond == "swap" else eid
            key = ("zeroed", ZERO_RECORD) if cond == "zeroed" else ("real", record_name(src))
            if key not in idx.index:
                missing.append(key)
                continue
            r = idx.loc[key]
            rows.append({"ecg_id": eid, "condition": cond, "source_ecg_id": src, "image": r["image"],
                         "image_sha256": r["image_sha256"], "signal": "",
                         "wfdb": r["wfdb"] if uses_wfdb else "", "wfdb_sha256": r["wfdb_sha256"] if uses_wfdb else ""})
    if missing:
        raise SystemExit(f"{model_key}: thiếu {len(set(missing))} ảnh của bộ vẽ {profile} (vd {missing[0]}). Chạy "
                         f"`python scripts/09_generate_reports.py render --model {model_key} ...` trước.")
    return pd.DataFrame(rows)
