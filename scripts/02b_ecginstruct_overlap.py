"""Kiểm tra 3 (RULES.md mục 15): ECG PTB-XL nào nằm trong dữ liệu huấn luyện ECGInstruct.

PULSE-7B, GEM và ECG-R1 đều huấn luyện trên ECGInstruct (`PULSE-ECG/ECGInstruct`). Script tải ECGInstruct.json
(1,34 GB, chỉ văn bản; ảnh ở 50 shard riêng, không cần) ở commit ghim vào data/ecginstruct/ trên ổ dữ liệu, kiểm
sha256 LFS, đọc từng bản ghi (không nạp cả file vào RAM) và ghi:
    annotations/provenance/ecginstruct_ptbxl_ids.csv   ecg_id, fold, sources, subtasks, n_rows, n_report_rows
Danh sách này loại các ECG đã thấy khi chọn E7/E9 (configs/experiments.yaml e7.exclude_seen_by_generators,
RULES.md quyết định 24).

    python -I scripts/02b_ecginstruct_overlap.py              # tải nếu chưa có, rồi tính lại
    python -I scripts/02b_ecginstruct_overlap.py --no-download
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # `python -I` leaves the script's folder out
from _common import ROOT, header  # noqa: E402

from ecgmeta.config import PATHS  # noqa: E402

REPO, REVISION = "PULSE-ECG/ECGInstruct", "264a7a397d1ded4b4b0cfc52324ec8274a2b4800"
FILENAME = "ECGInstruct.json"
LFS_SHA256 = "689e5133a9b64fb5ff2711c86c3678a744794af56198c30612e392f88be2d342"
OUT = ROOT / "annotations" / "provenance" / "ecginstruct_ptbxl_ids.csv"
_ID = re.compile(r"^ptb-xl-(\d+)$")
_IMG = re.compile(r"(?:^|/)(\d{5})_[hl]r(?:-\d+)?\.png$")


def local_file(download: bool) -> Path:
    d = Path(PATHS.data_root) / "ecginstruct"
    p = d / FILENAME
    if not p.exists():
        if not download:
            raise SystemExit(f"thiếu {p}: chạy lại không có --no-download")
        from huggingface_hub import hf_hub_download

        d.mkdir(parents=True, exist_ok=True)
        hf_hub_download(REPO, FILENAME, repo_type="dataset", revision=REVISION, local_dir=str(d))
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    if h.hexdigest() != LFS_SHA256:
        raise SystemExit(f"{p}: sha256 {h.hexdigest()[:12]} != {LFS_SHA256[:12]} (tải lại)")
    return p


def iter_records(path: Path, chunk: int = 1 << 24):
    """Objects of a top-level JSON array, one at a time."""
    dec = json.JSONDecoder()
    buf, pos, eof = "", 0, False
    with open(path, encoding="utf-8") as f:
        while True:
            while pos < len(buf) and buf[pos] in " \t\r\n,[":
                pos += 1
            if pos >= len(buf):
                if eof:
                    return
                more = f.read(chunk)
                eof = not more
                buf, pos = more, 0
                continue
            if buf[pos] == "]":
                return
            try:
                obj, end = dec.raw_decode(buf, pos)
            except json.JSONDecodeError:
                more = f.read(chunk)
                if not more:
                    raise
                buf, pos = buf[pos:] + more, 0
                continue
            yield obj
            pos = end
            if pos > chunk:
                buf, pos = buf[pos:], 0


def ptbxl_id(rec: dict) -> int | None:
    m = _ID.match(str(rec.get("id", "")))
    if m:
        return int(m.group(1))
    img = str(rec.get("image", ""))
    m = _IMG.search(img)
    return int(m.group(1)) if m and "ptb" in img.lower() else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-download", action="store_true")
    a = ap.parse_args()
    import pandas as pd

    from ecgmeta.data.ptbxl import load_database

    path = local_file(not a.no_download)
    header(f"{REPO}@{REVISION[:8]} {FILENAME}")
    rows: dict[int, dict] = defaultdict(lambda: {"sources": set(), "subtasks": set(), "n_rows": 0, "n_report_rows": 0})
    n = n_ptb = 0
    by_id_vs_img = 0
    for rec in iter_records(path):
        n += 1
        k = ptbxl_id(rec)
        if k is None:
            continue
        n_ptb += 1
        m = _IMG.search(str(rec.get("image", "")))
        if m and int(m.group(1)) != k:
            by_id_vs_img += 1
        r = rows[k]
        r["sources"].add(str(rec.get("source")))
        sub = str((rec.get("metadata") or {}).get("subtask"))
        r["subtasks"].add(sub)
        r["n_rows"] += 1
        r["n_report_rows"] += sub == "report"
    if by_id_vs_img:
        raise SystemExit(f"{by_id_vs_img} bản ghi có id khác số trong tên ảnh: kiểm tra lại cách đọc")
    db = load_database()
    out = pd.DataFrame([{"ecg_id": k, "fold": int(db.loc[k, "strat_fold"]) if k in db.index else -1,
                         "sources": "+".join(sorted(v["sources"])), "subtasks": "+".join(sorted(v["subtasks"])),
                         "n_rows": v["n_rows"], "n_report_rows": v["n_report_rows"]} for k, v in rows.items()])
    out = out.sort_values("ecg_id")
    unknown = out[out["fold"] < 0]
    if len(unknown):
        raise SystemExit(f"{len(unknown)} ecg_id không có trong ptbxl_database.csv, vd {unknown['ecg_id'].head().tolist()}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False, lineterminator="\n")
    print(f"{n} bản ghi, {n_ptb} bản ghi PTB-XL, {len(out)} ECG PTB-XL khác nhau -> {OUT.relative_to(ROOT)}")
    per = out.groupby("fold").agg(ecg=("ecg_id", "size"), report_ecg=("n_report_rows", lambda s: int((s > 0).sum())))
    print(per.to_string())
    for name in ("dev", "heldout", "e7", "e9"):
        p = PATHS.splits_dir / f"{name}.csv"
        if p.exists():
            ids = set(pd.read_csv(p)["ecg_id"])
            print(f"splits/{name}.csv: {len(ids & set(out['ecg_id']))}/{len(ids)} ECG có trong ECGInstruct")


if __name__ == "__main__":
    main()
