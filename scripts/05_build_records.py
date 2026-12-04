"""Mục 5.1: một bản ghi có cấu trúc cho mỗi ECG của tập gốc -> ecgerr/structured.jsonl; kèm bảng số ECG đủ điều
kiện cho từng loại lỗi (để biết loại nào cần thêm biến thể, mục 5.8).

    python scripts/05_build_records.py
"""
from __future__ import annotations

from _common import header, show

from ecgmeta.config import PATHS
from ecgmeta.data.structured import build_records, load_records, save_records
from ecgmeta.ecgerr.build import type_coverage
from ecgmeta.splits import split_map


def main() -> None:
    sm = split_map()
    if not sm:
        raise SystemExit("Chưa có splits/dev.csv, splits/heldout.csv: chạy scripts/03_make_splits.py trước.")
    recs = build_records(sorted(sm), sm)
    path = save_records(recs)
    print(f"{len(recs)} bản ghi -> {path}")
    n_valid = {f: sum(r["meas_valid"].get(f, False) for r in recs) for f in ("HR", "PR", "QRS", "QTc", "AXIS")}
    print(f"số ECG có số đo hợp lệ theo trường: {n_valid}")

    header("Số ECG đủ điều kiện cho từng loại lỗi")
    cov = type_coverage(load_records())
    PATHS.tables_dir.mkdir(parents=True, exist_ok=True)
    cov.to_csv(PATHS.tables_dir / "ecgerr_type_coverage.csv", index=False)
    show(cov)


if __name__ == "__main__":
    main()
