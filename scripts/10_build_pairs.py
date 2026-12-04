"""Gom mọi cặp (ứng viên, tham chiếu) mà các thực nghiệm cần vào outputs/pairs.parquet. Mỗi metric chấm mỗi
cặp duy nhất một lần (pair_key); chạy lại script này sau khi có thêm dữ liệu (MIMIC, E8, báo cáo E7).

    python scripts/10_build_pairs.py
"""
from __future__ import annotations

from _common import header, show

from ecgmeta.metrics.pairs import build_pair_index


def main() -> None:
    p = build_pair_index()
    header(f"outputs/pairs.parquet: {len(p)} dòng, {p['pair_key'].nunique()} cặp duy nhất")
    tab = p.groupby(["dataset", "split"], dropna=False).agg(rows=("pair_key", "size"), unique_pairs=("pair_key", "nunique"))
    show(tab.reset_index())
    # sanity (mục 13): C+ must never equal R in ECGErr
    e = p[(p["dataset"] == "ecgerr") & (p["which"] == "Cpos")]
    same = int((e["cand"] == e["ref"]).sum())
    print(f"\nKiểm tra: số bộ ba ECGErr có C+ == R: {same} (phải là 0)")
    if same:
        raise SystemExit("C+ == R ở một số bộ ba: lỗi sinh dữ liệu, sửa trước khi chạy metric.")


if __name__ == "__main__":
    main()
