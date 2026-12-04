"""Mục 5.3(b): ngân hàng câu thật cho từng mã SCP.

Nguồn: cột `report` PTB-XL (chỉ tiếng Anh, chỉ ECG fold 1-8 ngoài tập gốc) + phát biểu 12SL (nếu tệp có câu chữ).
Chỉ giữ câu mà bộ kiểm tra A tìm ra đúng một mã, không có số đo, phần còn lại chỉ gồm từ trung tính và không có
cụm hàm ý tần số (RULES.md mục 14, quyết định 19, 20). Lọc tay 5-10 câu mỗi mã:

    python scripts/06_build_bank.py                 # dựng ecgerr/bank.parquet + annotations/bank_review.csv
    # mở annotations/bank_review.csv, điền cột keep = 1/0
    python scripts/06_build_bank.py --summary       # xem số câu mỗi mã sau khi áp phần lọc tay
"""
from __future__ import annotations

import argparse

import pandas as pd
from _common import header, show

from ecgmeta.config import PATHS
from ecgmeta.data import ptbxl
from ecgmeta.ecgerr import bank as B
from ecgmeta.splits import split_map


def summary() -> None:
    p = PATHS.ecgerr_dir / "bank.parquet"
    if not p.exists():
        raise SystemExit("chưa có ecgerr/bank.parquet")
    raw = pd.read_parquet(p)
    kept = B.apply_review(raw)
    tab = (kept.groupby("code").agg(n_sentences=("sentence", "size"), n_definite_pos=(
        "negated", lambda s: int((~s.astype(bool)).sum()))).reset_index())
    header(f"Ngân hàng câu: {len(kept)} câu (trước lọc tay {len(raw)}), {tab['code'].nunique()} mã")
    show(tab.sort_values("n_sentences"), n=80)
    from ecgmeta.ecgerr.lexicon import get_lexicon

    none = sorted(set(get_lexicon().codes) - set(tab["code"]))
    print(f"{len(none)} mã không có câu nào trong ngân hàng (dùng template khi hiện thực hóa): {', '.join(none)}")
    PATHS.tables_dir.mkdir(parents=True, exist_ok=True)
    tab.to_csv(PATHS.tables_dir / "bank_per_code.csv", index=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--per-code-review", type=int, default=10)
    args = ap.parse_args()
    if args.summary:
        summary()
        return
    pool = set(split_map())
    if not pool:
        raise SystemExit("Chưa có splits/: chạy scripts/03_make_splits.py trước (ngân hàng phải loại tập gốc).")
    db = ptbxl.load_database()
    bank = B.build_bank(db, pool)
    if bank.empty:
        raise SystemExit("Ngân hàng rỗng: kiểm tra cột report / langdetect.")
    B.save_bank(bank)
    rev = B.export_review(bank, per_code=args.per_code_review)
    print(f"{len(bank)} câu, {bank['code'].nunique()} mã -> ecgerr/bank.parquet; "
          f"{len(rev)} câu cần lọc tay -> annotations/bank_review.csv (cột keep = 1/0)")
    summary()


if __name__ == "__main__":
    main()
