"""Mục 4.1 (04/12 chiều): tập gốc ~2.000 ECG fold 9-10, chia dev / held-out 50/50 theo patient_id (phân tầng
siêu lớp), E7 (1.000 ECG fold 10) + E9 (100 ECG held-out) + ghép ECG bệnh nhân khác, MIMIC 50/50 theo
subject_id, danh sách E8 (báo cáo gốc tiếng Đức). Ghi splits/*.csv — commit trước khi chạy bất kỳ metric nào.

    python scripts/03_make_splits.py            # tất cả
    python scripts/03_make_splits.py --skip-mimic
"""
from __future__ import annotations

import argparse

import pandas as pd
from _common import header, show

from ecgmeta import splits
from ecgmeta.config import PATHS, experiments
from ecgmeta.data import ptbxl, ptbxl_plus


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-mimic", action="store_true")
    ap.add_argument("--skip-e8", action="store_true", help="E8 cần langdetect")
    args = ap.parse_args()

    existing = sorted(p.name for p in PATHS.splits_dir.glob("*.csv")) if PATHS.splits_dir.exists() else []
    if existing:
        print(f"[cảnh báo] splits/ đã có {existing}: chạy lại sẽ GHI ĐÈ. Sau khi đã commit/tag rules-frozen thì không "
              "được chạy lại (guard sẽ báo nếu file đã commit bị sửa).")

    db = ptbxl.load_database()
    st = ptbxl.load_scp_statements()
    meas = ptbxl_plus.merged_measurements(db.index)

    header(f"Tập gốc + dev/held-out (seed {experiments()['seeds']['split']})")
    dev, ho = splits.make_pool_and_split(db, meas, st)
    tab = pd.concat([dev.assign(split="dev"), ho.assign(split="heldout")])
    show(tab.groupby(["superclass", "split"]).size().unstack(fill_value=0).reset_index())
    print(f"dev {len(dev)} ECG / {dev['patient_id'].nunique()} bệnh nhân; held-out {len(ho)} ECG / "
          f"{ho['patient_id'].nunique()} bệnh nhân; không bệnh nhân nào ở cả hai nửa (đã assert).")

    header("E7 / E9 / ghép bệnh nhân khác")
    e = splits.make_e7_e9(db, st, dev, ho)
    print(f"E7: {len(e['e7'])} ECG fold {experiments()['e7']['fold']} (split: {e['e7']['split'].value_counts().to_dict()})")
    print(f"E9: {len(e['e9'])} ECG (đều held-out: {bool((e['e9']['split'] == 'heldout').all())})")
    print(f"e7_swap: {len(e['e7_swap'])} cặp, khác bệnh nhân: {bool((e['e7_swap']['patient_id'] != e['e7_swap']['swap_patient_id']).all())}")

    if not args.skip_mimic:
        header("MIMIC-IV-ECG")
        from ecgmeta.data.mimic import derive_measurements

        try:
            mm = derive_measurements()
            md, mh = splits.make_mimic_splits(mm)
            print(f"MIMIC dev {len(md)} / held-out {len(mh)} bản ghi")
        except (FileNotFoundError, KeyError) as ex:
            print(f"bỏ qua MIMIC: {ex}")

    if not args.skip_e8:
        header("E8 (báo cáo gốc tiếng Đức trong tập gốc)")
        e8 = splits.make_e8(db, dev, ho)
        print(f"E8: {len(e8)} ECG ({e8['split'].value_counts().to_dict() if len(e8) else {}})")

    print("\nTiếp: viết RULES.md (đã có bản nháp), python scripts/04_freeze_rules.py")


if __name__ == "__main__":
    main()
