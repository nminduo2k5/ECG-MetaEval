"""Mục 2.3: tìm đúng tên cột số đo trong PTB-XL+ và cột của MIMIC-IV-ECG (trang PhysioNet không liệt kê).

    python scripts/01b_inspect_ptbxl_plus.py

In ra: các cột ứng viên cho HR/PR/QRS/QT/QTc/trục (từ features/feature_description.csv và header các tệp
đặc trưng), thử nạp theo configs/ptbxl_plus_columns.yaml, xem trước labels/12sl_statements.csv (có câu chữ
hay chỉ có mã), và từ điển cột MIMIC. Sửa configs/ptbxl_plus_columns.yaml rồi đặt `verified: true`.
"""
from __future__ import annotations

import pandas as pd
from _common import ROOT, header, show

from ecgmeta.config import PATHS, ptbxl_plus_columns
from ecgmeta.data import ptbxl_plus


def main() -> None:
    cfg = ptbxl_plus_columns()
    header("PTB-XL+ feature_description.csv")
    try:
        fd = ptbxl_plus.feature_description()
        print(f"{len(fd)} dòng; cột: {list(fd.columns)}")
        pat = "(?i)(hr|heart|rate|pr_|pq|qrs|qt|axis)"
        show(fd[fd.iloc[:, 0].astype(str).str.contains(pat)], n=80)
    except FileNotFoundError as e:
        print(f"[thiếu] {e}")

    header("Cột ứng viên theo trường")
    cands = ptbxl_plus.find_candidate_columns()
    rows = [{"field": f, "candidate": c} for f, cs in cands.items() for c in cs]
    if rows:
        PATHS.tables_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(PATHS.tables_dir / "ptbxl_plus_column_candidates.csv", index=False)
    for f, cs in cands.items():
        print(f"{f:5s}: {', '.join(cs[:15])}")

    header("Thử nạp theo configs/ptbxl_plus_columns.yaml")
    for algo in cfg["algorithms"]:
        try:
            df = ptbxl_plus.load_features(algo)
            print(f"{algo}: {len(df)} ECG; % có giá trị: " +
                  ", ".join(f"{c}={100 * df[c].notna().mean():.1f}" for c in df.columns))
        except (KeyError, FileNotFoundError) as e:
            print(f"{algo}: LỖI -> {str(e)[:400]}")

    header("labels/12sl_statements.csv (có câu chữ hay chỉ có mã?)")
    p = PATHS.ptbxl_plus_dir / cfg["statements"]["file"]
    if p.exists():
        st = pd.read_csv(p, nrows=10)
        print(f"cột: {list(st.columns)}")
        show(st, n=10)
    else:
        print(f"[thiếu] {p}")

    for key, rel in cfg["mapping"].items():
        header(f"{rel} (ánh xạ SNOMED: {key})")
        p = PATHS.ptbxl_plus_dir / rel
        if p.exists():
            m = pd.read_csv(p, nrows=10, encoding="utf-8-sig", on_bad_lines="skip")   # BOM + dòng lệch cột
            print(f"cột: {list(m.columns)}")
            show(m, n=10)
        else:
            print(f"[thiếu] {p}")

    header("MIMIC-IV-ECG machine_measurements_data_dictionary.csv")
    d = PATHS.mimic_dir / "machine_measurements_data_dictionary.csv"
    if d.exists():
        show(pd.read_csv(d), n=80)
    else:
        print(f"[thiếu] {d}")

    print(f"\nViệc tiếp: sửa {ROOT / 'configs' / 'ptbxl_plus_columns.yaml'} (cột số đo, statements.code_column/"
          "text_column), đối chiếu tên cột MIMIC trong src/ecgmeta/data/mimic.py (COLS), rồi đặt verified: true.")
    if not cfg.get("verified"):
        print("[CHƯA XÁC NHẬN] configs/ptbxl_plus_columns.yaml: verified = false")


if __name__ == "__main__":
    main()
