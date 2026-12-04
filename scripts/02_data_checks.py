"""Mục 3 (04/12 sáng): ba kiểm tra dữ liệu của tuần đầu. Kết quả -> outputs/tables/check*.csv; dán bảng in ra
vào RULES.md (mục "Kết quả 3 kiểm tra dữ liệu").

    python scripts/02_data_checks.py            # kiểm tra 1 + 2 + mẫu bảng kiểm tra 3 + số đo MIMIC
    python scripts/02_data_checks.py --only 1
"""
from __future__ import annotations

import argparse

import pandas as pd
from _common import header, show

from ecgmeta.config import MEAS_FIELDS, PATHS, ptbxl_plus_columns, thresholds
from ecgmeta.checks import data_checks
from ecgmeta.data import ptbxl, ptbxl_plus


def check1(db: pd.DataFrame) -> None:
    header("Kiểm tra 1: PTB-XL+ có đủ số đo không (fold 9-10, 12SL vs Uni-G)")
    if not ptbxl_plus_columns().get("verified"):
        print("[cảnh báo] configs/ptbxl_plus_columns.yaml chưa verified: chạy scripts/01b_inspect_ptbxl_plus.py trước")
    a, b = ptbxl_plus_columns()["primary_pair"]
    meas = ptbxl_plus.merged_measurements(db.index)
    out = data_checks.check1_measurements(db, meas, a, b)
    show(out)
    drop = out[out["decision"] != "keep"]
    if len(drop):
        print(f"\n[QUYẾT ĐỊNH CẦN GHI] trường < {100 * thresholds()['min_agreement']:.0f}% khớp: {drop['field'].tolist()} "
              "-> bỏ khỏi E4 hoặc chỉ dùng một thuật toán; ghi vào RULES.md và báo thầy.")
    # bổ sung: so với ECGDeli nếu có (chỉ để tham khảo)
    try:
        d = ptbxl_plus.load_features("ecgdeli").reindex(db.index)
        f910 = db["strat_fold"].isin([9, 10])
        print("\nECGDeli (tham khảo): % có giá trị fold 9-10: " +
              ", ".join(f"{f}={100 * d.loc[f910, f].notna().mean():.1f}" for f in MEAS_FIELDS if f in d))
    except (KeyError, FileNotFoundError) as e:
        print(f"ECGDeli: bỏ qua ({str(e)[:120]})")


def check2(db: pd.DataFrame) -> None:
    header("Kiểm tra 2: tỷ lệ ngôn ngữ cột report (langdetect, seed 0)")
    out = data_checks.check2_language(db)
    show(out)
    print("Đề cương đang ghi ~71% Đức, 28% Anh (chưa đối chiếu): ghi số thật vào RULES.md.")


def check3() -> None:
    header("Kiểm tra 3: fold 10 có sạch với PULSE / GEM / ECG-R1 không (việc đọc tài liệu)")
    print(data_checks.check3_template())
    print("Điền bảng trên vào RULES.md (trích dẫn + số trang). Nếu mô hình đã thấy fold 10: ghi hạn chế, "
          "cân nhắc thay bằng MedGemma (configs/models.yaml report_generators).")


def mimic_fields() -> None:
    header("MIMIC-IV-ECG: trường nào tính được (cho E4-MIMIC)")
    try:
        from ecgmeta.data.mimic import derive_measurements

        mm = derive_measurements()
    except (FileNotFoundError, KeyError) as e:
        print(f"bỏ qua: {e}")
        return
    rows = [{"field": f, "pct_valid": round(100 * mm[f"{f}_valid"].mean(), 1),
             "median": round(float(mm[f].median()), 1)} for f in MEAS_FIELDS]
    rows.append({"field": "machine_report (không rỗng)", "pct_valid": round(100 * mm["machine_report"].str.len().gt(0).mean(), 1),
                 "median": None})
    out = pd.DataFrame(rows)
    out.to_csv(PATHS.tables_dir / "check_mimic_fields.csv", index=False)
    show(out)
    print("Nếu thiếu mốc P hoặc kết thúc T: chỉ làm E4-MIMIC cho QRS, nhịp tim, trục và ghi lại (mục 12).")


def snomed_bridge() -> None:
    header("Cầu nối SNOMED 12SL -> SCP (fold 1-8): bảng kiểm cho ngân hàng câu và nguồn (ii) của bộ trích B")
    from ecgmeta.data import snomed_bridge as sb
    from ecgmeta.ecgerr import checker_a

    try:
        br = sb.build_bridge()
    except (FileNotFoundError, KeyError) as e:
        print(f"bỏ qua: {e}")
        return
    t = br.table.copy()
    # Chẩn đoán độc lập (KHÔNG dùng làm nhãn): bộ kiểm tra A đọc FullText ra mã gì
    t["checker_a"] = [",".join(sorted(checker_a.parse(x.strip(" ,")).codes)) if x.strip(" ,") else ""
                      for x in t["full_text"]]
    t.to_csv(PATHS.tables_dir / "check_snomed_bridge.csv", index=False)
    used = t[t["n_fit_ecgs"] > 0]
    kind = used["label"].where(used["label"].isin([sb.UNKNOWN, sb.NO_SCP, sb.MODIFIER]), "mã SCP")
    summ = (used.assign(kind=kind).groupby("kind")
            .agg(n_acronyms=("acronym", "size"), n_occurrences=("n_fit_ecgs", "sum")).reset_index())
    summ["pct_occurrences"] = (100 * summ["n_occurrences"] / summ["n_occurrences"].sum()).round(1)
    show(summ)
    lab = used[~used["label"].isin([sb.UNKNOWN, sb.NO_SCP, sb.MODIFIER])]
    agree = (lab["label"] == lab["checker_a"]).mean()
    print(f"\n{len(lab)} mã 12SL có nhãn SCP; khớp đúng một mã với bộ kiểm tra A: {100 * agree:.1f}% "
          "(chỉ để kiểm, nhãn của B không lấy từ A)")
    show(used.sort_values("n_fit_ecgs", ascending=False)
         [["acronym", "full_text", "n_fit_ecgs", "label", "reason", "cooccurrence", "checker_a"]], n=40)
    from ecgmeta.data import ptbxl

    db = ptbxl.load_database()
    ids = db.index[db["strat_fold"] <= 8]
    samples, stats = sb.group_samples(ids, br)
    print(f"\nNguồn (ii) của B trên fold 1-8: {stats}")
    for txt, labs in samples[:8]:
        print(f"  {txt!r} -> {sorted(labs)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["1", "2", "3", "mimic", "bridge"], default=None)
    args = ap.parse_args()
    PATHS.tables_dir.mkdir(parents=True, exist_ok=True)
    db = ptbxl.load_database() if args.only in (None, "1", "2") else None
    if args.only in (None, "1"):
        check1(db)
    if args.only in (None, "2"):
        check2(db)
    if args.only in (None, "3"):
        check3()
    if args.only in (None, "mimic"):
        mimic_fields()
    if args.only in (None, "bridge"):
        snomed_bridge()


if __name__ == "__main__":
    main()
