"""Mục 5: dựng ECGErr.

    python scripts/07_ecgerr.py pilot            # 5.7: ~500 bộ ba trên ECG DEV, đủ mọi loại lỗi (tag _pilot)
    python scripts/07_ecgerr.py full             # 5.8: ~30.000 bộ ba (template + ngân hàng câu; phần LLM chờ viết lại)
    #   🖥️ python scripts/07b_rewrite.py --role main ...; --role third_family ...
    python scripts/07_ecgerr.py finalize [--tag _pilot]   # kiểm tra A phần LLM -> triples / controls / multi / E1_retention
    python scripts/07_ecgerr.py mimic            # ECGErr-MIMIC (E4), tách riêng (ODbL)
    python scripts/07_ecgerr.py e8               # bộ E8 (tham chiếu Đức / Anh cùng nội dung)
    python scripts/07_ecgerr.py e1-sheet         # 5.9: bảng kiểm tra thủ công cho sinh viên y (ẩn nhãn)
    python scripts/07_ecgerr.py eval-sets        # splits/eval5000.csv (E5, E6) + splits/dev_tuning.csv (chỉnh ECGJudge)
    python scripts/07_ecgerr.py report [--tag]   # số bộ ba theo loại lỗi x cách hiện thực hóa; cảnh báo từng ô
    #                                              loại lỗi x split x cách hiện thực hóa < 500
"""
from __future__ import annotations

import argparse
import math

import pandas as pd
from _common import header, show

from ecgmeta.config import PATHS, all_error_types, experiments
from ecgmeta.data.structured import load_records
from ecgmeta.ecgerr import build as B


def _report(tag: str) -> None:
    cfg = experiments()["ecgerr"]
    p = PATHS.ecgerr_dir / f"triples{tag}.parquet"
    ret = PATHS.tables_dir / f"E1_retention{tag}.csv"
    gen = PATHS.ecgerr_dir / f"all_generated{tag}.parquet"
    r = None
    if ret.exists() and (not gen.exists() or ret.stat().st_mtime >= gen.stat().st_mtime):
        r = pd.read_csv(ret)
        header("Tỷ lệ giữ lại (kiểm tra A) theo loại lỗi x cách hiện thực hóa")
        show(r, n=80)
    elif gen.exists():
        # not finalized yet (LLM rewrite still on the GPU machine), or regenerated since: template + bank only.
        # LLM cells are reported as pending, never as 0 %.
        full = pd.read_parquet(gen)
        n_pend = int(full["kept"].isna().sum())
        r = B.retention_table(full)
        PATHS.tables_dir.mkdir(parents=True, exist_ok=True)
        r.to_csv(PATHS.tables_dir / f"E1_retention{tag}_partial.csv", index=False)
        header(f"Tỷ lệ giữ lại TẠM (template + ngân hàng câu); {n_pend} bộ ba LLM chờ viết lại trên máy GPU "
               f"-> outputs/tables/E1_retention{tag}_partial.csv")
        show(r, n=80)
    if r is not None:
        bad = r[r["retention"] < cfg["retention_min"]]
        if len(bad):
            print(f"\n[DỪNG] {len(bad)} ô < {cfg['retention_min']:.0%}: sửa template / luật nhất quán / prompt trên DEV "
                  "rồi chạy lại trước khi mở rộng (mục 5.7, 12):")
            show(bad[["error_type", "realization", "n_generated", "retention"]])
    if p.exists():
        t = pd.read_parquet(p, columns=["error_type", "realization", "ecg_id", "split", "error_detail"])
        header(f"{p.name}: {len(t)} bộ ba, {t['ecg_id'].nunique()} ECG gốc")
        tab = t.pivot_table(index="error_type", columns="realization", values="ecg_id", aggfunc="size", fill_value=0)
        tab["total"] = tab.sum(axis=1)
        tab["n_ecg"] = t.groupby("error_type")["ecg_id"].nunique()
        show(tab.reset_index())
        # ECGE-04: check each error type x split x realization cell (where D_p is computed), not the pooled total
        cells = B.cell_counts(t)
        short = cells[cells["below"]]
        if len(short) and not tag:
            print(f"\n[cảnh báo] {len(short)} ô (loại lỗi x split x cách hiện thực hóa) < {int(short['min_n'].iloc[0])} "
                  "bộ ba -> tăng max_variants_per_ecg_per_type / thêm mã đích, ghi số ECG gốc thật của loại đó (mục 5.8):")
            show(short.pivot_table(index=["error_type", "split"], columns="realization", values="n",
                                   fill_value=0).reset_index(), n=80)
        # ECGE-06: omission triples from the secondary codes (type-level fallback) are reported apart in E2
        tiers = t.loc[t["error_type"] == "omission", "error_detail"].map(B.omission_tier).fillna("?").value_counts()
        if len(tiers):
            print(f"\nbỏ sót theo tầng mã: {tiers.to_dict()}"
                  + (" -> có bộ ba từ mã phụ (omission_tier = secondary): E2 báo riêng ở E2_omission_tier"
                     if "secondary" in tiers.index else ""))
        missing = sorted(set(all_error_types()) - set(t["error_type"]))
        if missing:
            print(f"[cảnh báo] loại lỗi không có bộ ba nào: {missing}")


def cmd_generate(pilot: bool) -> None:
    cfg = experiments()["ecgerr"]
    recs = load_records()
    reals = list(cfg["realizations"])
    if pilot:
        recs = {k: v for k, v in recs.items() if v["split"] == "dev"}
        per_type = max(10, math.ceil(cfg["pilot_n"] / (len(all_error_types()) * len(reals))))
        tag = "_pilot"
    else:
        per_type, tag = int(cfg["structured_pairs_per_type"]), ""
    print(f"{len(recs)} ECG, {per_type} cặp cấu trúc mỗi loại lỗi, cách hiện thực hóa {reals}, tag '{tag}'")
    out = B.run_generation(recs, per_type, reals, tag=tag)
    n_pending = len(out["pending"])
    print(f"cặp cấu trúc: {len(out['pairs'])}; đã hiện thực hóa: {len(out['all'])}; chờ viết lại LLM: {n_pending}; "
          f"L0: {len(out['l0'])}")
    if n_pending:
        print(f"\n🖥️ Tiếp: python scripts/07b_rewrite.py --tag '{tag}' --role main --base-url http://localhost:8000/v1\n"
              f"        python scripts/07b_rewrite.py --tag '{tag}' --role third_family --base-url ...\n"
              f"   rồi: python scripts/07_ecgerr.py finalize --tag '{tag}'")
        _report(tag)
    else:
        B.finalize(tag)
        _report(tag)


def cmd_finalize(tag: str) -> None:
    pend = PATHS.ecgerr_dir / f"llm_pending{tag}.parquet"
    if pend.exists():
        m = B.merge_rewrites(pd.read_parquet(pend), PATHS.ecgerr_dir / "rewrites")
        done = int((m["Cpos"].notna() & m["Cneg"].notna()).sum())
        print(f"phần LLM: {done}/{len(m)} bộ ba đã viết lại đủ C+ và C- "
              f"(theo vai: {m.groupby('rewrite_role')['Cpos'].apply(lambda s: int(s.notna().sum())).to_dict()})")
    out = B.finalize(tag)
    print(f"giữ {len(out['kept'])} bộ ba; {len(out['controls'])} đối chứng; {len(out['multi'])} dòng nhiều lỗi")
    _report(tag)


def cmd_mimic() -> None:
    from ecgmeta.data.mimic import derive_measurements
    from ecgmeta.ecgerr import mimic_build

    dev = set(pd.read_csv(PATHS.splits_dir / "mimic_dev.csv")["study_id"])
    ho = set(pd.read_csv(PATHS.splits_dir / "mimic_heldout.csv")["study_id"])
    triples, l0 = mimic_build.build(derive_measurements(), dev, ho)
    header(f"ECGErr-MIMIC: {len(triples)} bộ ba giữ lại, {len(l0)} cặp L0 (lưu tách riêng, giấy phép ODbL)")
    if len(triples):
        show(triples.groupby(["field", "level", "split"]).size().reset_index(name="n"))


def cmd_e8() -> None:
    from ecgmeta.data import ptbxl
    from ecgmeta.ecgerr import e8_build

    e8 = pd.read_csv(PATHS.splits_dir / "e8.csv")
    out = e8_build.build(load_records(), e8, ptbxl.load_database())
    kept = out[out["kept"]] if len(out) else out
    print(f"E8: {len(out)} bộ ba, giữ {len(kept)} (kiểm tra A phía tiếng Anh); "
          "đọc tay mẫu phía tiếng Đức: annotations/e8_german_check.csv")


def cmd_e1_sheet() -> None:
    from ecgmeta.ecgerr.e1_sample import make_sheet

    t = pd.read_parquet(PATHS.ecgerr_dir / "triples.parquet")
    sheet, key = make_sheet(t)
    print(f"{len(sheet)} mục -> annotations/E1_manual_check.csv/.xlsx (khóa: annotations/private/E1_key.csv, "
          "không gửi cho người kiểm tra). Bản điền xong lưu tên annotations/E1_manual_check_filled.csv")


def cmd_eval_sets() -> None:
    from ecgmeta.splits import make_dev_tuning_set, make_eval_set

    t = pd.read_parquet(PATHS.ecgerr_dir / "triples.parquet")
    ev = make_eval_set(t)
    dv = make_dev_tuning_set(t)
    print(f"splits/eval5000.csv: {len(ev)} bộ ba held-out; splits/dev_tuning.csv: {len(dv)} bộ ba (ECG dev ∩ loại lỗi dev)")
    show(ev.groupby(["error_type", "realization"]).size().unstack(fill_value=0).reset_index())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pilot", "full", "finalize", "mimic", "e8", "e1-sheet", "eval-sets", "report"])
    ap.add_argument("--tag", default="", help="'_pilot' cho chạy thử")
    a = ap.parse_args()
    if a.cmd in ("pilot", "full"):
        cmd_generate(pilot=a.cmd == "pilot")
    elif a.cmd == "finalize":
        cmd_finalize(a.tag)
    elif a.cmd == "mimic":
        cmd_mimic()
    elif a.cmd == "e8":
        cmd_e8()
    elif a.cmd == "e1-sheet":
        cmd_e1_sheet()
    elif a.cmd == "eval-sets":
        cmd_eval_sets()
    else:
        _report(a.tag)


if __name__ == "__main__":
    main()
