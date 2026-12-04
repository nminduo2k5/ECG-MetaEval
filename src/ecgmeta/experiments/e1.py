"""E1 — validity of ECGErr (bảng T2): taxonomy + #triples + checker-A retention by error type x
realization; medical-student correctness with Wilson 95% CI."""
from __future__ import annotations

import pandas as pd

from ..config import PATHS, taxonomy
from ..ecgerr.build import retention_table
from ..stats.core import wilson
from .common import save_table

YES = {"co", "có", "yes", "y", "1", "true", "dung", "đúng"}


def t2_table() -> pd.DataFrame:
    allg = pd.read_parquet(PATHS.ecgerr_dir / "all_generated.parquet")
    ret = retention_table(allg)
    tax = taxonomy()["error_types"]
    ret["name_vi"] = ret["error_type"].map(lambda t: tax[t]["name_vi"])
    ret["family"] = ret["error_type"].map(lambda t: tax[t]["family"])
    pivot = ret.pivot_table(index=["error_type", "name_vi", "family", "error_split"], columns="realization",
                            values=["n_kept", "retention"]).reset_index()
    pivot.columns = ["_".join(c for c in col if c) for col in pivot.columns]
    save_table(ret, "E1_T2_long")
    save_table(pivot, "E1_T2")
    return pivot


def manual_check(filled_csv: str | None = None) -> pd.DataFrame:
    """Read the reviewer sheet (annotations/E1_manual_check_filled.csv) + private key -> Wilson CIs."""
    sheet = pd.read_csv(filled_csv or (PATHS.annotations_dir / "E1_manual_check_filled.csv"))
    key = pd.read_csv(PATHS.annotations_dir / "private" / "E1_key.csv")
    d = sheet.merge(key, on="id")

    def yes(x) -> bool:
        return str(x).strip().lower() in YES

    rows = []
    neg = d[d["kind"] == "Cneg"]
    pos = d[d["kind"] == "Cpos"]
    for name, sub, col in (
        ("C-: lỗi đúng loại", neg, "loi_dung_loai (co/khong)"),
        ("C-: không mâu thuẫn ngoài ý muốn", neg, "mau_thuan_noi_tai_khong_mong_muon (co/khong)"),
        ("C+: nội dung lâm sàng giữ nguyên", pos, "noi_dung_lam_sang_giu_nguyen (C+) (co/khong)"),
    ):
        vals = sub[col].dropna()
        k = int(vals.map(yes).sum())
        if "không mâu thuẫn" in name:
            k = int((~vals.map(yes)).sum())
        p, lo, hi = wilson(k, len(vals))
        rows.append({"check": name, "k": k, "n": len(vals), "rate": p, "wilson_lo": lo, "wilson_hi": hi})
    nat = pd.to_numeric(d["cau_tu_nhien (1-3)"], errors="coerce")
    rows.append({"check": "Câu tự nhiên (trung bình 1-3)", "k": None, "n": int(nat.notna().sum()), "rate": float(nat.mean()),
                 "wilson_lo": None, "wilson_hi": None})
    by_type = []
    for et, g in neg.groupby("error_type"):
        vals = g["loi_dung_loai (co/khong)"].dropna()
        p, lo, hi = wilson(int(vals.map(yes).sum()), len(vals))
        by_type.append({"error_type": et, "n": len(vals), "rate": p, "wilson_lo": lo, "wilson_hi": hi})
    out = pd.DataFrame(rows)
    save_table(out, "E1_manual")
    save_table(pd.DataFrame(by_type), "E1_manual_by_type")
    return out


def run() -> dict:
    out = {"T2": t2_table()}
    if (PATHS.annotations_dir / "E1_manual_check_filled.csv").exists():
        out["manual"] = manual_check()
    return out
