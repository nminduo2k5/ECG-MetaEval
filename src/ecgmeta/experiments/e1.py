"""E1 — validity of ECGErr (bảng T2): taxonomy + #triples + checker-A retention by error type x
realization; medical-student correctness with Wilson 95% CI.

T2 columns (đề cương TABLE 22): loại, cách cài, ví dụ, mức nghiêm trọng (and the alternative order), ngưỡng
(diagnostic threshold and L0 tolerance of the measurement fields), số bộ ba, dev hay held-out."""
from __future__ import annotations

import pandas as pd

from ..config import PATHS, taxonomy, thresholds
from ..ecgerr.build import retention_table
from ..stats.core import wilson
from .common import save_table

YES = {"co", "có", "yes", "y", "1", "true", "dung", "đúng"}


def _threshold_text(field: str) -> str:
    """'QRS ≥ 120 ms' style text for one field from thresholds.yaml (diagnostic_thresholds)."""
    th = thresholds()["diagnostic_thresholds"].get(field, {})
    unit = {"HR": "bpm", "AXIS": "°"}.get(field, "ms")
    parts = []
    if "lower" in th:
        parts.append(f"< {th['lower']}")
    if "upper" in th:
        parts.append(f"{'≥' if field == 'QRS' else '>'} {th['upper']}")
    txt = f"{field} {' hoặc '.join(parts)} {unit}".strip() if parts else ""
    if field == "QTc" and "upper_male" in th:
        txt += f" (phụ: nam ≥ {th['upper_male']}, nữ ≥ {th['upper_female']})"
    return txt


def taxonomy_columns(error_type: str) -> dict:
    """T2 columns copied from taxonomy.yaml (Bảng 13) and thresholds.yaml for one error type."""
    spec = taxonomy()["error_types"].get(error_type, {})
    fields = spec.get("fields") or []
    sev, alt = spec.get("severity"), spec.get("severity_alt")
    if sev == "by_level":
        ms = thresholds()["measurement_severity"]
        sev = f"theo mức: L0 {ms['L0']}, L1 {ms['L1']}, L2 {ms['L2']}" + (
            f"; QTc L2 > 500 ms: {ms['QTc_L2_above_500']}" if "QTc" in fields else "")
        alt = "theo mức" if alt == "by_level" else alt
    tol = thresholds()["tolerances"]
    return {"name_vi": spec.get("name_vi"), "group_vi": spec.get("group_vi"), "family": spec.get("family"),
            "how_vi": spec.get("how_vi"), "example": spec.get("example"), "severity": sev, "severity_alt": alt,
            "threshold": "; ".join(_threshold_text(f) for f in fields) or None,
            "l0_tolerance": "; ".join(f"{f} ±{tol[f]}" for f in fields if f in tol) or None}


def t2_table(allg: pd.DataFrame | None = None) -> pd.DataFrame:
    allg = pd.read_parquet(PATHS.ecgerr_dir / "all_generated.parquet") if allg is None else allg
    ret = retention_table(allg)
    meta = pd.DataFrame([{"error_type": t, **taxonomy_columns(t)} for t in ret["error_type"].unique()])
    ret = ret.merge(meta[["error_type", "name_vi", "family"]], on="error_type", how="left")
    pivot = ret.pivot_table(index=["error_type", "error_split"], columns="realization",
                            values=["n_kept", "retention"]).reset_index()
    pivot.columns = ["_".join(c for c in col if c) for col in pivot.columns]
    pivot["n_kept_total"] = pivot[[c for c in pivot.columns if c.startswith("n_kept_")]].sum(axis=1)
    pivot = meta.merge(pivot, on="error_type", how="right")
    lead = ["error_type", "group_vi", "name_vi", "family", "how_vi", "example", "severity", "severity_alt", "threshold",
            "l0_tolerance", "error_split", "n_kept_total"]
    pivot = pivot[lead + [c for c in pivot.columns if c not in lead]]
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
