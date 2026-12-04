"""The three week-1 data checks (mục 3). Results go to outputs/tables/ and into RULES.md."""
from __future__ import annotations

import pandas as pd

from ..config import MEAS_FIELDS, PATHS, thresholds


def check1_measurements(db: pd.DataFrame, meas: pd.DataFrame, a: str = "12sl", b: str = "unig") -> pd.DataFrame:
    """Per field on fold 9-10: % ECG with a value (each algorithm), % agreeing within tolerance.
    Decision: field with < min_agreement agreeing is dropped from E4 (or single-algorithm)."""
    f910 = db[db["strat_fold"].isin([9, 10])].index
    m = meas.reindex(f910)
    tol = thresholds()["agreement_tolerances"]
    rows = []
    for f in MEAS_FIELDS:
        ca, cb = f"{f}_{a}", f"{f}_{b}"
        if ca not in m.columns:
            continue
        has_a, has_b = m[ca].notna(), m[cb].notna()
        both = has_a & has_b
        agree = both & ((m[ca] - m[cb]).abs() <= tol.get(f, float("inf")))
        rows.append({
            "field": f, "n_fold9_10": len(m),
            f"pct_has_{a}": round(100 * has_a.mean(), 1), f"pct_has_{b}": round(100 * has_b.mean(), 1),
            "pct_has_both": round(100 * both.mean(), 1),
            "pct_agree_of_all": round(100 * agree.mean(), 1),
            "pct_agree_of_both": round(100 * agree.sum() / max(1, both.sum()), 1),
            "tolerance": tol.get(f),
            "median_abs_diff": round(float((m[ca] - m[cb]).abs().median()), 1) if both.any() else None,
        })
    out = pd.DataFrame(rows)
    thr = 100 * thresholds()["min_agreement"]
    out["decision"] = out["pct_agree_of_all"].map(lambda p: "keep" if p >= thr else "DROP from E4 or single algorithm")
    out.to_csv(PATHS.tables_dir / "check1_measurements.csv", index=False)
    return out


def check2_language(db: pd.DataFrame) -> pd.DataFrame:
    from ..ecgerr.bank import detect_language

    langs = db["report"].fillna("").map(lambda t: detect_language(t)[0])
    rows = []
    for name, mask in (("all", slice(None)), ("fold9_10", db["strat_fold"].isin([9, 10]))):
        sub = langs[mask]
        vc = sub.value_counts(normalize=True)
        rows.append({"subset": name, "n": len(sub), "pct_de": round(100 * vc.get("de", 0), 1),
                     "pct_en": round(100 * vc.get("en", 0), 1),
                     "pct_other": round(100 * (1 - vc.get("de", 0) - vc.get("en", 0)), 1),
                     "top_other": ", ".join(f"{k}:{v:.3f}" for k, v in vc.drop(labels=["de", "en"], errors="ignore").head(5).items())})
    out = pd.DataFrame(rows)
    out.to_csv(PATHS.tables_dir / "check2_language.csv", index=False)
    pd.DataFrame({"ecg_id": db.index, "lang": langs.values}).to_csv(PATHS.tables_dir / "check2_language_per_ecg.csv", index=False)
    return out


CHECK3_TEMPLATE = """| Mô hình | Fold PTB-XL dùng để huấn luyện (trích dẫn) | Trang / mục | Đã thấy fold 10? | Định dạng đầu vào | Script vẽ ảnh |
|---|---|---|---|---|---|
| PULSE-7B | | | | ảnh / chuỗi | |
| GEM | | | | ảnh + chuỗi | |
| ECG-R1-8B | | | | | |
"""


def check3_template() -> str:
    """Kiểm tra 3 là việc đọc tài liệu; hàm này chỉ trả bảng để điền vào RULES.md."""
    return CHECK3_TEMPLATE
