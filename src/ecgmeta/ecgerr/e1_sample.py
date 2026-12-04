"""E1 manual check (mục 5.9): 150-200 C- stratified by error type + 100 C+, shuffled, labels
hidden. Writes the reviewer sheet (no labels) and a private key file (labels)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import PATHS, experiments, taxonomy

SHEET_COLS = ["id", "R", "ung_vien", "loai_loi_duoc_khai_bao", "loi_dung_loai (co/khong)", "cau_tu_nhien (1-3)",
              "mau_thuan_noi_tai_khong_mong_muon (co/khong)", "noi_dung_lam_sang_giu_nguyen (C+) (co/khong)", "ghi_chu"]


def make_sheet(triples: pd.DataFrame, n_neg: int = 180, n_pos: int = 100) -> tuple[pd.DataFrame, pd.DataFrame]:
    seed = int(experiments()["seeds"]["e1_sample"])
    rng = np.random.default_rng(seed)
    types = sorted(triples["error_type"].unique())
    per = int(np.ceil(n_neg / len(types)))
    neg = (triples.groupby("error_type", group_keys=False)
           .apply(lambda g: g.sample(n=min(per, len(g)), random_state=seed)))
    neg = neg.sample(n=min(n_neg, len(neg)), random_state=seed)
    pos = triples[~triples["triple_id"].isin(neg["triple_id"])].sample(n=min(n_pos, len(triples)), random_state=seed + 1)
    names = {k: v["name_vi"] for k, v in taxonomy()["error_types"].items()}
    items = []
    for r in neg.itertuples(index=False):
        items.append({"triple_id": r.triple_id, "kind": "Cneg", "R": r.R, "text": r.Cneg, "error_type": r.error_type,
                      "realization": r.realization})
    for r in pos.itertuples(index=False):
        # C+ is shown with a *declared* error type too (the type of its triple), so the reviewer
        # cannot tell C+ from C- by the presence of a declared type.
        items.append({"triple_id": r.triple_id, "kind": "Cpos", "R": r.R, "text": r.Cpos, "error_type": r.error_type,
                      "realization": r.realization})
    df = pd.DataFrame(items).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    df["id"] = [f"E1-{i:04d}" for i in range(len(df))]
    sheet = pd.DataFrame({
        "id": df["id"], "R": df["R"], "ung_vien": df["text"],
        "loai_loi_duoc_khai_bao": df["error_type"].map(names),
    })
    for c in SHEET_COLS[4:]:
        sheet[c] = ""
    key = df[["id", "triple_id", "kind", "error_type", "realization"]]
    out = PATHS.annotations_dir
    (out / "private").mkdir(parents=True, exist_ok=True)
    sheet.to_csv(out / "E1_manual_check.csv", index=False, encoding="utf-8-sig")
    try:
        sheet.to_excel(out / "E1_manual_check.xlsx", index=False)
    except Exception:
        pass
    key.to_csv(out / "private" / "E1_key.csv", index=False)
    return sheet, key
