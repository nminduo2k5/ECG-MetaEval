"""E8 set (mục 5.8): same content, two reference languages.

For each ECG in splits/e8.csv (original PTB-XL report is German):
    R_de  = original German report
    R_en  = English template from the same SCP codes (measurements only if configured; the German
            reports rarely state numbers, so by default both sides carry diagnoses only)
    Cpos  = English template, style B;  Cneg = Cpos + one diagnostic error (style B)
English side checked with checker A; a sample of the German side is read by hand
(annotations/e8_german_check.csv)."""
from __future__ import annotations

import json
import random
import zlib

import pandas as pd

from ..config import PATHS, error_split, experiments
from . import checker_a, render
from . import struct as S
from .errors import DIAGNOSTIC_FUNCS

E8_TYPES = ["rhythm_sub", "bbb_swap", "avb_grade", "mi_location", "omission", "fabrication", "negation", "certainty"]


def _seed(*parts) -> int:
    return zlib.crc32("|".join(map(str, parts)).encode()) ^ int(experiments()["seeds"]["styles"])


def build(records: dict[int, dict], e8: pd.DataFrame, db: pd.DataFrame, per_ecg: int = 3) -> pd.DataFrame:
    rng = random.Random(int(experiments()["seeds"]["ecgerr"]) + 8)
    with_meas = bool(experiments()["e8"]["include_measurements"])
    rows = []
    for r in e8.itertuples(index=False):
        rec = records.get(int(r.ecg_id))
        if rec is None:
            continue
        s = S.base_struct(rec, add_default_negative=False)
        if not with_meas:
            s["meas"] = {}
        uid0 = f"E8-{r.ecg_id}"
        sa, sb, R_en, cpos = render.render_pair_styles(s, _seed("A", uid0), _seed("B", uid0))
        R_de = str(db.at[int(r.ecg_id), "report"]).strip()
        variants = []
        for et in E8_TYPES:
            for sn, det in DIAGNOSTIC_FUNCS[et](s, rng)[:1]:
                variants.append((et, sn, det))
        rng.shuffle(variants)
        for k, (et, sn, det) in enumerate(variants[:per_ecg]):
            cneg = render.render(sn, sb)
            cr = checker_a.check_triple(R_en, cpos, cneg, s, sn)
            rows.append({"triple_id": f"{uid0}-{et}-{k}", "ecg_id": int(r.ecg_id), "patient_id": int(r.patient_id),
                         "split": r.split, "error_type": et, "error_split": error_split(et),
                         "severity": det["severity"], "R_en": R_en, "R_de": R_de, "Cpos": cpos, "Cneg": cneg,
                         "kept": cr.kept, "reject_reason": cr.reason, "error_detail": json.dumps(det)})
    df = pd.DataFrame(rows)
    df.to_parquet(PATHS.ecgerr_dir / "e8_pairs.parquet", index=False)
    # German-side manual check sheet (one row per ECG, 30 ECGs)
    sample = df.drop_duplicates("ecg_id").sample(n=min(30, df["ecg_id"].nunique()), random_state=1)
    sheet = sample[["ecg_id", "R_de", "R_en"]].copy()
    sheet["cung_noi_dung (co/khong)"] = ""
    sheet["ghi_chu"] = ""
    PATHS.annotations_dir.mkdir(parents=True, exist_ok=True)
    sheet.to_csv(PATHS.annotations_dir / "e8_german_check.csv", index=False, encoding="utf-8-sig")
    return df
