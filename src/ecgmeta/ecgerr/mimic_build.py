"""ECGErr-MIMIC (mục 5.8, E4): the same L0/L1/L2 measurement-error code applied to ~1.000
MIMIC-IV-ECG records. R = the record's own machine report sentences + template measurement
sentences (style A); C+ = same machine sentences + measurement sentences in style B; C- = C+ with
one measurement changed. Kept SEPARATE from PTB-XL data (ODbL vs CC BY 4.0)."""
from __future__ import annotations

import json
import random
import zlib

import pandas as pd
from tqdm import tqdm

from ..config import PATHS, error_split, experiments
from . import checker_a, render
from .consistency import mimic_measurement_excluded
from .levels import generate_field

FIELDS = ["PR", "QRS", "QTc", "AXIS", "HR"]


def _seed(*parts) -> int:
    return zlib.crc32("|".join(map(str, parts)).encode()) ^ int(experiments()["seeds"]["styles"])


def build(mm: pd.DataFrame, dev_ids: set[int], ho_ids: set[int]) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = random.Random(int(experiments()["seeds"]["ecgerr"]) + 7)
    sel = mm[mm["study_id"].isin(dev_ids | ho_ids)].set_index("study_id")
    structs, reports = {}, {}
    for sid, r in sel.iterrows():
        meas = {f: int(round(r[f])) for f in FIELDS if bool(r.get(f"{f}_valid", False))}
        structs[int(sid)] = {"findings": [], "meas": meas, "sex": "U"}
        reports[int(sid)] = r["machine_report"]
    cfg = experiments()["ecgerr"]
    rows = []
    for field in FIELDS:
        sub = {k: s for k, s in structs.items() if field in s["meas"] and not mimic_measurement_excluded(reports[k], field)}
        for k, (sid, sn, det) in enumerate(generate_field(sub, field, rng, max_pairs_per_cell=40, n_l0=cfg["l0_pairs_per_field"])):
            s = structs[sid]
            uid = f"M{sid}-{field}-{det['level']}-{k}"
            sa, sb = render.Style.from_seed(_seed("A", uid)), render.Style.from_seed(_seed("B", uid))
            base = reports[sid].strip()
            R = (base + " " + render.render(s, sa)).strip()
            cpos = (base + " " + render.render(s, sb)).strip()
            cneg = (base + " " + render.render(sn, sb)).strip()
            cr = checker_a.check_triple(R, cpos, cneg, s, sn, meas_only=True)
            rows.append({
                "triple_id": uid, "study_id": sid, "subject_id": int(sel.at[sid, "subject_id"]),
                "split": "dev" if sid in dev_ids else "heldout", "error_type": det["error_type"],
                "error_split": error_split(det["error_type"]), "field": field, "level": det["level"],
                "severity": det["severity"], "delta": det["delta"], "pair_id": det["pair_id"],
                "direction": det["direction"], "crosses_threshold": det["crosses_threshold"],
                "realization": "template", "R": R, "Cpos": cpos, "Cneg": cneg,
                "s_pos": json.dumps(s), "s_neg": json.dumps(sn), "error_detail": json.dumps(det),
                "r_valid": cr.r_valid, "pos_kept": cr.pos_kept, "neg_kept": cr.neg_kept, "kept": cr.kept,
                "reject_reason": cr.reason,
            })
    df = pd.DataFrame(rows)
    triples = df[df["kept"] & df["level"].ne("L0")]
    l0 = df[df["kept"] & df["level"].eq("L0")]
    PATHS.ecgerr_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(PATHS.ecgerr_dir / "mimic_all_generated.parquet", index=False)
    triples.to_parquet(PATHS.ecgerr_dir / "mimic_triples.parquet", index=False)
    l0.to_parquet(PATHS.ecgerr_dir / "mimic_l0_pairs.parquet", index=False)
    return triples, l0
