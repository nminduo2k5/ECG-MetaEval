"""Global index of every (candidate, reference) pair any experiment needs. Metrics score each
unique pair once (pair_key = hash(candidate, reference)); experiments join scores back by key.

outputs/pairs.parquet columns:
    dataset, item_id, which, ecg_id, patient_id, split, error_type, error_split, realization, level,
    severity, cand, ref, ref_lang, pair_key
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..config import PATHS, experiments
from ..io_utils import pair_key

COLS = ["dataset", "item_id", "which", "ecg_id", "patient_id", "split", "error_type", "error_split", "realization",
        "level", "severity", "cand", "ref", "ref_lang"]


def _rows_from_triples(t: pd.DataFrame, dataset: str, id_col: str = "triple_id", ecg_col: str = "ecg_id",
                       patient_col: str = "patient_id", include_r_as_cpos: bool = False) -> list[dict]:
    rows = []
    for r in t.itertuples(index=False):
        base = {"dataset": dataset, "item_id": getattr(r, id_col), "ecg_id": getattr(r, ecg_col),
                "patient_id": getattr(r, patient_col, None), "split": r.split, "error_type": getattr(r, "error_type", None),
                "error_split": getattr(r, "error_split", None), "realization": getattr(r, "realization", None),
                "level": getattr(r, "level", None), "severity": getattr(r, "severity", None), "ref_lang": "en"}
        rows.append({**base, "which": "Cpos", "cand": r.Cpos, "ref": r.R})
        rows.append({**base, "which": "Cneg", "cand": r.Cneg, "ref": r.R})
        if include_r_as_cpos:
            rows.append({**base, "which": "R_as_Cpos", "cand": r.R, "ref": r.R})
    return rows


def build_pair_index(save: bool = True) -> pd.DataFrame:
    d = PATHS.ecgerr_dir
    rows: list[dict] = []
    if (d / "triples.parquet").exists():
        t = pd.read_parquet(d / "triples.parquet")
        rows += _rows_from_triples(t, "ecgerr", include_r_as_cpos=True)
        tri = t.set_index("triple_id")
        if (d / "controls.parquet").exists():
            c = pd.read_parquet(d / "controls.parquet")
            c = c[c["kept"]]
            for r in c.itertuples(index=False):
                tr = tri.loc[r.triple_id]
                rows.append({"dataset": "controls", "item_id": r.triple_id, "which": f"ctrl_{r.control_type}",
                             "ecg_id": tr["ecg_id"], "patient_id": tr["patient_id"], "split": tr["split"],
                             "error_type": tr["error_type"], "error_split": tr["error_split"],
                             "realization": tr["realization"], "level": None, "severity": None,
                             "cand": r.text, "ref": tr["R"], "ref_lang": "en"})
    if (d / "l0_pairs.parquet").exists():
        l0 = pd.read_parquet(d / "l0_pairs.parquet")
        l0 = l0[l0["kept"].eq(True)]
        for r in _rows_from_triples(l0, "l0"):
            if r["which"] == "Cneg":
                r["which"] = "L0"
            rows.append(r)
    if (d / "multi.parquet").exists():
        m = pd.read_parquet(d / "multi.parquet")
        m = m[m["chain_kept"].eq(True)]
        for chain_id, g in m.groupby("chain_id"):
            g0 = g.iloc[0]
            base = {"dataset": "multi", "item_id": chain_id, "ecg_id": g0["ecg_id"], "patient_id": g0["patient_id"],
                    "split": g0["split"], "error_type": None, "error_split": None, "realization": "template",
                    "level": None, "severity": None, "ref_lang": "en"}
            rows.append({**base, "which": "Cpos", "cand": g0["Cpos"], "ref": g0["R"]})
            for r in g.itertuples(index=False):
                rows.append({**base, "which": f"Cneg{r.k}", "cand": r.Cneg_k, "ref": r.R, "severity": r.severity_k})
    if (d / "mimic_triples.parquet").exists():
        mt = pd.read_parquet(d / "mimic_triples.parquet")
        rows += _rows_from_triples(mt, "mimic", ecg_col="study_id", patient_col="subject_id")
    if (d / "mimic_l0_pairs.parquet").exists():
        ml = pd.read_parquet(d / "mimic_l0_pairs.parquet")
        for r in _rows_from_triples(ml, "mimic_l0", ecg_col="study_id", patient_col="subject_id"):
            if r["which"] == "Cneg":
                r["which"] = "L0"
            rows.append(r)
    if (d / "e8_pairs.parquet").exists():
        e8 = pd.read_parquet(d / "e8_pairs.parquet")
        e8 = e8[e8["kept"]]
        for r in e8.itertuples(index=False):
            base = {"dataset": "e8", "item_id": r.triple_id, "ecg_id": r.ecg_id, "patient_id": r.patient_id,
                    "split": r.split, "error_type": r.error_type, "error_split": r.error_split,
                    "realization": "template", "level": None, "severity": r.severity}
            for which, cand in (("Cpos", r.Cpos), ("Cneg", r.Cneg)):
                rows.append({**base, "which": f"{which}_en", "cand": cand, "ref": r.R_en, "ref_lang": "en"})
                rows.append({**base, "which": f"{which}_de", "cand": cand, "ref": r.R_de, "ref_lang": "de"})
    gen = PATHS.generation_dir / "reports.parquet"
    if gen.exists():
        rows += _e7_rows(pd.read_parquet(gen))
    df = pd.DataFrame(rows, columns=COLS)
    df = df[df["cand"].notna() & df["ref"].notna()]
    df["pair_key"] = [pair_key(c, r) for c, r in zip(df["cand"], df["ref"])]
    if save:
        PATHS.outputs_dir.mkdir(parents=True, exist_ok=True)
        df.to_parquet(PATHS.outputs_dir / "pairs.parquet", index=False)
    return df


def _e7_rows(reports: pd.DataFrame) -> list[dict]:
    """reports.parquet: ecg_id, patient_id, split, model, condition, text, reference."""
    fixed = experiments()["e7"]["fixed_template"]
    rows = []
    for r in reports.itertuples(index=False):
        rows.append({"dataset": "e7", "item_id": f"{r.ecg_id}", "which": f"{r.model}|{r.condition}", "ecg_id": r.ecg_id,
                     "patient_id": r.patient_id, "split": r.split, "error_type": None, "error_split": None,
                     "realization": None, "level": None, "severity": None, "cand": r.text, "ref": r.reference, "ref_lang": "en"})
    for (eid, pid, split, ref) in reports[["ecg_id", "patient_id", "split", "reference"]].drop_duplicates("ecg_id").itertuples(index=False):
        rows.append({"dataset": "e7", "item_id": f"{eid}", "which": "fixed_template|fixed", "ecg_id": eid,
                     "patient_id": pid, "split": split, "error_type": None, "error_split": None, "realization": None,
                     "level": None, "severity": None, "cand": fixed, "ref": ref, "ref_lang": "en"})
    return rows


def load_pairs(datasets: list[str] | None = None, split: str | None = None, path: Path | None = None) -> pd.DataFrame:
    p = path or (PATHS.outputs_dir / "pairs.parquet")
    df = pd.read_parquet(p)
    if datasets:
        df = df[df["dataset"].isin(datasets)]
    if split:
        df = df[df["split"] == split]
    return df
