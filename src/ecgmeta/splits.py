"""Data splits (mục 4.1). Every list is saved under splits/ and committed before any metric runs.

splits/dev.csv, splits/heldout.csv      base pool (~2.000 ECG, fold 9-10), 50/50 by patient
splits/e7.csv, splits/e7_swap.csv       1.000 ECG fold 10 (none seen by the report generators in training,
                                        RULES.md decision 24) + fixed other-patient pairing
splits/e9.csv                           100 ECG of E7 in the held-out half
splits/mimic_dev.csv, mimic_heldout.csv ~1.000 MIMIC records, 50/50 by subject_id
splits/e8.csv                           pool ECGs whose original PTB-XL report is German
splits/eval5000.csv                     5.000 held-out triples for E5 + E6 (after ECGErr is built)
splits/dev_tuning.csv                   ~1.000 dev-ECG ∩ dev-error-type triples (ECGJudge tuning)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from .config import MEAS_FIELDS, PATHS, REPO_ROOT, experiments

SPLIT_COLS = ["ecg_id", "patient_id", "superclass", "strat_fold"]


def _save(df: pd.DataFrame, name: str) -> None:
    PATHS.splits_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(PATHS.splits_dir / name, index=False)


def _save_derived(df: pd.DataFrame, name: str) -> None:
    """Write a derived subset list (eval5000, dev_tuning) once. These lists are drawn after the rules-frozen tag by
    frozen code and seeds; an existing list is never overwritten with different content (a different draw means the
    triples or the code changed: re-freeze per RULES §16 instead)."""
    p = PATHS.splits_dir / name
    if p.exists():
        old = pd.read_csv(p)
        if list(old.columns) != list(df.columns) or set(old["triple_id"]) != set(df["triple_id"]):
            raise RuntimeError(f"splits/{name} đã có và khác lần rút mới: không ghi đè (xem RULES.md mục 16)")
        return
    _save(df, name)


def load_split(name: str) -> pd.DataFrame:
    return pd.read_csv(PATHS.splits_dir / (name if name.endswith(".csv") else f"{name}.csv"))


def split_map() -> dict[int, str]:
    out = {}
    for name, lab in (("dev.csv", "dev"), ("heldout.csv", "heldout")):
        p = PATHS.splits_dir / name
        if p.exists():
            for e in pd.read_csv(p)["ecg_id"]:
                out[int(e)] = lab
    return out


def candidate_pool(db: pd.DataFrame, meas: pd.DataFrame, statements: pd.DataFrame) -> pd.DataFrame:
    """Fold 9-10 ECGs with SCP codes and >= 1 measurement field that agrees (per field)."""
    from .data.ptbxl import main_superclass

    cfg = experiments()["pool"]
    f = db[db["strat_fold"].isin(cfg["folds"])].copy()
    f["superclass"] = f["scp_codes"].apply(lambda d: main_superclass(d, statements))
    f = f[f["superclass"].isin(cfg["superclasses"]) & f["scp_codes"].map(len).gt(0)]
    if cfg.get("require_any_valid_measurement", True):
        valid_cols = [f"{x}_valid" for x in MEAS_FIELDS if f"{x}_valid" in meas.columns]
        anyvalid = meas.reindex(f.index)[valid_cols].fillna(False).astype(bool).any(axis=1)
        f = f[anyvalid]
    return f


def make_pool_and_split(db: pd.DataFrame, meas: pd.DataFrame, statements: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    cfg = experiments()["pool"]
    seed = int(experiments()["seeds"]["split"])
    cand = candidate_pool(db, meas, statements)
    parts = []
    for sc in cfg["superclasses"]:
        g = cand[cand["superclass"] == sc]
        parts.append(g.sample(n=min(cfg["per_superclass"], len(g)), random_state=seed))
    pool = pd.concat(parts).sort_index()
    pool = pool.reset_index().rename(columns={"index": "ecg_id"})
    sgkf = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=seed)
    dev_idx, ho_idx = next(sgkf.split(pool, pool["superclass"], groups=pool["patient_id"]))
    dev, ho = pool.iloc[dev_idx][SPLIT_COLS], pool.iloc[ho_idx][SPLIT_COLS]
    overlap = set(dev["patient_id"]) & set(ho["patient_id"])
    assert not overlap, f"patient leakage between dev and held-out: {sorted(overlap)[:10]}"
    _save(dev.sort_values("ecg_id"), "dev.csv")
    _save(ho.sort_values("ecg_id"), "heldout.csv")
    return dev, ho


def seen_by_generators() -> set[int]:
    """PTB-XL ecg_ids in the report generators' training data (ECGInstruct; scripts/02b_ecginstruct_overlap.py),
    kept out of E7/E9 together with every other ECG of the same patients (RULES.md decision 24).
    Empty when e7.exclude_seen_by_generators is null."""
    rel = experiments()["e7"].get("exclude_seen_by_generators")
    if not rel:
        return set()
    p = REPO_ROOT / rel
    if not p.exists():
        raise FileNotFoundError(f"{rel} is missing: python -I scripts/02b_ecginstruct_overlap.py")
    return set(pd.read_csv(p)["ecg_id"].astype(int))


def make_e7_e9(db: pd.DataFrame, statements: pd.DataFrame, dev: pd.DataFrame, ho: pd.DataFrame) -> dict[str, pd.DataFrame]:
    from .data.ptbxl import main_superclass

    e7cfg, e9cfg = experiments()["e7"], experiments()["e9"]
    seed = int(experiments()["seeds"]["split"])
    seen = seen_by_generators()
    # patient level: an ECG is also out when the generators saw another ECG of the same patient
    seen_patients = set(db.loc[db.index.isin(seen), "patient_id"])
    seen = seen | set(db.index[db["patient_id"].isin(seen_patients)])
    pool = pd.concat([dev.assign(split="dev"), ho.assign(split="heldout")])
    fold = pool[(pool["strat_fold"] == e7cfg["fold"]) & ~pool["ecg_id"].isin(seen)]
    n = e7cfg["n_ecg"]
    if len(fold) >= n:
        e7 = fold.sample(n=n, random_state=seed)
    else:  # top up from fold-10 ECGs outside the pool
        extra = db[(db["strat_fold"] == e7cfg["fold"]) & (~db.index.isin(pool["ecg_id"])) & (~db.index.isin(seen))].copy()
        extra["superclass"] = extra["scp_codes"].apply(lambda d: main_superclass(d, statements))
        extra = extra.reset_index().rename(columns={"index": "ecg_id"})
        extra["split"] = "none"
        e7 = pd.concat([fold, extra.sample(n=min(n - len(fold), len(extra)), random_state=seed)[SPLIT_COLS + ["split"]]])
    e7 = e7.sort_values("ecg_id")
    # E9: 100 of E7 in the held-out half, stratified by superclass
    cand = e7[e7["split"] == "heldout"]
    per = max(1, e9cfg["n_ecg"] // max(1, cand["superclass"].nunique()))
    e9 = (cand.groupby("superclass", group_keys=False).apply(lambda g: g.sample(n=min(per, len(g)), random_state=seed)))
    if len(e9) < e9cfg["n_ecg"]:
        rest = cand[~cand["ecg_id"].isin(e9["ecg_id"])]
        e9 = pd.concat([e9, rest.sample(n=min(e9cfg["n_ecg"] - len(e9), len(rest)), random_state=seed)])
    e9 = e9.head(e9cfg["n_ecg"]).sort_values("ecg_id")
    # swap: each E7 ECG paired with an E7 ECG of another patient (fixed seed)
    rng = np.random.default_rng(int(experiments()["seeds"]["e7_swap"]))
    ids, pats = e7["ecg_id"].to_numpy(), e7["patient_id"].to_numpy()
    for _ in range(1000):
        perm = rng.permutation(len(ids))
        if not np.any(pats[perm] == pats):
            break
    else:  # pragma: no cover
        raise RuntimeError("could not build an other-patient derangement")
    swap = pd.DataFrame({"ecg_id": ids, "patient_id": pats, "swap_ecg_id": ids[perm], "swap_patient_id": pats[perm]})
    assert not set(e7["ecg_id"]) & seen, "E7 contains ECGs seen by the report generators"
    _save(e7, "e7.csv")
    _save(e9, "e9.csv")
    _save(swap, "e7_swap.csv")
    return {"e7": e7, "e9": e9, "e7_swap": swap}


def make_mimic_splits(mm: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """~1.000 MIMIC records with valid machine measurements, 50/50 dev/held-out by subject_id."""
    cfg = experiments()["mimic"]
    seed = int(experiments()["seeds"]["split"])
    need = ["QRS_valid", "HR_valid"]
    ok = mm[mm[need].all(axis=1) & mm["machine_report"].str.len().gt(0)]
    # one record per subject so the split by subject is trivially clean
    ok = ok.sample(frac=1.0, random_state=seed).drop_duplicates("subject_id")
    sel = ok.head(cfg["n_records"])
    subj = sel["subject_id"].unique()
    rng = np.random.default_rng(seed)
    rng.shuffle(subj)
    dev_s = set(subj[: len(subj) // 2])
    dev = sel[sel["subject_id"].isin(dev_s)][["study_id", "subject_id"]]
    ho = sel[~sel["subject_id"].isin(dev_s)][["study_id", "subject_id"]]
    assert not (set(dev["subject_id"]) & set(ho["subject_id"]))
    _save(dev.sort_values("study_id"), "mimic_dev.csv")
    _save(ho.sort_values("study_id"), "mimic_heldout.csv")
    return dev, ho


def make_e8(db: pd.DataFrame, dev: pd.DataFrame, ho: pd.DataFrame) -> pd.DataFrame:
    from .ecgerr.bank import detect_language

    thr = experiments()["e8"]["min_german_confidence"]
    pool = pd.concat([dev.assign(split="dev"), ho.assign(split="heldout")])
    rows = []
    for r in pool.itertuples(index=False):
        if bool(db.at[r.ecg_id, "report_truncated"]):
            continue        # R_de cut at 255 characters is not "the same content" as R_en (RULES 14.10)
        rep = db.at[r.ecg_id, "report"]      # cleaned: no annotator "Edit:" note
        lang, prob = detect_language(rep if isinstance(rep, str) else "")
        if lang == "de" and prob >= thr:
            rows.append({"ecg_id": r.ecg_id, "patient_id": r.patient_id, "split": r.split, "lang_prob": round(prob, 3)})
    e8 = pd.DataFrame(rows).sort_values("ecg_id")
    _save(e8, "e8.csv")
    return e8


def make_eval_set(triples: pd.DataFrame) -> pd.DataFrame:
    """5.000 held-out-ECG triples, stratified by error type x realization (E5 and E6 share it)."""
    cfg = experiments()["eval_set"]
    seed = int(experiments()["seeds"]["e5_sample"])
    ho = triples[triples["split"] == "heldout"]
    cells = ho.groupby(cfg["stratify"])
    per = int(np.ceil(cfg["n"] / max(1, cells.ngroups)))
    parts = [g.sample(n=min(per, len(g)), random_state=seed) for _, g in cells]
    ev = pd.concat(parts)
    if len(ev) > cfg["n"]:
        ev = ev.sample(n=cfg["n"], random_state=seed)
    ev = ev[["triple_id", "ecg_id", "error_type", "error_split", "realization"]].sort_values("triple_id")
    _save_derived(ev, "eval5000.csv")
    return ev


def make_dev_tuning_set(triples: pd.DataFrame) -> pd.DataFrame:
    from .guard import tuning_mask

    n = experiments()["dev_tuning"]["n"]
    seed = int(experiments()["seeds"]["e5_sample"])
    dv = triples[tuning_mask(triples)]
    per = int(np.ceil(n / max(1, dv["error_type"].nunique() * dv["realization"].nunique())))
    parts = [g.sample(n=min(per, len(g)), random_state=seed) for _, g in dv.groupby(["error_type", "realization"])]
    out = pd.concat(parts) if parts else dv.head(0)
    out = out[["triple_id", "ecg_id", "error_type", "error_split", "realization"]].sort_values("triple_id")
    _save_derived(out, "dev_tuning.csv")
    return out
