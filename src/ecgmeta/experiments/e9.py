"""E9 — validation on real errors (RQ8, RQ5), bảng T7. 100 ECG x 3 models = 300 reports (E7, real).

Annotation (medical student): for each original SCP code of the ECG: dung / bo_sot / sai_vung / sai_muc;
fabricated findings listed. Measurement deviations are scored AUTOMATICALLY (3 levels vs PTB-XL+).
Second annotator: 60 reports (20%) -> Cohen's kappa. Weighted real errors per report (RULES.md weights).
tau_real = Kendall(metric score, weighted errors) (more negative = better). Rank metrics by |tau_real| and
by D_p on ECGErr -> Kendall between the rankings (H8: >= 0.6). Rank the 3 models by each metric and
backbone (H5: does any pair of models swap?)."""
from __future__ import annotations

import itertools
import json

import numpy as np
import pandas as pd

from ..config import PATHS, experiments, severity_weight
from ..data.structured import load_records
from ..ecgerr import measure_regex
from ..judges.aggregate import measurement_errors, severity_of
from ..stats.core import cohen_kappa, dp_ci, kendall_tau_b
from .common import _pairs_cached, available_metrics, display, metric_scores, save_table, triple_scores

LABELS = {"dung": None, "bo_sot": "omission", "sai_vung": "mi_location", "sai_muc": "avb_grade"}
SHEET_FIXED = ["report_id", "mo_hinh", "ecg_id", "danh_sach_ma_goc", "van_ban_bao_cao"]


# ---------------------------------------------------------------- sheets
def make_sheets() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Annotation sheet for the 300 reports (model names hidden as A/B/C) + 20% second-annotator sheet."""
    seed = int(experiments()["seeds"]["e9_sample"])
    rep = pd.read_parquet(PATHS.generation_dir / "reports.parquet")
    e9 = set(pd.read_csv(PATHS.splits_dir / "e9.csv")["ecg_id"])
    rep = rep[(rep["condition"] == "real") & rep["ecg_id"].isin(e9)].copy()
    models_ = sorted(rep["model"].unique())
    rng = np.random.default_rng(seed)
    letters = list("ABC")[: len(models_)]
    rng.shuffle(letters)
    mapping = dict(zip(models_, letters))
    records = load_records()
    rep["report_id"] = [f"E9-{i:03d}" for i in rng.permutation(len(rep))]
    rep["mo_hinh"] = rep["model"].map(mapping)
    rep["danh_sach_ma_goc"] = rep["ecg_id"].map(lambda e: ", ".join(s["code"] for s in records[int(e)]["scp"]))
    rep["van_ban_bao_cao"] = rep["text"]
    sheet = rep[SHEET_FIXED].sort_values("report_id").copy()
    sheet["danh_gia_tung_ma_goc (MA=dung|bo_sot|sai_vung|sai_muc; ...)"] = ""
    sheet["phat_hien_bia (liet_ke, cach nhau ;)"] = ""
    sheet["ghi_chu"] = ""
    out = PATHS.annotations_dir
    (out / "private").mkdir(parents=True, exist_ok=True)
    sheet.to_csv(out / "E9_annotation.csv", index=False, encoding="utf-8-sig")
    frac = experiments()["e9"]["second_annotator_fraction"]
    second = sheet.groupby("mo_hinh", group_keys=False).apply(lambda g: g.sample(frac=frac, random_state=seed))
    second.to_csv(out / "E9_annotation_second.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(list(mapping.items()), columns=["model", "letter"]).to_csv(out / "private" / "E9_model_key.csv", index=False)
    rep[["report_id", "model", "ecg_id"]].to_csv(out / "private" / "E9_report_key.csv", index=False)
    return sheet, second


# ---------------------------------------------------------------- parsing annotations
def parse_codes_cell(cell: str) -> dict[str, str]:
    out = {}
    for part in str(cell or "").replace(",", ";").split(";"):
        if "=" in part:
            k, v = part.split("=", 1)
            out[k.strip()] = v.strip().lower()
    return out


def report_errors(row: pd.Series, records: dict, rep_text: str) -> list[dict]:
    errs = []
    codes_col = next(c for c in row.index if str(c).startswith("danh_gia_tung_ma_goc"))
    fab_col = next(c for c in row.index if str(c).startswith("phat_hien_bia"))
    for code, lab in parse_codes_cell(row[codes_col]).items():
        et = LABELS.get(lab)
        if et:
            errs.append({"type": et, "code": code})
    fab = [x.strip() for x in str(row[fab_col] or "").split(";") if x.strip() and x.strip().lower() != "nan"]
    errs += [{"type": "fabrication", "code": f} for f in fab]
    # automatic measurement errors vs PTB-XL+ (3 levels)
    rec = records[int(row["ecg_id"])]
    ref = {f: v for f, v in rec["meas"].items() if rec["meas_valid"].get(f)}
    cand, _ = measure_regex.extract_dict(rep_text)
    errs += measurement_errors(ref, cand, rec.get("sex"))
    return errs


def weighted_errors(errs: list[dict]) -> float:
    return float(sum(severity_weight(severity_of(e)) for e in errs))


def load_annotations() -> pd.DataFrame:
    out = PATHS.annotations_dir
    sheet = pd.read_csv(out / "E9_annotation_filled.csv")
    key = pd.read_csv(out / "private" / "E9_report_key.csv")
    rep = pd.read_parquet(PATHS.generation_dir / "reports.parquet")
    rep = rep[rep["condition"] == "real"][["ecg_id", "model", "text", "reference"]]
    d = sheet.merge(key, on=["report_id", "ecg_id"]).merge(rep, on=["ecg_id", "model"])
    records = load_records()
    d["errors"] = [report_errors(r, records, r["text"]) for _, r in d.iterrows()]
    d["weighted_errors"] = d["errors"].map(weighted_errors)
    d["n_errors"] = d["errors"].map(len)
    return d


def kappa_second() -> dict:
    out = PATHS.annotations_dir
    a = pd.read_csv(out / "E9_annotation_filled.csv")
    b = pd.read_csv(out / "E9_annotation_second_filled.csv")
    m = a.merge(b, on="report_id", suffixes=("_1", "_2"))
    la, lb = [], []
    col = [c for c in a.columns if c.startswith("danh_gia_tung_ma_goc")][0]
    for _, r in m.iterrows():
        c1, c2 = parse_codes_cell(r[f"{col}_1"]), parse_codes_cell(r[f"{col}_2"])
        for code in sorted(set(c1) | set(c2)):
            la.append(c1.get(code, "dung"))
            lb.append(c2.get(code, "dung"))
    return {"n_reports": len(m), "n_code_judgements": len(la), "cohen_kappa": cohen_kappa(la, lb) if la else np.nan}


# ---------------------------------------------------------------- analysis
def run(metrics: list[str] | None = None) -> dict:
    metrics = metrics or available_metrics()
    d = load_annotations()
    p = _pairs_cached()
    e7 = p[(p["dataset"] == "e7")].copy()
    e7[["model", "condition"]] = e7["which"].str.split("|", n=1, expand=True)
    e7 = e7[e7["condition"] == "real"][["ecg_id", "model", "pair_key"]]
    d = d.merge(e7, on=["ecg_id", "model"], how="left")
    tau_rows, rank_rows = [], []
    for m in metrics:
        sc = metric_scores(m)[["pair_key", "score"]]
        x = d.merge(sc, on="pair_key", how="left")
        t, pv = kendall_tau_b(x["score"], x["weighted_errors"])
        ts = triple_scores(m)
        dp = dp_ci(ts[ts["split"] == "heldout"])["dp"]
        tau_rows.append({"metric": display(m), "tau_real": t, "p": pv, "dp_ecgerr": dp, "n": int(x["score"].notna().sum())})
        means = x.groupby("model")["score"].mean().sort_values(ascending=False)
        rank_rows.append({"metric": display(m), "ranking": " > ".join(means.index), **{f"mean_{k}": v for k, v in means.items()}})
    tau = pd.DataFrame(tau_rows)
    tau["abs_tau_real"] = -tau["tau_real"]  # more negative tau = better metric
    r1 = tau["abs_tau_real"].rank(ascending=False)
    r2 = tau["dp_ecgerr"].rank(ascending=False)
    h8_t, h8_p = kendall_tau_b(r1, r2)
    rankings = pd.DataFrame(rank_rows)
    flips = set()
    for a, b in itertools.combinations(rankings["ranking"].dropna(), 2):
        oa, ob = a.split(" > "), b.split(" > ")
        for m1, m2 in itertools.combinations(oa, 2):
            if m1 in ob and m2 in ob and (oa.index(m1) < oa.index(m2)) != (ob.index(m1) < ob.index(m2)):
                flips.add(tuple(sorted((m1, m2))))
    summary = {"H8_kendall_rank_tau": h8_t, "H8_p": h8_p, "H8_supported": bool(h8_t >= 0.6) if h8_t == h8_t else None,
               "H5_model_pairs_that_swap": json.dumps(sorted(flips)), "H5_supported": bool(flips)}
    try:
        summary.update(kappa_second())
    except FileNotFoundError:
        pass
    out = {"E9_T7": tau, "E9_model_rankings": rankings, "E9_summary": pd.DataFrame([summary]),
           "E9_errors_per_model": d.groupby("model")[["weighted_errors", "n_errors"]].mean().reset_index()}
    for k, v in out.items():
        save_table(v, k)
    return out
