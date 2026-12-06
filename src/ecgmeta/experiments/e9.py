"""E9 — validation on real errors (RQ8, RQ5), bảng T7. 100 ECG x 3 models = 300 reports (E7, real).

Annotation (medical student): for each original SCP code of the ECG: dung / bo_sot / sai_vung / sai_muc;
fabricated findings listed. Measurement deviations are scored AUTOMATICALLY (3 levels vs PTB-XL+).
Second annotator: 60 reports (20%) -> Cohen's kappa on the code judgements and on the presence of a fabricated
finding. Disagreements: annotations/E9_annotation_resolved.csv (adjudicated labels, same columns as the sheet)
overrides the first annotator for the reports it lists. Weighted real errors per report (RULES.md weights;
a NORM omission is not counted, judges.aggregate.ignored, RULES.md mục 14.2). Severity of the annotation labels
(quyết định 33, thầy duyệt 06/12/2026): sai_muc = significant; sai_vung = significant on an MI code (taxonomy
code_groups.mi), minor on any other code; bo_sot and bịa keep the taxonomy severity (label_severity).
Per model: share of reports with >= 1 error and per label, each with a Wilson 95% CI.
tau_real = Kendall(metric score, weighted errors) with a 95% CI by ECG (more negative = better).
H8: rank the FINAL_METRICS (no ablations, no single judges, no bertscore_xlmr) by -tau_real (more negative is
better) and by D_p on ECGErr (pooled held-out ECGs, all types and realizations; GREEN without the LLM part,
FAM-EXC-GREEN) -> Kendall between the rankings (>= 0.6).
H5 (đề cương L300, "ít nhất một cặp mô hình đổi thứ hạng khi đổi backbone"): for every E5 rubric, rank the 3
models under each backbone (scores read as '<rubric>@<backbone>/run0', the E5 variant naming of
metrics/runner.py: outputs/raw/<rubric>/<backbone>/run0, E7 real reports of the splits/e9.csv ECGs).
H5_supported = some rubric has a model pair whose order reverses between two backbones; a swap is counted on the
point estimates, and swap_boot_share reports the share of ECG bootstrap replicates that keep it (quyết định 18).
Swaps between metrics at the main backbone are descriptive only."""
from __future__ import annotations

import itertools
import json

import numpy as np
import pandas as pd

from ..config import PATHS, experiments, models, severity_weight, taxonomy, thresholds
from ..data.structured import load_records
from ..ecgerr import measure_regex
from ..judges.aggregate import ignored, measurement_errors, severity_of
from ..metrics.all_metrics import FINAL_METRICS, LLM_JUDGE_RUBRICS_E5
from ..stats.core import cohen_kappa, dp_ci, kendall_tau_b, wilson
from .common import (_pairs_cached, available_metrics, base_metric, display, drop_excluded, metric_scores, save_table,
                     tau_ci, triple_scores)

LABELS = {"dung": None, "bo_sot": "omission", "sai_vung": "mi_location", "sai_muc": "avb_grade"}
SHEET_FIXED = ["report_id", "mo_hinh", "ecg_id", "danh_sach_ma_goc", "van_ban_bao_cao"]
# per-report error labels reported with Wilson CIs (đề cương 7.3: E9 rates with Wilson intervals)
RATE_LABELS = {"bo_sot": ["omission"], "bia": ["fabrication"], "sai_vung": ["mi_location"], "sai_muc": ["avb_grade"],
               "so_do": ["interval", "qtc", "axis", "hr"]}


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


# ---------------------------------------------------------------- label severity (quyết định 33)
def label_severity(label: str, code: str) -> str | None:
    """Severity of one annotation label, or None = taxonomy severity of the mapped type (judges.aggregate).
    sai_muc: significant (the label covers any family of codes, not only AV block); sai_vung: significant on an MI
    code, minor on any other code."""
    if label == "sai_muc":
        return "significant"
    if label == "sai_vung":
        mi = {str(c).upper() for c in taxonomy()["code_groups"]["mi"]}
        return "significant" if str(code).strip().upper() in mi else "minor"
    return None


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
            e = {"type": et, "code": code, "label": lab}
            sev = label_severity(lab, code)
            if sev:
                e["severity"] = sev
            errs.append(e)
    fab = [x.strip() for x in str(row[fab_col] or "").split(";") if x.strip() and x.strip().lower() != "nan"]
    errs += [{"type": "fabrication", "code": f} for f in fab]
    # automatic measurement errors vs PTB-XL+ (3 levels)
    rec = records[int(row["ecg_id"])]
    ref = {f: v for f, v in rec["meas"].items() if rec["meas_valid"].get(f)}
    cand, _ = measure_regex.extract_dict(rep_text)
    errs += measurement_errors(ref, cand, rec.get("sex"))
    return errs


def counted_errors(errs: list[dict]) -> list[dict]:
    """Errors that count towards the weighted total: a NORM omission is skipped (RULES.md mục 14.2)."""
    return [e for e in errs if not ignored(e)]


def weighted_errors(errs: list[dict]) -> float:
    """Sum of severity weights; an error that carries its own severity (label_severity) uses it."""
    return float(sum(severity_weight(e.get("severity") or severity_of(e)) for e in counted_errors(errs)))


def _col(df: pd.DataFrame, prefix: str) -> str:
    return next(c for c in df.columns if str(c).startswith(prefix))


def apply_resolved(sheet: pd.DataFrame, resolved: pd.DataFrame | None) -> pd.DataFrame:
    """Adjudicated labels override the first annotator for the report_ids they list (code and fabrication cells)."""
    if resolved is None or resolved.empty:
        return sheet
    out = sheet.copy()
    r = resolved.set_index("report_id")
    hit = out["report_id"].isin(r.index)
    for prefix in ("danh_gia_tung_ma_goc", "phat_hien_bia"):
        c_out, c_res = _col(out, prefix), _col(resolved, prefix)
        out[c_out] = out[c_out].astype(object)
        out.loc[hit, c_out] = out.loc[hit, "report_id"].map(r[c_res]).to_numpy()
    out["adjudicated"] = hit
    return out


def load_annotations() -> pd.DataFrame:
    out = PATHS.annotations_dir
    sheet = pd.read_csv(out / "E9_annotation_filled.csv")
    res_p = out / "E9_annotation_resolved.csv"
    sheet = apply_resolved(sheet, pd.read_csv(res_p) if res_p.exists() else None)
    key = pd.read_csv(out / "private" / "E9_report_key.csv")
    rep = pd.read_parquet(PATHS.generation_dir / "reports.parquet")
    rep = rep[rep["condition"] == "real"][["ecg_id", "model", "text", "reference"]]
    d = sheet.merge(key, on=["report_id", "ecg_id"]).merge(rep, on=["ecg_id", "model"])
    records = load_records()
    d["errors"] = [report_errors(r, records, r["text"]) for _, r in d.iterrows()]
    d["weighted_errors"] = d["errors"].map(weighted_errors)
    d["n_errors"] = d["errors"].map(lambda e: len(counted_errors(e)))
    return d


def _fab_present(cell) -> int:
    return int(any(x.strip() and x.strip().lower() != "nan" for x in str(cell if cell == cell else "").split(";")))


def kappa_second() -> dict:
    out = PATHS.annotations_dir
    a = pd.read_csv(out / "E9_annotation_filled.csv")
    b = pd.read_csv(out / "E9_annotation_second_filled.csv")
    return kappa_tables(a, b)


def kappa_tables(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    """Cohen's kappa on per-code judgements and on per-report presence of a fabricated finding."""
    m = a.merge(b, on="report_id", suffixes=("_1", "_2"))
    la, lb = [], []
    col, fab = _col(a, "danh_gia_tung_ma_goc"), _col(a, "phat_hien_bia")
    for _, r in m.iterrows():
        c1, c2 = parse_codes_cell(r[f"{col}_1"]), parse_codes_cell(r[f"{col}_2"])
        for code in sorted(set(c1) | set(c2)):
            la.append(c1.get(code, "dung"))
            lb.append(c2.get(code, "dung"))
    fa = [_fab_present(x) for x in m[f"{fab}_1"]] if len(m) else []
    fb = [_fab_present(x) for x in m[f"{fab}_2"]] if len(m) else []
    k_fab = cohen_kappa(fa, fb) if fa and len(set(fa) | set(fb)) > 1 else np.nan
    return {"n_reports": len(m), "n_code_judgements": len(la), "cohen_kappa": cohen_kappa(la, lb) if la else np.nan,
            "cohen_kappa_fabrication": k_fab, "fabrication_agreement": float(np.mean(np.array(fa) == np.array(fb))) if fa else np.nan}


def error_rates(d: pd.DataFrame) -> pd.DataFrame:
    """Per model: share of reports with >= 1 counted error and with >= 1 error of each label, Wilson 95% CI."""
    rows = []
    for model, g in d.groupby("model"):
        types = [{e["type"] for e in counted_errors(errs)} for errs in g["errors"]]
        for label, ets in [("bat_ky_loi", None)] + list(RATE_LABELS.items()):
            k = sum(bool(t) if ets is None else bool(t & set(ets)) for t in types)
            p, lo, hi = wilson(int(k), len(types))
            rows.append({"model": model, "label": label, "k": int(k), "n": len(types), "rate": p,
                         "wilson_lo": lo, "wilson_hi": hi})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- rankings (H5)
def model_means(x: pd.DataFrame) -> dict[str, float]:
    return x.dropna(subset=["score"]).groupby("model")["score"].mean().to_dict()


def swapped_pairs(a: dict[str, float], b: dict[str, float]) -> list[tuple[str, str]]:
    """Model pairs ranked in strictly opposite order by two sets of mean scores (a tie in either is not a swap)."""
    out = []
    for m1, m2 in itertools.combinations(sorted(set(a) & set(b)), 2):
        if np.sign(a[m1] - a[m2]) * np.sign(b[m1] - b[m2]) < 0:
            out.append((m1, m2))
    return out


def swap_boot_share(xa: pd.DataFrame, xb: pd.DataFrame, m1: str, m2: str, n: int | None = None,
                    seed: int | None = None) -> float:
    """Share of ECG bootstrap replicates in which models m1 and m2 are ranked in opposite order under the two
    backbones (xa, xb: ecg_id, model, score on the same reports). Ties are not swaps."""
    cfg = thresholds()["decision"]
    n = int(cfg["bootstrap_n"]) if n is None else n
    seed = int(cfg["bootstrap_seed"]) if seed is None else seed
    pa = xa[xa["model"].isin([m1, m2])].pivot_table(index="ecg_id", columns="model", values="score", aggfunc="mean")
    pb = xb[xb["model"].isin([m1, m2])].pivot_table(index="ecg_id", columns="model", values="score", aggfunc="mean")
    ecgs = sorted(set(pa.dropna().index) & set(pb.dropna().index))
    if not ecgs or not {m1, m2} <= set(pa.columns) or not {m1, m2} <= set(pb.columns):
        return float("nan")
    da = (pa.loc[ecgs, m1] - pa.loc[ecgs, m2]).to_numpy(float)
    db = (pb.loc[ecgs, m1] - pb.loc[ecgs, m2]).to_numpy(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ecgs), size=(n, len(ecgs)))
    return float(np.mean(np.sign(da[idx].mean(axis=1)) * np.sign(db[idx].mean(axis=1)) < 0))


def ranking_text(means: dict[str, float]) -> str:
    return " > ".join(sorted(means, key=lambda k: -means[k]))


def e9_real_pairs() -> pd.DataFrame:
    """E7 pairs of the real condition on the splits/e9.csv ECGs: ecg_id, model, pair_key."""
    p = _pairs_cached()
    e7 = p[(p["dataset"] == "e7")].copy()
    if e7.empty:
        return pd.DataFrame(columns=["ecg_id", "model", "pair_key"])
    e7[["model", "condition"]] = e7["which"].str.split("|", n=1, expand=True)
    e7 = e7[(e7["condition"] == "real") & (e7["model"] != "fixed_template")]
    f = PATHS.splits_dir / "e9.csv"
    if f.exists():
        e7 = e7[e7["ecg_id"].isin(set(pd.read_csv(f)["ecg_id"]))]
    return e7[["ecg_id", "model", "pair_key"]]


def backbone_rankings(rubrics: list[str] | None = None, backbones: list[str] | None = None,
                      pairs: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rank the 3 models per (rubric, backbone) on the E9 reports; swaps between backbones within each rubric.
    A swap between two backbones is judged on the ECGs whose every report was scored by BOTH backbones (an ECG
    with a report either backbone failed to score is dropped from that comparison), so the two rankings compare
    the same reports of the same ECGs."""
    rubrics = rubrics or LLM_JUDGE_RUBRICS_E5
    backbones = backbones or list(models()["e5_backbones"])
    pairs = e9_real_pairs() if pairs is None else pairs
    rank_rows, swap_rows = [], []
    for rb in rubrics:
        scored = {}
        for bb in backbones:
            if not (PATHS.raw_dir / rb / bb / "run0").exists():
                continue
            sc = metric_scores(f"{rb}@{bb}/run0")[["pair_key", "score"]]
            x = pairs.merge(sc, on="pair_key", how="left")
            mm = model_means(x)
            if len(mm) < 2:
                continue
            scored[bb] = x.dropna(subset=["score"])
            rank_rows.append({"rubric": display(rb), "backbone": bb, "ranking": ranking_text(mm),
                              "n": int(x["score"].notna().sum()), **{f"mean_{k}": v for k, v in mm.items()}})
        for b1, b2 in itertools.combinations(list(scored), 2):
            keys = set(scored[b1]["pair_key"]) & set(scored[b2]["pair_key"])
            full = pairs.assign(_ok=pairs["pair_key"].isin(keys)).groupby("ecg_id")["_ok"].all()
            both = set(pairs.loc[pairs["ecg_id"].isin(full[full].index), "pair_key"])
            xa = scored[b1][scored[b1]["pair_key"].isin(both)]
            xb = scored[b2][scored[b2]["pair_key"].isin(both)]
            ma, mb = model_means(xa), model_means(xb)
            for m1, m2 in swapped_pairs(ma, mb):
                swap_rows.append({"rubric": display(rb), "backbone_a": b1, "backbone_b": b2, "model_1": m1, "model_2": m2,
                                  "diff_a": ma[m1] - ma[m2], "diff_b": mb[m1] - mb[m2], "n_common": len(both),
                                  "n_ecg_common": int(full.sum()), "swap_boot_share": swap_boot_share(xa, xb, m1, m2)})
    return (pd.DataFrame(rank_rows),
            pd.DataFrame(swap_rows, columns=["rubric", "backbone_a", "backbone_b", "model_1", "model_2", "diff_a",
                                             "diff_b", "n_common", "n_ecg_common", "swap_boot_share"]))


def h5_summary(rank_bb: pd.DataFrame, swaps_bb: pd.DataFrame) -> dict:
    n_ok = int((rank_bb.groupby("rubric")["backbone"].nunique() >= 2).sum()) if len(rank_bb) else 0
    pairs = sorted({(r.rubric, r.model_1, r.model_2, r.backbone_a, r.backbone_b) for r in swaps_bb.itertuples(index=False)})
    return {"H5_backbone_swaps": json.dumps(pairs, ensure_ascii=False), "H5_n_rubrics_2plus_backbones": n_ok,
            "H5_supported": (bool(pairs) if n_ok else None)}


def metric_swaps(rankings: pd.DataFrame) -> list[tuple[str, str]]:
    """Descriptive: model pairs that swap between two metrics at the main backbone."""
    flips = set()
    cols = [c for c in rankings.columns if c.startswith("mean_")]
    means = [{c[5:]: r[c] for c in cols if pd.notna(r[c])} for _, r in rankings.iterrows()]
    for a, b in itertools.combinations(means, 2):
        flips |= set(swapped_pairs(a, b))
    return sorted(flips)


# ---------------------------------------------------------------- analysis
def h8_ranking(tau: pd.DataFrame) -> tuple[pd.DataFrame, float, float]:
    """H8 on FINAL_METRICS only: rank by -tau_real (more negative tau = better) and by dp_ecgerr."""
    tau = tau.copy()
    tau["neg_tau_real"] = -tau["tau_real"]
    tau["in_h8_ranking"] = tau["metric"].map(base_metric).isin(FINAL_METRICS)
    sub = tau[tau["in_h8_ranking"]].dropna(subset=["neg_tau_real", "dp_ecgerr"])
    if len(sub) < 3:
        return tau, np.nan, np.nan
    t, p = kendall_tau_b(sub["neg_tau_real"].rank(ascending=False), sub["dp_ecgerr"].rank(ascending=False))
    return tau, t, p


def run(metrics: list[str] | None = None) -> dict:
    metrics = metrics or available_metrics()
    rank_bb, swaps_bb = backbone_rankings()
    summary = h5_summary(rank_bb, swaps_bb)
    out = {"E9_model_rankings_by_backbone": rank_bb, "E9_backbone_swaps": swaps_bb}
    try:
        d = load_annotations()
    except FileNotFoundError:
        d = None
    if d is not None:
        d = d.merge(e9_real_pairs(), on=["ecg_id", "model"], how="left")
        tau_rows, rank_rows = [], []
        for m in metrics:
            sc = metric_scores(m)[["pair_key", "score"]]
            x = d.merge(sc, on="pair_key", how="left")
            ok = x.dropna(subset=["score", "weighted_errors"])
            r = tau_ci(ok["score"], ok["weighted_errors"], ok["ecg_id"])
            ts = drop_excluded(triple_scores(m), m)       # GREEN without the LLM part (FAM-EXC-GREEN)
            dp = dp_ci(ts[ts["split"] == "heldout"])["dp"]
            tau_rows.append({"metric": display(m), "tau_real": r["tau"], "lo": r["lo"], "hi": r["hi"], "p": r["p"],
                             "dp_ecgerr": dp, "n": int(len(ok))})
            mm = model_means(x)
            rank_rows.append({"metric": display(m), "ranking": ranking_text(mm), **{f"mean_{k}": v for k, v in mm.items()}})
        tau, h8_t, h8_p = h8_ranking(pd.DataFrame(tau_rows))
        rankings = pd.DataFrame(rank_rows)
        summary.update({"H8_kendall_rank_tau": h8_t, "H8_p": h8_p,
                        "H8_n_metrics": int(tau["in_h8_ranking"].sum()) if len(tau) else 0,
                        "H8_supported": (bool(h8_t >= float(thresholds()["decision"]["h8_rank_tau_min"]))
                                         if h8_t == h8_t else None),
                        "metric_pairs_swap_across_metrics": json.dumps(metric_swaps(rankings))})
        try:
            summary.update(kappa_second())
        except FileNotFoundError:
            pass
        out.update({"E9_T7": tau, "E9_model_rankings": rankings, "E9_error_rates": error_rates(d),
                    "E9_errors_per_model": d.groupby("model")[["weighted_errors", "n_errors"]].mean().reset_index()})
    out["E9_summary"] = pd.DataFrame([summary])
    for k, v in out.items():
        save_table(v, k)
    return out
