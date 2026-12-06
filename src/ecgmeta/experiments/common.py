"""Helpers shared by the E1-E9 analyses: join pair scores back to triples, FAR thresholds, naming."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from ..config import PATHS, taxonomy
from ..metrics.pairs import load_pairs
from ..metrics.runner import load_scores
from ..stats.core import far_delta, kendall_tau_b

# Label shown next to a metric name in every table and figure (đề cương L383-L387, L578: every metric re-run on
# another backbone or trained by us is a "bản tái tạo"). GREEN, CRIMSON and RaTEScore run their authors' code and
# model: no label. The label stays when a rubric is shown at an E5 backbone ("report_score@q30b_4bit/run0").
RECONSTRUCTION_LABEL = {
    "f1_ecgbert": "bản tái tạo",
    "deepecgtok": "bản tái tạo",
    "ce_f1": "bản tái tạo với backbone mở",
    "report_score": "bản tái tạo với backbone mở, prompt gốc",
    "gem_grounded": "bản tái tạo với backbone mở, prompt gốc",
    "ecg_llm": "bản tái tạo với backbone mở, prompt gốc",
}
# metrics whose code/prompt itself is a reconstruction (no original published); report_score, gem_grounded and
# ecg_llm use the original prompts (prompts/rubrics/original) and are labelled for the open backbone only
RECONSTRUCTED = {"f1_ecgbert", "ce_f1", "deepecgtok"}
LLM_METRICS = {"ce_f1", "report_score", "gem_grounded", "deepecgtok", "ecg_llm", "ecgjudge",
               "single_same_info", "single_with_tool", "single_same_budget"}
# FAM-EXC-GREEN (RULES.md quyết định 34, thầy duyệt 06/12/2026): the main rewriter (Llama-3.1) shares the Llama
# family with GREEN, so GREEN scores on the LLM part are reported (role 'mô tả') but left out of every conclusion:
# family 1, E2_detection second checks, the pooled rows that decide H2 (E3) and H8 (E9).
EXCLUDED_FROM_CONCLUSIONS = {("green", "llm")}
EXCLUDED_NOTE = "GREEN trên phần LLM: chỉ mô tả, không vào kết luận (FAM-EXC-GREEN)"


def excluded_from_conclusions(metric: str, realization: str) -> bool:
    """True for (metric, realization) cells that are reported but never enter a conclusion (FAM-EXC-GREEN)."""
    return (base_metric(metric), str(realization)) in EXCLUDED_FROM_CONCLUSIONS


def drop_excluded(ts: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Rows of ts without the realizations excluded from conclusions for this metric (pooled rows of E3 / E9)."""
    if ts.empty or "realization" not in ts.columns:
        return ts
    bad = {r for m, r in EXCLUDED_FROM_CONCLUSIONS if m == base_metric(metric)}
    return ts[~ts["realization"].isin(bad)] if bad else ts


def default_variant(metric: str, backbone: str = "main", run: int = 0) -> str:
    base = metric.split("@")[0]
    if base.startswith("ecgjudge_minus_"):
        base = "ecgjudge"
    return f"{backbone}/run{run}" if base in LLM_METRICS else "default"


def base_metric(metric: str) -> str:
    """Registry name of a metric or of a displayed metric: 'ce_f1@q30b_4bit/run0 (bản tái tạo ...)' -> 'ce_f1'."""
    return str(metric).split(" (", 1)[0].split("@")[0]


def display(metric: str) -> str:
    lab = RECONSTRUCTION_LABEL.get(base_metric(metric))
    return f"{metric} ({lab})" if lab else metric


@lru_cache(maxsize=None)
def _pairs_cached() -> pd.DataFrame:
    return load_pairs()


def metric_scores(metric: str, variant: str | None = None) -> pd.DataFrame:
    """pair_key -> score for a metric name; 'ecgjudge_minus_a3' reads the ablation;
    'report_score@q30b_4bit/run0' selects a backbone/run variant."""
    if "@" in metric:
        metric, variant = metric.split("@", 1)
    if metric.startswith("ecgjudge_minus_"):
        return load_scores("ecgjudge", variant or default_variant("ecgjudge"), ablation=metric.replace("ecgjudge_", ""))
    return load_scores(metric, variant or default_variant(metric))


def wide(dataset: str, which_pos: str, which_neg: str, metric: str, variant: str | None = None,
         pairs: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per item with s_pos = score(which_pos), s_neg = score(which_neg)."""
    p = _pairs_cached() if pairs is None else pairs
    p = p[p["dataset"] == dataset]
    sc = metric_scores(metric, variant)[["pair_key", "score"]]
    pp = p[p["which"] == which_pos].merge(sc, on="pair_key", how="left").rename(columns={"score": "s_pos"})
    pn = p[p["which"] == which_neg][["item_id", "pair_key"]].merge(sc, on="pair_key", how="left").rename(columns={"score": "s_neg"})
    out = pp.drop(columns=["which", "cand", "pair_key"]).merge(pn.drop(columns=["pair_key"]), on="item_id", how="inner")
    out = out.rename(columns={"item_id": "triple_id"})
    out["metric"] = metric
    return out


def triple_scores(metric: str, variant: str | None = None, dataset: str = "ecgerr") -> pd.DataFrame:
    return wide(dataset, "Cpos", "Cneg", metric, variant)


def control_scores(metric: str, variant: str | None = None) -> pd.DataFrame:
    p = _pairs_cached()
    sc = metric_scores(metric, variant)[["pair_key", "score"]]
    pos = p[(p["dataset"] == "ecgerr") & (p["which"] == "Cpos")][["item_id", "pair_key"]].merge(sc, on="pair_key").rename(columns={"score": "s_pos"})
    ctr = p[p["dataset"] == "controls"].merge(sc, on="pair_key").rename(columns={"score": "s_ctrl"})
    out = ctr.merge(pos[["item_id", "s_pos"]], on="item_id")
    out["control_type"] = out["which"].str.replace("ctrl_", "", regex=False)
    return out.rename(columns={"item_id": "triple_id"})


def severity_rank(sev: str, alt_type: str | None = None) -> float:
    return {"none": 0, "minor": 1, "significant": 2, "critical": 3}.get(str(sev), np.nan)


def alt_severity(error_type: str, level: str | None, base_sev: str) -> str:
    spec = taxonomy()["error_types"].get(error_type, {})
    if spec.get("severity_alt") in (None, "by_level"):
        return base_sev
    return spec["severity_alt"]


def far_threshold(metric: str, variant: str | None = None, ts: pd.DataFrame | None = None,
                  ids: set | None = None) -> float:
    """δ from DEV ECGs, significant errors only (RULES.md). ids: restrict to these triple_ids first (E5: the
    splits/dev_tuning.csv triples, so every backbone and run gets δ on the same triples)."""
    ts = triple_scores(metric, variant) if ts is None else ts
    if ids is not None:
        ts = ts[ts["triple_id"].isin(ids)]
    dev = ts[(ts["split"] == "dev") & (ts["severity"] == "significant")]
    return far_delta((dev["s_pos"] - dev["s_neg"]).to_numpy())


def tuning_ids() -> set | None:
    """triple_ids of splits/dev_tuning.csv, or None when the file is not there yet."""
    p = PATHS.splits_dir / "dev_tuning.csv"
    return set(pd.read_csv(p)["triple_id"]) if p.exists() else None


def far_delta_basis(metric: str, variant: str | None = None, ts: pd.DataFrame | None = None) -> tuple[float, str]:
    """(δ, delta_basis) on the common basis of RULES.md mục 8 điểm 9 (quyết định 19, thầy duyệt 06/12/2026): every
    metric takes δ from the significant triples of splits/dev_tuning.csv, as ECGJudge and the E5 backbones do, so
    FAR has one basis across metrics. Falls back to every dev triple ('dev') while dev_tuning.csv is missing."""
    ids = tuning_ids()
    if ids is not None:
        return far_threshold(metric, variant, ts=ts, ids=ids), "dev_tuning"
    return far_threshold(metric, variant, ts=ts), "dev"


def boot_by_ecg(groups, stat, n: int | None = None, seed: int | None = None) -> dict:
    """95% percentile CI of stat(row_index) over ECG resamples (whole ECGs drawn with replacement), for
    statistics that cannot be written as a weighted mean (Kendall tau-b). stat gets an integer index into the
    rows; NaN replicates are dropped."""
    from ..config import thresholds

    cfg = thresholds()["decision"]
    n = int(cfg["bootstrap_n"]) if n is None else n
    seed = int(cfg["bootstrap_seed"]) if seed is None else seed
    g = np.asarray(groups)
    if len(g) == 0:
        return {"lo": np.nan, "hi": np.nan, "boot": np.array([])}
    _, inv = np.unique(g, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    rows = np.split(order, np.cumsum(np.bincount(inv))[:-1])
    rng = np.random.default_rng(seed)
    boot = np.empty(n)
    for b in range(n):
        pick = rng.integers(0, len(rows), len(rows))
        boot[b] = stat(np.concatenate([rows[i] for i in pick]))
    ok = boot[np.isfinite(boot)]
    if len(ok) == 0:
        return {"lo": np.nan, "hi": np.nan, "boot": boot}
    lo, hi = np.percentile(ok, [2.5, 97.5])
    return {"lo": float(lo), "hi": float(hi), "boot": boot}


def tau_ci(x, y, groups, **kw) -> dict:
    """Kendall tau-b with p and a 95% ECG-bootstrap CI."""
    x, y, g = np.asarray(x, float), np.asarray(y, float), np.asarray(groups)
    t, pv = kendall_tau_b(x, y)
    r = boot_by_ecg(g, lambda i: kendall_tau_b(x[i], y[i])[0], **kw) if np.isfinite(t) else {"lo": np.nan, "hi": np.nan}
    return {"tau": t, "p": pv, "lo": r["lo"], "hi": r["hi"]}


def save_table(df: pd.DataFrame, name: str) -> None:
    PATHS.tables_dir.mkdir(parents=True, exist_ok=True)
    df.drop(columns=[c for c in df.columns if c == "boot"], errors="ignore").to_csv(PATHS.tables_dir / f"{name}.csv", index=False)
    try:
        (PATHS.tables_dir / f"{name}.md").write_text(df.drop(columns=[c for c in df.columns if c == "boot"], errors="ignore")
                                                    .to_markdown(index=False, floatfmt=".3f"), encoding="utf-8")
    except ImportError:
        pass


def available_metrics() -> list[str]:
    from ..metrics.all_metrics import ABLATIONS, ECGJUDGE_BASELINES, FINAL_METRICS

    out = []
    for m in dict.fromkeys(FINAL_METRICS + ECGJUDGE_BASELINES + ABLATIONS + ["bertscore_xlmr"]):
        base = "ecgjudge" if m.startswith("ecgjudge_minus_") else m
        if (PATHS.raw_dir / base).exists():
            out.append(m)
    return out
