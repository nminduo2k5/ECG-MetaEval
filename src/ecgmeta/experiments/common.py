"""Helpers shared by the E1-E9 analyses: join pair scores back to triples, FAR thresholds, naming."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from ..config import PATHS, taxonomy
from ..metrics.pairs import load_pairs
from ..metrics.runner import load_scores
from ..stats.core import far_delta

# report_score, gem_grounded, ecg_llm: original prompts (prompts/rubrics/original); crimson: original code + model
RECONSTRUCTED = {"f1_ecgbert", "ce_f1", "deepecgtok"}
LLM_METRICS = {"ce_f1", "report_score", "gem_grounded", "deepecgtok", "ecg_llm", "ecgjudge",
               "single_same_info", "single_with_tool", "single_same_budget"}


def default_variant(metric: str, backbone: str = "main", run: int = 0) -> str:
    base = metric.split("@")[0]
    if base.startswith("ecgjudge_minus_"):
        base = "ecgjudge"
    return f"{backbone}/run{run}" if base in LLM_METRICS else "default"


def display(metric: str) -> str:
    m = metric.split("@")[0]
    return f"{metric} (bản tái tạo)" if m in RECONSTRUCTED else metric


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


def far_threshold(metric: str, variant: str | None = None, ts: pd.DataFrame | None = None) -> float:
    """δ from DEV ECGs, significant errors only (RULES.md)."""
    ts = triple_scores(metric, variant) if ts is None else ts
    dev = ts[(ts["split"] == "dev") & (ts["severity"] == "significant")]
    return far_delta((dev["s_pos"] - dev["s_neg"]).to_numpy())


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
