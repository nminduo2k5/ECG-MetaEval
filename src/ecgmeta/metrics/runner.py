"""Score pairs with one metric, resumably, writing raw outputs (golden rule 3).

outputs/raw/<metric>/<variant>/<timestamp>.jsonl  rows: pair_key, score, raw, meta, metric, variant, config_hash
Re-running never overwrites: pair_keys already scored WITH THE SAME CONFIGURATION (config_hash: prompt,
backbone, revision, seed, ...) are skipped, new rows go to a new file. Readers use one configuration only
(by default the most recent one), so scores of an older prompt never mix with the frozen one."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import pandas as pd

from ..config import PATHS
from ..guard import assert_heldout_allowed, assert_judge_frozen
from ..io_utils import log_run, read_jsonl_dir, timestamped, vllm_version, write_jsonl
from .base import Metric, get_metric
from .pairs import load_pairs


def metric_dir(metric: Metric) -> Path:
    variant = getattr(metric, "variant", "default")
    return PATHS.raw_dir / metric.name / variant


JUDGE_METRICS = {"ecgjudge", "single_same_info", "single_with_tool", "single_same_budget"}


def config_hash(cfg: dict) -> str:
    return hashlib.sha1(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:10]


def done_keys(out_dir: Path, cfg_hash: str | None = None) -> set[str]:
    return {r["pair_key"] for r in read_jsonl_dir(out_dir)
            if r.get("score") is not None and (cfg_hash is None or r.get("config_hash") == cfg_hash)}


def run_metric(metric_name: str, datasets: list[str] | None = None, split: str | None = None,
               limit: int | None = None, chunk: int = 2000, pairs: pd.DataFrame | None = None,
               **metric_kwargs) -> Path | None:
    pairs = load_pairs(datasets, split) if pairs is None else pairs
    assert_heldout_allowed(pairs["split"], what=metric_name)
    if metric_name in JUDGE_METRICS and pairs["split"].astype(str).eq("heldout").any():
        assert_judge_frozen()  # mục 8.3: held-out ECGJudge / baseline runs only with frozen prompts
    metric = get_metric(metric_name, **metric_kwargs)
    out_dir = metric_dir(metric)
    if metric.name == "ciderD":
        allp = load_pairs()
        metric.fit(allp.loc[allp["dataset"].isin(["ecgerr", "mimic", "e7"]), "ref"].tolist())
    cfg = metric.config()
    cfg_hash = config_hash(cfg)
    uniq = pairs.drop_duplicates("pair_key")[["pair_key", "cand", "ref"]]
    done = done_keys(out_dir, cfg_hash)
    todo = uniq[~uniq["pair_key"].isin(done)]
    if limit:
        todo = todo.head(limit)
    if todo.empty:
        print(f"[{metric.name}] nothing to do ({len(done)} pairs already scored)")
        return None
    out_path = timestamped(out_dir)
    t0, n = time.time(), 0
    for i in range(0, len(todo), chunk):
        part = todo.iloc[i:i + chunk]
        res = metric.score_batch(part["cand"].tolist(), part["ref"].tolist())
        rows = [{"pair_key": k, "score": r.score, "raw": r.raw, "meta": r.meta, "metric": metric.name,
                 "variant": getattr(metric, "variant", "default"), "config_hash": cfg_hash}
                for k, r in zip(part["pair_key"], res)]
        n += write_jsonl(out_path, rows)
        print(f"[{metric.name}] {min(i + chunk, len(todo))}/{len(todo)}")
    (out_dir / f"config_{cfg_hash}.json").write_text(json.dumps(cfg, indent=1, default=str))
    log_run(task=f"metric:{metric.name}", model=cfg.get("hf_id") or cfg.get("model_type") or cfg.get("impl", ""),
            revision=cfg.get("revision", ""), quantization=cfg.get("quantization", ""), vllm_version=vllm_version() if metric.uses_llm else "",
            seed=cfg.get("seed", ""), temperature=cfg.get("temperature", ""), n_requests=n,
            seconds=round(time.time() - t0, 1), output=str(out_path), notes=f"config_hash={cfg_hash} datasets={datasets} split={split}")
    return out_path


def config_hashes(metric_name: str, variant: str = "default") -> list[str]:
    """Configurations present in a variant directory, oldest first (by the file they first appear in)."""
    seen: dict[str, None] = {}
    for r in read_jsonl_dir(PATHS.raw_dir / metric_name / variant):
        seen.setdefault(r.get("config_hash"), None)
    return list(seen)


def load_scores(metric_name: str, variant: str = "default", ablation: str | None = None,
                config_hash: str | None = "latest") -> pd.DataFrame:
    """pair_key -> score (latest row per key) for ONE configuration: the most recent one by default
    (config_hash='latest'), a given hash, or every configuration (config_hash=None, inspection only).
    ablation='minus_a3' reads ECGJudge ablation scores."""
    d = PATHS.raw_dir / metric_name / variant
    rows_all = list(read_jsonl_dir(d))
    want = config_hash
    if want == "latest":
        want = rows_all[-1].get("config_hash") if rows_all else None
    rows = {}
    for r in rows_all:
        if config_hash is not None and r.get("config_hash") != want:
            continue
        if ablation:
            s = (r.get("raw") or {}).get("ablation", {}).get(ablation)
        else:
            s = r.get("score")
        rows[r["pair_key"]] = (s, r.get("meta") or {})
    df = pd.DataFrame([(k, v[0], v[1]) for k, v in rows.items()], columns=["pair_key", "score", "meta"])
    df.attrs["config_hash"] = want
    return df


def available_variants(metric_name: str) -> list[str]:
    base = PATHS.raw_dir / metric_name
    if not base.exists():
        return []
    out = []
    for p in base.rglob("*.jsonl"):
        if "_calls" in p.parts:
            continue
        out.append(str(p.parent.relative_to(base)).replace("\\", "/"))
    return sorted(set(out))
