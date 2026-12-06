"""Score pairs with one metric, resumably, writing raw outputs (golden rule 3).

outputs/raw/<metric>/<variant>/<timestamp>_<session>.jsonl  rows: pair_key, score, raw, meta, metric, variant,
config_hash, prov
Re-running never overwrites: pair_keys already scored WITH THE SAME CONFIGURATION (config_hash: prompt,
backbone, revision, seed, ...) are skipped, new rows go to a new file. Readers use one configuration only
(by default the most recent one), so scores of an older prompt never mix with the frozen one.

The configuration also holds
* `code`: a hash of the source files that compute the score (the metric's module and the ecgmeta modules it uses,
  bookkeeping modules excluded). Sessions on two commits whose scoring code differs never share a config_hash;
* `runtime` (metrics on a served backbone): the numerics class of the LIVE server, read from its manifest and
  checked against configs/models.yaml (src/ecgmeta/runtime.py). One variant directory never holds two classes.
`config_<hash>.json` is written before scoring and never rewritten. `prov` on each row: session, profile, server,
GPU, tensor parallel size (provenance only, outside the hash)."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import types
from pathlib import Path

import pandas as pd

from ..config import PATHS, REPO_ROOT
from ..guard import assert_heldout_allowed, assert_judge_frozen
from ..io_utils import log_run, read_jsonl_dir, session_id, timestamped, vllm_version, write_jsonl
from .base import Metric, get_metric
from .pairs import load_pairs


def metric_dir(metric: Metric) -> Path:
    variant = getattr(metric, "variant", "default")
    return PATHS.raw_dir / metric.name / variant


JUDGE_METRICS = {"ecgjudge", "single_same_info", "single_with_tool", "single_same_budget"}


def config_hash(cfg: dict) -> str:
    return hashlib.sha1(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:10]


# Bookkeeping modules: they move files and log runs but do not decide a score, so editing them does not force a
# re-run. (judges/client.py is NOT here: its parse_json reads every LLM answer.)
_NOT_SCORING = {"ecgmeta", "ecgmeta.config", "ecgmeta.io_utils", "ecgmeta.guard", "ecgmeta.runtime",
                "ecgmeta.hf_pin", "ecgmeta.metrics", "ecgmeta.metrics.base", "ecgmeta.metrics.runner",
                "ecgmeta.metrics.pairs", "ecgmeta.metrics.all_metrics"}


def _module_of(v) -> str | None:
    if isinstance(v, types.ModuleType):
        return v.__name__
    try:
        m = getattr(v, "__module__", None)
    except Exception:
        return None
    return m if isinstance(m, str) else None


def scoring_modules(metric: Metric) -> list[str]:
    """The metric's module and, transitively, the ecgmeta modules whose functions, classes or submodules it
    references (bookkeeping modules excluded)."""
    seen: set[str] = set()
    stack = [type(metric).__module__]
    while stack:
        name = stack.pop()
        mod = sys.modules.get(name)
        if mod is None or name in seen or name in _NOT_SCORING or not name.startswith("ecgmeta"):
            continue
        seen.add(name)
        for v in list(vars(mod).values()):
            m = _module_of(v)
            if m and m.startswith("ecgmeta") and m not in seen:
                stack.append(m)
    return sorted(seen)


def scoring_code(metric: Metric) -> dict:
    """{'sha', 'files'}: sha1 over the scoring modules' source with line endings normalised (a Windows checkout and
    a Colab clone of the same commit hash the same)."""
    h = hashlib.sha1()
    files = []
    src = REPO_ROOT / "src"
    for name in scoring_modules(metric):
        f = getattr(sys.modules[name], "__file__", None)
        if not f:
            continue
        p = Path(f)
        try:
            rel = p.resolve().relative_to(src.resolve()).as_posix()
        except ValueError:
            rel = name
        files.append(rel)
        h.update(rel.encode())
        h.update(b"\0")
        h.update(p.read_bytes().replace(b"\r\n", b"\n"))
        h.update(b"\0")
    return {"sha": h.hexdigest()[:12], "files": files}


def backbone_runtime(metric: Metric) -> dict:
    """Runtime of a metric scored on a served backbone, from the live server's manifest (never from what the
    configuration says it should be): {'runtime': block for the hash, 'manifest': full manifest or None}."""
    from ..runtime import verify_manifest

    client = metric.client
    man = getattr(client, "manifest", None)
    if man is None:
        if os.environ.get("ECGMETA_ALLOW_UNVERIFIED_SERVER") == "1":
            return {"runtime": {"numerics": getattr(client, "ns", None) or "unverified"}, "manifest": None}
        raise RuntimeError(f"{metric.name}: the client has no server manifest; start the backbone with "
                           "scripts/serve_vllm.sh (src/ecgmeta/runtime.py)")
    return {"runtime": verify_manifest(man, "judges", metric.backbone), "manifest": man}


def assert_single_numerics(out_dir: Path, numerics: str) -> None:
    """A variant directory holds one numerics class: refuse to add a second one."""
    for p in sorted(Path(out_dir).glob("config_*.json")):
        try:
            other = (json.loads(p.read_text(encoding="utf-8")).get("runtime") or {}).get("numerics")
        except (OSError, json.JSONDecodeError):
            continue
        if other and other != numerics:
            raise RuntimeError(f"MIXED NUMERICS in {out_dir}: {p.name} has {other}, this run has {numerics}. "
                               "Use the same GPU family / dtype / vLLM version, or record a deviation in RULES.md §16 "
                               "and score it as a separate variant.")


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
    from ..runtime import deadline_ok, detect_gpus

    cfg = metric.config()
    cfg["code"] = scoring_code(metric)
    man = None
    if getattr(metric, "uses_backbone", False):
        rt = backbone_runtime(metric)
        cfg["runtime"], man = rt["runtime"], rt["manifest"]
        assert_single_numerics(out_dir, cfg["runtime"]["numerics"])
    cfg_hash = config_hash(cfg)
    uniq = pairs.drop_duplicates("pair_key")[["pair_key", "cand", "ref"]]
    done = done_keys(out_dir, cfg_hash)
    todo = uniq[~uniq["pair_key"].isin(done)]
    if limit:
        todo = todo.head(limit)
    if todo.empty:
        print(f"[{metric.name}] nothing to do ({len(done)} pairs already scored)")
        return None
    cfg_path = out_dir / f"config_{cfg_hash}.json"
    if not cfg_path.exists():  # before scoring, once: a crash mid-run still leaves the configuration
        out_dir.mkdir(parents=True, exist_ok=True)
        cfg_path.write_text(json.dumps(cfg, indent=1, default=str))
    gpus = (detect_gpus() or []) if (metric.uses_llm or getattr(metric, "batch_size", None)) else []
    man = man or {}
    prov = {"session": session_id(), "profile": man.get("profile") or os.environ.get("ECGMETA_PROFILE"),
            "server_id": man.get("server_id"), "gpu": man.get("gpu_name") or (gpus[0]["name"] if gpus else None),
            "tp": man.get("tensor_parallel_size") or cfg.get("tensor_parallel_size")}
    out_path = timestamped(out_dir)
    t0, n = time.time(), 0
    for i in range(0, len(todo), chunk):
        part = todo.iloc[i:i + chunk]
        res = metric.score_batch(part["cand"].tolist(), part["ref"].tolist())
        rows = [{"pair_key": k, "score": r.score, "raw": r.raw, "meta": r.meta, "metric": metric.name,
                 "variant": getattr(metric, "variant", "default"), "config_hash": cfg_hash, "prov": prov}
                for k, r in zip(part["pair_key"], res)]
        n += write_jsonl(out_path, rows)
        print(f"[{metric.name}] {min(i + chunk, len(todo))}/{len(todo)}")
        if i + chunk < len(todo) and not deadline_ok():
            print(f"[{metric.name}] ECGMETA_DEADLINE_UTC reached: stopping after {n} pairs (resume later)")
            break
    client = getattr(metric, "_client", None) if getattr(metric, "uses_backbone", False) else None
    log_run(task=f"metric:{metric.name}", model=cfg.get("hf_id") or cfg.get("model_type") or cfg.get("impl", ""),
            revision=cfg.get("revision", ""), quantization=cfg.get("quantization", ""),
            vllm_version=man.get("vllm") or (vllm_version() if metric.uses_llm else ""),
            max_model_len=man.get("max_model_len") or cfg.get("max_model_len", ""),
            concurrency=getattr(client, "concurrency", "") if client is not None else "",
            seed=cfg.get("seed", ""), temperature=cfg.get("temperature", ""), n_requests=n,
            seconds=round(time.time() - t0, 1), output=str(out_path),
            gpu=prov["gpu"] or "", dtype=man.get("dtype") or cfg.get("dtype", ""), tp=prov["tp"] or "",
            numerics=(cfg.get("runtime") or {}).get("numerics", ""), server_id=man.get("server_id") or "",
            batch_size=getattr(metric, "batch_size", "") or "", max_num_seqs=man.get("max_num_seqs") or "",
            server_args=json.dumps(man.get("command")) if man.get("command") else "",
            notes=f"config_hash={cfg_hash} code={cfg['code']['sha']} datasets={datasets} split={split}")
    return out_path


def config_hashes(metric_name: str, variant: str = "default") -> list[str]:
    """Configurations present in a variant directory, oldest first (by the file they first appear in)."""
    seen: dict[str, None] = {}
    for r in read_jsonl_dir(PATHS.raw_dir / metric_name / variant):
        seen.setdefault(r.get("config_hash"), None)
    return list(seen)


_WARNED_DIRS: set[str] = set()


def _warn_hidden_configs(d: Path, rows_all: list[dict], want: str | None) -> None:
    """Readers use the latest configuration only: say so (once per directory) when older configurations are
    hidden. A catch-up run on changed scoring code (e.g. the E9 subset of an E5 backbone, or new E7 pairs) makes
    a new latest hash, and every row of the earlier hash then drops out of the tables."""
    other = {}
    for r in rows_all:
        h = r.get("config_hash")
        if h != want:
            other[h] = other.get(h, 0) + 1
    if other and str(d) not in _WARNED_DIRS:
        _WARNED_DIRS.add(str(d))
        print(f"[load_scores] WARNING {d}: reading config {want} only; {sum(other.values())} rows of other "
              f"configurations are hidden ({', '.join(f'{h}: {n}' for h, n in other.items())}). Re-score them "
              "on the current code, or pass config_hash explicitly.", file=sys.stderr)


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
    if config_hash == "latest":
        _warn_hidden_configs(d, rows_all, want)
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
