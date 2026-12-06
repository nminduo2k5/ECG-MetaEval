"""🖥️ Bench tốc độ một backbone đang chạy (stage smoke, mốc 08/12): gửi đúng prompt rubric thật (Report Score, GEM,
DeepECGTok, ECG-LLM, CE-F1) trên cặp pilot CHỈ DEV, đo token/giây, giây/lời gọi, rồi ước tính giờ GPU cho các stage.
Chỉ để đo tốc độ (dev-only): KHÔNG dùng để chọn prompt hay ngưỡng, đầu ra không bao giờ vào outputs/raw.

    bash scripts/serve_vllm.sh judges main &                  # hoặc: bash scripts/gpu_queue_A.sh bench
    python scripts/bench_vllm.py --role main --n-pairs 200
    python scripts/bench_vllm.py --role q30b_4bit --input outputs/bench/pilot_pairs.parquet --rubrics report_score

Đầu vào (--input, mặc định ecgerr/all_generated_pilot.parquet): bảng bộ ba (R, Cpos, Cneg, split, error_type /
error_split) hoặc bảng cặp (cand, ref, split, error_split). Có ECG held-out (split != dev) -> từ chối cả file (mã 3);
loại lỗi held-out trên ECG dev -> bỏ những dòng đó (golden rule 2: chỉ dev ECG × loại lỗi dev). Cách dựng cặp pilot từ
dev: docs/COLAB_KAGGLE.md mục "Cặp pilot cho bench".
Đầu ra: outputs/bench/<role>/<rubric>/_calls/*.jsonl (log từng lời gọi) + outputs/bench/summary_<UTC>_<phiên>.jsonl.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
from _common import header, show

from ecgmeta.config import PATHS, REPO_ROOT
from ecgmeta.guard import GoldenRuleViolation, assert_heldout_allowed, assert_tuning_only, tuning_mask
from ecgmeta.io_utils import pair_key, session_id, timestamped, write_jsonl

BENCH_RUBRICS = ["report_score", "gem_grounded", "deepecgtok", "ecg_llm", "ce_f1"]
DEFAULT_INPUT = "ecgerr/all_generated_pilot.parquet"
EXIT_HELDOUT = 3


def load_dev_pairs(path: Path | str, n_pairs: int | None = None, seed: int = 0) -> tuple[pd.DataFrame, dict]:
    """Dev-only (candidate, reference) pairs from a triple table or a pair table. Refuses (GoldenRuleViolation) any
    file holding a held-out ECG; drops rows whose error type is held-out. Returns (pairs, counts)."""
    p = Path(path)
    p = p if p.is_absolute() else REPO_ROOT / p
    if p.resolve() == (PATHS.outputs_dir / "pairs.parquet").resolve():
        raise GoldenRuleViolation("bench: outputs/pairs.parquet holds held-out ECGs; use dev pilot pairs "
                                  "(docs/COLAB_KAGGLE.md)")
    df = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)
    if "split" not in df.columns:
        raise GoldenRuleViolation(f"bench: {p.name} has no 'split' column: cannot prove it is dev-only")
    split = df["split"].astype(str)
    if not split.eq("dev").all():
        bad = split[~split.eq("dev")].value_counts().to_dict()
        raise GoldenRuleViolation(f"bench: {p.name} holds ECGs outside dev {bad}: refused (golden rule 1)")
    if not {"error_split", "error_type"} & set(df.columns):
        raise GoldenRuleViolation(f"bench: {p.name} has neither 'error_split' nor 'error_type': cannot prove the "
                                  "error types are dev-only (golden rule 2)")
    n_in = len(df)
    df = df[tuning_mask(df)]
    counts = {"rows_in": n_in, "rows_dev_types": len(df)}
    if {"cand", "ref"} <= set(df.columns):
        pairs = df[["cand", "ref", "split"] + [c for c in ("error_type", "error_split") if c in df.columns]]
    else:
        keep = [c for c in ("split", "error_type", "error_split") if c in df.columns]
        rows = []
        for which in ("Cpos", "Cneg"):
            part = df[df[which].notna() & df["R"].notna()]
            rows.append(part[keep].assign(cand=part[which].astype(str), ref=part["R"].astype(str)))
        pairs = pd.concat(rows, ignore_index=True)
    pairs = pairs[pairs["cand"].astype(str).str.strip().ne("") & pairs["ref"].astype(str).str.strip().ne("")]
    pairs = pairs.assign(pair_key=[pair_key(c, r) for c, r in zip(pairs["cand"], pairs["ref"])])
    pairs = pairs.drop_duplicates("pair_key").sort_values("pair_key")
    if n_pairs and len(pairs) > n_pairs:
        pairs = pairs.sample(n=n_pairs, random_state=seed).sort_values("pair_key")
    assert_tuning_only(pairs, "bench pairs")
    assert_heldout_allowed(pairs["split"], what="bench")      # no-op for dev; the guard stays the single authority
    counts["pairs"] = len(pairs)
    return pairs.reset_index(drop=True), counts


def requests_for(metric, pairs: pd.DataFrame) -> list:
    if hasattr(metric, "_label_requests"):           # CE-F1: one labelling call per distinct text
        texts = sorted(set(pairs["cand"]) | set(pairs["ref"]))
        return metric._label_requests(texts)
    return metric._requests(pairs["cand"].tolist(), pairs["ref"].tolist())


def summarize(resps: list, seconds: float) -> dict:
    ok = [r for r in resps if r.ok]
    comp = sum(r.completion_tokens for r in ok)
    prompt = sum(r.prompt_tokens for r in ok)
    lat = sorted(r.latency_s for r in ok)
    return {"n_calls": len(resps), "n_ok": len(ok), "seconds": round(seconds, 2),
            "prompt_tokens": prompt, "completion_tokens": comp,
            "out_tok_per_s": round(comp / seconds, 1) if seconds > 0 else None,
            "calls_per_s": round(len(ok) / seconds, 3) if seconds > 0 else None,
            "median_latency_s": round(lat[len(lat) // 2], 2) if lat else None,
            "mean_completion_tokens": round(comp / len(ok), 1) if ok else None,
            "finish_length": sum(1 for r in ok if r.finish_reason == "length")}


def project_hours(row: dict, n_pairs: int) -> float | None:
    """Hours to score n_pairs at the measured rate (one call per pair; CE-F1 is an upper bound)."""
    cps = row.get("calls_per_s")
    return round(n_pairs / cps / 3600, 1) if cps else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", default="main", help="judges.<role> đang chạy trên --base-url")
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--input", default=DEFAULT_INPUT)
    ap.add_argument("--rubrics", nargs="+", default=BENCH_RUBRICS, choices=BENCH_RUBRICS)
    ap.add_argument("--n-pairs", type=int, default=200)
    ap.add_argument("--project-pairs", type=int, default=180000,
                    help="số cặp để quy ra giờ (A6 ~180k cặp; E5 ~5.000 bộ ba x (2 + đối chứng))")
    a = ap.parse_args()
    try:
        pairs, counts = load_dev_pairs(a.input, a.n_pairs)
    except GoldenRuleViolation as e:
        print(f"[bench] TỪ CHỐI: {e}", file=sys.stderr)
        return EXIT_HELDOUT
    header(f"bench judges.{a.role}: {counts['pairs']} cặp dev ({counts['rows_dev_types']}/{counts['rows_in']} dòng "
           f"dev × loại lỗi dev) — {a.input}")
    from ecgmeta.judges.client import client_for
    from ecgmeta.metrics.base import get_metric

    client = client_for(a.role, base_url=a.base_url)
    man = client.manifest or {}
    rows = []
    for rb in a.rubrics:
        metric = get_metric(rb, backbone=a.role, base_url=a.base_url, client=client)
        reqs = requests_for(metric, pairs)
        log_dir = PATHS.outputs_dir / "bench" / a.role / rb / "_calls"
        t0 = time.time()
        resps, _ = client.run(reqs, log_dir=log_dir, desc=f"bench {rb}", skip_done=False)
        row = {"rubric": rb, "role": a.role, **summarize(resps, time.time() - t0),
               "concurrency": client.concurrency, "server_id": man.get("server_id"), "numerics": man.get("numerics"),
               "profile": man.get("profile"), "gpu": man.get("gpu_name"), "session": session_id(),
               "input": a.input, "n_pairs": counts["pairs"]}
        row["hours_for_project_pairs"] = project_hours(row, a.project_pairs)
        rows.append(row)
    out = timestamped(PATHS.outputs_dir / "bench", suffix=".jsonl")
    out = out.with_name("summary_" + out.name)
    write_jsonl(out, rows)
    show(pd.DataFrame(rows)[["rubric", "n_ok", "seconds", "out_tok_per_s", "calls_per_s", "median_latency_s",
                             "mean_completion_tokens", "finish_length", "hours_for_project_pairs"]])
    print(f"-> {out}  (chép bảng vào LOG.md; cập nhật bảng giờ GPU trong docs/COLAB_KAGGLE.md)")
    print(json.dumps({"project_pairs": a.project_pairs}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
