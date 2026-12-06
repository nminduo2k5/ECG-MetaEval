"""Chấm điểm các cặp trong outputs/pairs.parquet bằng một metric hoặc một nhóm metric (mục 6, 8).

Mọi đầu ra thô -> outputs/raw/<metric>/<biến thể>/<thời điểm>.jsonl, không ghi đè; chạy lại thì bỏ qua cặp đã
chấm với CÙNG cấu hình. Cặp trên ECG held-out bị chặn nếu chưa có tag rules-frozen; ECGJudge và 3 judge đơn
trên held-out bị chặn nếu chưa có tag judge-frozen.

Ví dụ
    python scripts/11_run_metric.py --group no_gpu                         # BLEU, ROUGE-L, METEOR, CIDEr-D: mọi tập
    python scripts/11_run_metric.py --group encoders                       # 🖥️ BERTScore (+ xlm-roberta-large cho E8)
    python scripts/11_run_metric.py --group labels                         # 🖥️ SCP-F1, F1-ECGBERT, Struct-Rule (cần bộ B)
    python scripts/11_run_metric.py --group rubrics --backbone main        # 🖥️ mọi rubric LLM-judge, backbone chính
    python scripts/11_run_metric.py --group transfer                       # 🖥️ GREEN, RaTEScore, CRIMSON (mã gốc)
    python scripts/11_run_metric.py --metric crimson --dtype float32 --tp 2  # 🖥️ CRIMSON trên Kaggle 2×T4 (quyết định 22)
    python scripts/11_run_metric.py --metric ecgjudge --subset dev_tuning  # 🖥️ chỉnh ECGJudge trên dev (12-14/12)
    python scripts/11_run_metric.py --group judges --subset e6             # 🖥️ sau judge-frozen: ECGJudge + 3 judge đơn
    python scripts/11_run_metric.py --metric ecgjudge --datasets e7        # 🖥️ ECGJudge trên E7 / E9
    python scripts/11_run_metric.py --group rubrics --backbone q30b_4bit --run 1 --subset e5   # 🖥️ E5
"""
from __future__ import annotations

import argparse

import pandas as pd
from _common import header

from ecgmeta.config import PATHS
from ecgmeta.metrics.base import REGISTRY
from ecgmeta.metrics.pairs import load_pairs
from ecgmeta.metrics.runner import run_metric

ALL_DATASETS = ["ecgerr", "controls", "l0", "multi", "mimic", "mimic_l0", "e8", "e7"]
GROUPS = {
    "no_gpu": ["bleu4", "rougeL", "meteor", "ciderD"],
    "encoders": ["bertscore", "bertscore_xlmr"],
    "labels": ["scp_f1", "f1_ecgbert", "struct_rule"],
    "rubrics": ["ce_f1", "report_score", "gem_grounded", "deepecgtok", "ecg_llm"],
    # crimson last: its in-process vLLM engine keeps the GPU until the process exits
    "transfer": ["green", "ratescore", "crimson"],
    "judges": ["ecgjudge", "single_same_info", "single_with_tool", "single_same_budget"],
}
# bertscore_xlmr is the E8 variant (German references): scored on both sides of E8 only
DATASETS_OVERRIDE = {"bertscore_xlmr": ["e8"]}


def _ids(name: str) -> set[str]:
    p = PATHS.splits_dir / f"{name}.csv"
    if not p.exists():
        raise SystemExit(f"thiếu splits/{name}.csv: python scripts/07_ecgerr.py eval-sets")
    return set(pd.read_csv(p)["triple_id"])


def select_pairs(datasets: list[str], split: str | None, subset: str, r_as_cpos: bool) -> pd.DataFrame:
    p = load_pairs(datasets, split)
    if not r_as_cpos:
        p = p[p["which"] != "R_as_Cpos"]
    if subset == "all":
        return p
    ids: set[str] = set()
    if subset in ("eval5000", "e5", "e6"):
        ids |= _ids("eval5000")
    if subset in ("dev_tuning", "e5", "e6"):
        ids |= _ids("dev_tuning")
    keep_ds = {"ecgerr"} if subset == "dev_tuning" else {"ecgerr", "controls"}
    sel = p[p["dataset"].isin(keep_ds) & p["item_id"].isin(ids)]
    if subset == "dev_tuning":
        from ecgmeta.guard import assert_tuning_only

        assert_tuning_only(sel, "ECGJudge tuning set")
    return sel


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--metric", nargs="+")
    g.add_argument("--group", choices=sorted(GROUPS))
    ap.add_argument("--datasets", nargs="+", default=None, choices=ALL_DATASETS)
    ap.add_argument("--split", choices=["dev", "heldout", "none"], default=None)
    ap.add_argument("--subset", choices=["all", "eval5000", "dev_tuning", "e5", "e6"], default="all",
                    help="eval5000: 5.000 bộ ba held-out (+ đối chứng); dev_tuning: chỉnh ECGJudge; "
                         "e5/e6: eval5000 + dev_tuning (để tính δ của FAR trên dev)")
    ap.add_argument("--backbone", default="main")
    ap.add_argument("--run", type=int, default=0, help="lần chạy (E5: 0, 1, 2)")
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--no-r-as-cpos", action="store_true", help="bỏ cặp phụ (C+ = R) để tiết kiệm GPU")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--chunk", type=int, default=2000)
    ap.add_argument("--dtype", choices=["auto", "bfloat16", "float32"], default=None,
                    help="metric tự nạp mô hình bằng vLLM (CRIMSON): auto = bfloat16 nếu GPU hỗ trợ, không thì float32 "
                         "(T4: cần --tp 2). vLLM từ chối float16 với mô hình của CRIMSON")
    ap.add_argument("--tp", type=int, default=None, help="tensor parallel cho các metric đó (Kaggle 2×T4: 2)")
    a = ap.parse_args()

    from ecgmeta.metrics import all_metrics  # noqa: F401  (fills REGISTRY)

    names = a.metric or GROUPS[a.group]
    for name in names:
        if name not in REGISTRY:
            raise SystemExit(f"metric không có: {name}; có: {sorted(REGISTRY)}")
        ds = DATASETS_OVERRIDE.get(name, a.datasets or ALL_DATASETS)
        pairs = select_pairs(ds, a.split, a.subset, not a.no_r_as_cpos)
        kw, desc = {}, ""
        if getattr(REGISTRY[name], "uses_backbone", False):
            kw = {"backbone": a.backbone, "base_url": a.base_url, "run": a.run}
            desc = f" {a.backbone} run{a.run}"
        elif getattr(REGISTRY[name], "in_process_vllm", False):
            kw = {"dtype": a.dtype, "tensor_parallel_size": a.tp}
        header(f"{name}{desc}: {pairs['pair_key'].nunique()} cặp duy nhất "
               f"({', '.join(sorted(pairs['dataset'].unique()))}; subset={a.subset})")
        if pairs.empty:
            print("không có cặp nào")
            continue
        out = run_metric(name, pairs=pairs, limit=a.limit, chunk=a.chunk, **kw)
        print(f"-> {out}")
        _free_gpu()


def _free_gpu() -> None:
    """Release the previous metric's model before the next one loads (GREEN, then CRIMSON's vLLM)."""
    import gc
    import sys

    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
