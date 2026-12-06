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
    python scripts/11_run_metric.py --group rubrics --backbone q30b_4bit --subset e5          # 🖥️ E5 (run0)
    python scripts/11_run_metric.py --group rubrics --backbone medgemma27b_4bit --subset e5_medgemma  # 🖥️ E5 MedGemma
    python scripts/11_run_metric.py --group rubrics --backbone q30b_4bit --subset e9          # 🖥️ H5: báo cáo E9
    python scripts/11_run_metric.py --write-medgemma-subset    # CPU, ở nhà, sau rules-frozen + eval-sets: splits/e5_medgemma.csv

E5 rút gọn (quyết định ngân sách 06/12/2026): backbone main chạy 3 lần (run0 = bước 6 luồng A), backbone khác 1 lần
(run0), MedGemma chỉ chấm splits/e5_medgemma.csv: 2.000 bộ ba rút từ splits/eval5000.csv bằng seed
seeds.e5_medgemma, phân tầng theo eval_set.stratify. Danh sách rút CHỈ từ ID và nhãn tầng, không đọc điểm metric nào.
--subset e9: tập E7, điều kiện ECG thật, ecg_id trong splits/e9.csv (H5: xếp hạng 3 mô hình theo từng backbone).
--shard i/n: chỉ các cặp có int(sha256(pair_key)[:8], 16) % n == i (chia một stage cho hai phiên CÙNG lớp số học).
"""
from __future__ import annotations

import argparse
import hashlib

import pandas as pd
from _common import header

from ecgmeta.config import PATHS, experiments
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


def _e5_cfg() -> dict:
    return experiments().get("e5") or {}


def draw_medgemma_subset(ev: pd.DataFrame, n: int, seed: int, strata: list[str]) -> pd.DataFrame:
    """n triples of eval5000 (`ev`: triple_id + stratum columns), proportional to each stratum (largest remainder,
    ties by stratum order), drawn with `seed`. Reads IDs and strata only: never a score."""
    import numpy as np

    ev = ev.sort_values("triple_id").reset_index(drop=True)
    if n >= len(ev):
        return ev
    strata = [c for c in strata if c in ev.columns]
    if not strata:
        return ev.sample(n=n, random_state=seed).sort_values("triple_id").reset_index(drop=True)
    sizes = ev.groupby(strata, sort=True).size()
    quota = sizes * n / len(ev)
    take = np.floor(quota).astype(int)
    rest = n - int(take.sum())
    order = sorted(range(len(quota)), key=lambda i: (-(quota.iloc[i] - take.iloc[i]), i))
    for i in order[:rest]:
        take.iloc[i] += 1
    parts = [g.sample(n=int(take.loc[k]), random_state=seed) for k, g in ev.groupby(strata, sort=True)
             if int(take.loc[k]) > 0]
    return pd.concat(parts).sort_values("triple_id").reset_index(drop=True)


def medgemma_subset_frame() -> pd.DataFrame:
    """The MedGemma subset drawn from splits/eval5000.csv (deterministic)."""
    cfg, ex = _e5_cfg(), experiments()
    p = PATHS.splits_dir / "eval5000.csv"
    if not p.exists():
        raise SystemExit("thiếu splits/eval5000.csv: python scripts/07_ecgerr.py eval-sets")
    ev = pd.read_csv(p)
    strata = list((ex.get("eval_set") or {}).get("stratify") or [])
    sub = draw_medgemma_subset(ev[["triple_id", *[c for c in strata if c in ev.columns]]],
                               int(cfg.get("medgemma_n", 2000)), int(ex["seeds"]["e5_medgemma"]), strata)
    return sub


def medgemma_ids() -> set[str]:
    """triple_ids of splits/<e5.medgemma_subset>. The file must be the deterministic draw: a file that differs
    (eval5000 rebuilt, hand edit) is refused."""
    name = str(_e5_cfg().get("medgemma_subset") or "")
    if not name:
        raise SystemExit("configs/experiments.yaml: thiếu e5.medgemma_subset")
    p = PATHS.splits_dir / name
    want = set(medgemma_subset_frame()["triple_id"])
    if not p.exists():
        raise SystemExit(f"thiếu splits/{name}: python scripts/11_run_metric.py --write-medgemma-subset "
                         "(ở nhà, rồi commit trước stage held-out đầu tiên)")
    have = set(pd.read_csv(p)["triple_id"])
    if have != want:
        raise SystemExit(f"splits/{name} khác với lần rút từ eval5000.csv (seed e5_medgemma): {len(have ^ want)} "
                         "triple_id lệch. Không sửa tay danh sách này.")
    return have


def write_medgemma_subset() -> Path:
    name = str(_e5_cfg().get("medgemma_subset") or "")
    if not name:
        raise SystemExit("configs/experiments.yaml: thiếu e5.medgemma_subset")
    p = PATHS.splits_dir / name
    sub = medgemma_subset_frame()
    if p.exists():
        if set(pd.read_csv(p)["triple_id"]) == set(sub["triple_id"]):
            print(f"splits/{name}: đã có, trùng lần rút ({len(sub)} bộ ba)")
            return p
        raise SystemExit(f"splits/{name} đã có và khác lần rút: không ghi đè (golden rule 3)")
    sub.to_csv(p, index=False, lineterminator="\n")
    print(f"-> splits/{name}: {len(sub)} bộ ba (commit file này trước stage held-out đầu tiên)")
    return p


def e9_ecg_ids() -> set[int]:
    p = PATHS.splits_dir / "e9.csv"
    if not p.exists():
        raise SystemExit("thiếu splits/e9.csv: python scripts/03_make_splits.py")
    return set(int(x) for x in pd.read_csv(p)["ecg_id"])


def shard_filter(p: pd.DataFrame, shard: str | None) -> pd.DataFrame:
    """Rows whose pair_key falls in shard 'i/n' (by sha256 of the key: one pair_key, one shard, any key format)."""
    if not shard:
        return p
    try:
        i, n = (int(x) for x in shard.split("/"))
        assert 0 <= i < n
    except (ValueError, AssertionError):
        raise SystemExit(f"--shard phải có dạng i/n với 0 <= i < n (nhận {shard!r})") from None
    return p[[int(hashlib.sha256(k.encode("utf-8")).hexdigest()[:8], 16) % n == i for k in p["pair_key"]]]


def select_pairs(datasets: list[str], split: str | None, subset: str, r_as_cpos: bool,
                 shard: str | None = None) -> pd.DataFrame:
    return shard_filter(_select_pairs(datasets, split, subset, r_as_cpos), shard)


def _select_pairs(datasets: list[str], split: str | None, subset: str, r_as_cpos: bool) -> pd.DataFrame:
    if subset == "e9":
        # H5 (DATA-01 / METR-04): the E9 reports = dataset e7, condition real (not the fixed template), E9 ECGs
        p = load_pairs(["e7"], split)
        cond = p["which"].astype(str).str.split("|", n=1).str[1]
        return p[(cond == "real") & p["ecg_id"].astype(int).isin(e9_ecg_ids())]
    p = load_pairs(datasets, split)
    if not r_as_cpos:
        p = p[p["which"] != "R_as_Cpos"]
    if subset == "all":
        return p
    ids: set[str] = set()
    if subset in ("eval5000", "e5", "e6"):
        ids |= _ids("eval5000")
    if subset == "e5_medgemma":
        ids |= medgemma_ids()
    if subset in ("dev_tuning", "e5", "e6", "e5_medgemma"):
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
    g.add_argument("--write-medgemma-subset", action="store_true",
                   help="ghi splits/<e5.medgemma_subset> (CPU, ở nhà, sau eval-sets) rồi thoát")
    ap.add_argument("--datasets", nargs="+", default=None, choices=ALL_DATASETS)
    ap.add_argument("--split", choices=["dev", "heldout", "none"], default=None)
    ap.add_argument("--subset", choices=["all", "eval5000", "dev_tuning", "e5", "e6", "e5_medgemma", "e9"],
                    default="all",
                    help="eval5000: 5.000 bộ ba held-out (+ đối chứng); dev_tuning: chỉnh ECGJudge; "
                         "e5/e6: eval5000 + dev_tuning (để tính δ của FAR trên dev); e5_medgemma: 2.000 bộ ba cố "
                         "định của MedGemma + dev_tuning; e9: báo cáo E9 (tập e7, ECG thật, splits/e9.csv)")
    ap.add_argument("--shard", default=None, help="i/n: chỉ phần i của n (theo pair_key)")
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
    if a.write_medgemma_subset:
        write_medgemma_subset()
        return

    from ecgmeta.metrics import all_metrics  # noqa: F401  (fills REGISTRY)

    names = a.metric or GROUPS[a.group]
    for name in names:
        if name not in REGISTRY:
            raise SystemExit(f"metric không có: {name}; có: {sorted(REGISTRY)}")
        ds = DATASETS_OVERRIDE.get(name, a.datasets or ALL_DATASETS)
        pairs = select_pairs(ds, a.split, a.subset, not a.no_r_as_cpos, a.shard)
        kw, desc = {}, ""
        if getattr(REGISTRY[name], "uses_backbone", False):
            kw = {"backbone": a.backbone, "base_url": a.base_url, "run": a.run}
            desc = f" {a.backbone} run{a.run}"
        elif getattr(REGISTRY[name], "in_process_vllm", False):
            kw = {"dtype": a.dtype, "tensor_parallel_size": a.tp}
        header(f"{name}{desc}: {pairs['pair_key'].nunique()} cặp duy nhất "
               f"({', '.join(sorted(pairs['dataset'].unique()))}; subset={a.subset}"
               f"{'; shard ' + a.shard if a.shard else ''})")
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
