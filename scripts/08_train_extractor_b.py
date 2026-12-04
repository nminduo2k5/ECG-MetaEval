"""🖥️ Mục 6.3 (hàng đợi luồng A số 3, 1-3 giờ): huấn luyện bộ trích nhãn B và bản tái tạo F1-ECGBERT trên
fold 1-8 (không đụng fold 9-10), chọn ngưỡng trên 20% fold 8, báo F1 của B trên fold 9 ngoài tập gốc.

    python scripts/08_train_extractor_b.py [--epochs 4] [--seed 0]
    python scripts/08_train_extractor_b.py --eval-only
"""
from __future__ import annotations

import argparse
import time

from _common import header, show

from ecgmeta.config import PATHS
from ecgmeta.data.structured import build_records, load_records, save_records
from ecgmeta.io_utils import log_run
from ecgmeta.splits import split_map


def all_records() -> dict[int, dict]:
    path = PATHS.ecgerr_dir / "structured_all.jsonl"
    if not path.exists():
        print("dựng bản ghi cấu trúc cho toàn PTB-XL (một lần) ...")
        save_records(build_records(None, split_map()), path)
    return load_records(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-only", action="store_true")
    a = ap.parse_args()
    from ecgmeta.extractor_b.train import evaluate_fold9, train_all

    recs = all_records()
    pool = set(split_map())
    if not a.eval_only:
        t0 = time.time()
        info = train_all(recs, epochs=a.epochs, seed=a.seed)
        log_run(task="train:extractor_b+f1_ecgbert_repro", model=info["extractor_b"].get("base_model", ""),
                seed=a.seed, seconds=round(time.time() - t0, 1), output=str(PATHS.checkpoints_dir),
                notes=f"epochs={a.epochs}")
        print({k: {kk: v.get(kk) for kk in ("n_train", "n_labels", "val_micro_f1")} for k, v in info.items()})
    header("F1 của bộ trích B trên fold 9 (ngoài tập gốc)")
    show(evaluate_fold9(recs, pool))


if __name__ == "__main__":
    main()
