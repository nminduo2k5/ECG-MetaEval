"""Chạy thử CRIMSON (mã gốc) trên GPU hiện tại trước khi chấm thật (RULES.md quyết định 22).

Gói gốc cố định bfloat16, cần GPU có compute capability ≥ 8.0 (L4, A100). T4 (Colab/Kaggle) không có bfloat16; vLLM
từ chối float16 với mô hình này (gemma3_text), còn float32 không vừa một T4 16 GB. Trên T4 chỉ chạy được float32
chia trên hai GPU (Kaggle 2×T4). CRIMSONMetric kiểm tra dtype, bộ nhớ GPU và phiên bản transformers/vLLM trước khi
tải mô hình (transfer.check_crimson_runtime).
Script chấm vài cặp báo cáo tự viết (không đụng dữ liệu held-out; --dev-pairs lấy thêm cặp dev ∩ loại lỗi dev).
Thoát với mã 1 nếu dtype này làm hỏng mô hình:
  - một trong 6 cặp cố định có câu trả lời rỗng hoặc không đọc được JSON;
  - quá DEV_FAIL_TOLERANCE cặp dev không đọc được (gói gốc coi vài câu hỏng là bình thường: in cảnh báo, điểm rỗng);
  - có điểm ngoài [-1, 1];
  - hai cặp giống hệt nhau < 0,9;
  - cặp bịa phát hiện khẩn cấp >= 0.
Mọi câu trả lời thô -> outputs/raw/crimson/_smoke/<thời điểm>.jsonl (không ghi đè).

    python scripts/14_crimson_smoke.py                          # dtype auto: bfloat16 nếu GPU hỗ trợ, không thì float32
    CUDA_VISIBLE_DEVICES=0,1 python scripts/14_crimson_smoke.py --dtype float32 --tp 2   # Kaggle 2×T4
    python scripts/14_crimson_smoke.py --dev-pairs 200          # thêm 200 cặp dev để so hai dtype
    python scripts/14_crimson_smoke.py --compare A.jsonl B.jsonl   # so hai lần chạy (vd. bfloat16 với float32 trên L4)
"""
from __future__ import annotations

import argparse
import math

from _common import header

from ecgmeta.config import PATHS
from ecgmeta.io_utils import read_jsonl, timestamped, vllm_version, write_jsonl

DEV_FAIL_TOLERANCE = 0.05   # tỷ lệ cặp dev không đọc được tối đa trước khi coi dtype này là hỏng
IDENTICAL = "sinus rhythm. left axis deviation. left anterior fascicular block. non-specific st-t changes in v5, v6."
# case -> (reference, candidate)
CASES = {
    "identical_normal": ("sinus rhythm. normal ecg.", "sinus rhythm. normal ecg."),
    "identical_abnormal": (IDENTICAL, IDENTICAL),
    "missing": ("sinus rhythm. complete right bundle branch block. inferior myocardial infarction, age undetermined.",
                "sinus rhythm. complete right bundle branch block."),
    "false_urgent": ("sinus rhythm. normal ecg.",
                     "atrial fibrillation with rapid ventricular response. acute anterior st elevation myocardial infarction."),
    "paraphrase": ("sinus bradycardia. first degree av block.",
                   "sinus rhythm with a slow rate. prolonged pr interval, first-degree atrioventricular block."),
    "measurement": ("sinus rhythm. qtc 520 ms, prolonged.", "sinus rhythm. qtc 430 ms, normal."),
}


def dev_pairs(n: int) -> list[tuple[str, str, str]]:
    """n pairs (pair_key order) on dev ECGs x dev error types only (golden rule 2)."""
    import pandas as pd

    from ecgmeta.guard import assert_tuning_only
    from ecgmeta.metrics.pairs import load_pairs

    ids = set(pd.read_csv(PATHS.splits_dir / "dev_tuning.csv")["triple_id"])
    p = load_pairs(["ecgerr"], "dev")
    p = p[p["item_id"].isin(ids) & (p["which"] != "R_as_Cpos")]
    assert_tuning_only(p, "CRIMSON smoke test")
    p = p.drop_duplicates("pair_key").sort_values("pair_key").head(n)
    return [(f"dev:{k}", r, c) for k, r, c in zip(p["pair_key"], p["ref"], p["cand"])]


def run(a) -> int:
    from ecgmeta.metrics.transfer import CRIMSONMetric

    items = [(k, r, c) for k, (r, c) in CASES.items()] + (dev_pairs(a.dev_pairs) if a.dev_pairs else [])
    m = CRIMSONMetric(dtype=a.dtype, tensor_parallel_size=a.tp)
    header(f"CRIMSON smoke: {len(items)} cặp, dtype {m.resolved_dtype} (gói gốc: bfloat16), tp {m.tensor_parallel_size}")
    res = m.score_batch([c for _, _, c in items], [r for _, r, _ in items])
    out = timestamped(PATHS.raw_dir / "crimson" / "_smoke")
    rows = [{"case": k, "ref": r, "cand": c, "score": x.score, "response": x.raw.get("response"),
             "error": x.raw.get("error"), "dtype": m.resolved_dtype, "tensor_parallel_size": m.tensor_parallel_size,
             "gpu": x.meta.get("gpu"), "vllm": vllm_version(), "config": m.config()}
            for (k, r, c), x in zip(items, res)]
    write_jsonl(out, rows)
    s = {row["case"]: row["score"] for row in rows}
    for row in rows[:len(CASES)]:
        print(f"  {row['case']:<20} {row['score']}" + (f"  LỖI: {row['error']}" if row["error"] else ""))
    hard, soft = [], []
    failed = [row["case"] for row in rows if row["score"] is None or not (row["response"] or "").strip()]
    fixed = [k for k in failed if k in CASES]
    if fixed:
        hard.append(f"cặp cố định rỗng / không đọc được JSON: {fixed}")
    n_dev = len(rows) - len(CASES)
    if n_dev:
        dev_bad = [k for k in failed if k not in CASES]
        rate = len(dev_bad) / n_dev
        print(f"  cặp dev không đọc được: {len(dev_bad)}/{n_dev} = {rate:.1%} (ngưỡng {DEV_FAIL_TOLERANCE:.0%})")
        if rate > DEV_FAIL_TOLERANCE:
            hard.append(f"{len(dev_bad)}/{n_dev} cặp dev không đọc được > {DEV_FAIL_TOLERANCE:.0%}: {dev_bad[:5]}")
    off = [k for k, v in s.items() if v is not None and not (math.isfinite(v) and -1 <= v <= 1)]
    if off:
        hard.append(f"điểm ngoài [-1, 1]: {off}")
    for k in ("identical_normal", "identical_abnormal"):
        if s[k] is not None and s[k] < 0.9:
            hard.append(f"{k} = {s[k]} < 0,9")
    if s["false_urgent"] is not None and s["false_urgent"] >= 0:
        hard.append(f"false_urgent = {s['false_urgent']} >= 0")
    ok = {k: v for k, v in s.items() if v is not None}
    if {"missing", "identical_abnormal"} <= ok.keys() and ok["missing"] >= ok["identical_abnormal"]:
        soft.append("missing không thấp hơn identical_abnormal")
    if {"paraphrase", "false_urgent"} <= ok.keys() and ok["paraphrase"] <= ok["false_urgent"]:
        soft.append("paraphrase không cao hơn false_urgent")
    print(f"\nĐầu ra thô: {out}")
    for w in soft:
        print(f"[cảnh báo] {w}")
    for h in hard:
        print(f"[HỎNG] {h}")
    if hard:
        print("-> Không chấm CRIMSON bằng dtype này. Dùng GPU có bfloat16 (L4, A100) hoặc --dtype float32 --tp 2.")
        return 1
    print("-> Đạt. Ghi dtype, GPU và file này vào LOG.md trước khi chấm thật.")
    return 0


def compare(a_path: str, b_path: str) -> int:
    a = {r["case"]: r for r in read_jsonl(a_path)}
    b = {r["case"]: r for r in read_jsonl(b_path)}
    common = [k for k in a if k in b and a[k]["ref"] == b[k]["ref"] and a[k]["cand"] == b[k]["cand"]]
    if not common:
        raise SystemExit("hai file không có cặp chung")
    da, db = next(iter(a.values()))["dtype"], next(iter(b.values()))["dtype"]
    both = [k for k in common if a[k]["score"] is not None and b[k]["score"] is not None]
    diffs = [abs(a[k]["score"] - b[k]["score"]) for k in both]
    same_text = sum(a[k]["response"] == b[k]["response"] for k in common)
    header(f"{da} ({a_path}) so với {db} ({b_path}): {len(common)} cặp chung")
    print(f"  câu trả lời giống hệt từng ký tự: {same_text}/{len(common)}")
    print(f"  chấm được ở cả hai: {len(both)}/{len(common)}")
    for name, d in ((da, a), (db, b)):
        n_fail = sum(d[k]["score"] is None for k in common)
        print(f"  không đọc được ở {name}: {n_fail}/{len(common)} = {n_fail / len(common):.1%}")
    if diffs:
        diffs.sort()
        print(f"  |Δ điểm|: trung bình {sum(diffs) / len(diffs):.4f}, trung vị {diffs[len(diffs) // 2]:.4f}, "
              f"lớn nhất {diffs[-1]:.4f}; điểm bằng nhau {sum(d == 0 for d in diffs)}/{len(diffs)}")
    return 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dtype", choices=["auto", "bfloat16", "float32"], default=None,
                    help="auto = bfloat16 nếu GPU hỗ trợ, không thì float32 (T4: cần --tp 2). vLLM từ chối float16")
    ap.add_argument("--tp", type=int, default=None)
    ap.add_argument("--dev-pairs", type=int, default=0)
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"))
    a = ap.parse_args()
    raise SystemExit(compare(*a.compare) if a.compare else run(a))


if __name__ == "__main__":
    main()
