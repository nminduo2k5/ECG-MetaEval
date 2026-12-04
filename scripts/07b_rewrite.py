"""🖥️ Mục 5.3(c): LLM viết lại C+ và C- (riêng rẽ) bằng mô hình KHÁC HỌ với mọi backbone judge.

Luồng B, hàng đợi số 4. Bật server mô hình viết lại trước (scripts/serve_vllm.sh rewriters main), rồi:

    python scripts/07b_rewrite.py --role main          [--tag _pilot] [--base-url http://localhost:8000/v1]
    python scripts/07b_rewrite.py --role third_family  [--tag _pilot]    # ~10% bộ ba, họ thứ ba (Mistral)

Chạy lại an toàn: yêu cầu đã có trong log được bỏ qua. Xong cả hai vai: python scripts/07_ecgerr.py finalize --tag ...
"""
from __future__ import annotations

import argparse

from _common import header

from ecgmeta.config import PATHS, models
from ecgmeta.ecgerr.rewrite import run_rewrite


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", choices=["main", "third_family"], required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    a = ap.parse_args()
    pend = PATHS.ecgerr_dir / f"llm_pending{a.tag}.parquet"
    if not pend.exists():
        raise SystemExit(f"thiếu {pend}: chạy scripts/07_ecgerr.py pilot|full trước")
    cfg = models()["rewriters"][a.role]
    header(f"Viết lại [{a.role}] bằng {cfg['hf_id']} ({cfg['family']}) — server {a.base_url}")
    judge_fams = {v.get("family") for v in models()["judges"].values()}
    if cfg["family"] in judge_fams:
        raise SystemExit(f"Họ {cfg['family']} trùng họ một backbone judge {sorted(judge_fams)}: vi phạm thiết kế (mục 6.2)")
    out = run_rewrite(pend, a.role, a.base_url)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
