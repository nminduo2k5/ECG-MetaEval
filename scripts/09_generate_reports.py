"""🖥️ E7 / E9 (luồng B, hàng đợi số 1-2): 3 mô hình sinh báo cáo x 1.000 ECG fold 10 x {ECG thật, tín hiệu
xóa về 0, ECG bệnh nhân khác}. Chạy 100 ECG của E9 (ECG thật) TRƯỚC để sinh viên y có việc từ 08/12.

    # 0) vẽ ảnh bằng bộ vẽ của chính mô hình (CPU, Linux; render_profiles trong configs/models.yaml)
    python scripts/09_generate_reports.py render --model GEM --set e7 --conditions real zeroed swap         --render-py /content/venv-render/bin/python --tool-dir /content/GEM
    # 1) E9 trước (mỗi mô hình; bật server vision của mô hình đó nếu adapter = openai_vision)
    python scripts/09_generate_reports.py run --model PULSE-7B --set e9 --conditions real
    # 2) phần còn lại của E7
    python scripts/09_generate_reports.py run --model PULSE-7B --set e7 --conditions real zeroed swap
    # adapter = command, mẫu theo lô (nạp mô hình một lần cho mọi ECG còn thiếu; chạy lại thì làm tiếp phần còn lại):
    #   --command "python scripts/generators/<mô hình>.py --manifest {manifest}"
    # Mẫu theo từng ECG ({image} {signal} {wfdb} {out}) vẫn chạy được nhưng nạp lại mô hình mỗi lần.
    # Đầu vào giống hệt (ECG bệnh nhân khác = đầu vào thật của ECG đối tác; tín hiệu 0 = một bản ghi 0 chung) chỉ
    # gọi mô hình một lần; các mục còn lại ghi lại báo cáo đó kèm reused_from (run_generators.input_id).
    # 3) gộp báo cáo + tham chiếu R -> outputs/generation/reports.parquet ; bảng gán nhãn E9
    python scripts/09_generate_reports.py collect
    python scripts/09_generate_reports.py e9-sheets
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd
from _common import header, show

from ecgmeta.config import PATHS, experiments, models
from ecgmeta.data.structured import build_records, load_records, save_records
from ecgmeta.generation import run_generators as G
from ecgmeta.splits import split_map


def _ids(which: str) -> list[int]:
    return sorted(int(x) for x in pd.read_csv(PATHS.splits_dir / f"{which}.csv")["ecg_id"])


def e7_records() -> dict[int, dict]:
    """Structured records for every E7 ECG (some fold-10 ECGs are outside the base pool)."""
    path = PATHS.ecgerr_dir / "structured_e7.jsonl"
    if not path.exists():
        save_records(build_records(_ids("e7"), split_map()), path)
    return load_records(path)


def cmd_run(a) -> None:
    cfg = models()["report_generators"][a.model]
    if str(cfg.get("hf_id", "")).startswith("TODO"):
        raise SystemExit(f"configs/models.yaml: {a.model} chưa có hf_id")
    ids = _ids(a.set)
    if a.set == "e7" and a.skip_e9:
        ids = sorted(set(ids) - set(_ids("e9")))
    man = G.prepare_model_inputs(a.model, ids, a.conditions)
    header(f"{a.model}: {len(man)} lần sinh ({len(ids)} ECG x {a.conditions})")
    adapter = a.adapter or cfg.get("adapter", "openai_vision")
    if adapter == "openai_vision":
        out = G.generate_openai_vision(a.model, man, a.base_url, max_tokens=a.max_tokens)
    else:
        command = a.command or cfg.get("command")
        if not command:
            raise SystemExit("adapter command cần --command (hoặc khóa command trong configs/models.yaml)")
        out = G.generate_command(a.model, man, command)
    print(f"-> {out or '(không còn gì để chạy)'}")


def cmd_render(a) -> None:
    from ecgmeta.generation.inputs import render

    cfg = models()["report_generators"][a.model]
    if not cfg.get("render"):
        raise SystemExit(f"{a.model} không có bộ vẽ riêng (render): `run` dùng ảnh của dự án (plot_ecg.py)")
    idx = render(cfg["render"], _ids(a.set), a.conditions, a.render_py, a.tool_dir,
                 fs=int(cfg.get("sampling_rate", 500)))
    header(f"{cfg['render']}: {len(idx)} ảnh trong index.csv ({int(idx['rendered'].astype(bool).sum())} vừa vẽ)")


def cmd_collect() -> None:
    recs = e7_records()
    keys = sorted(p.name for p in (PATHS.generation_dir / "raw").iterdir() if p.is_dir())
    refs = G.reference_reports(recs, _ids("e7"))
    rep = G.collect_reports(keys, refs)
    header(f"reports.parquet: {len(rep)} báo cáo")
    if len(rep):
        tab = rep.groupby(["model", "condition"]).agg(n=("text", "size"), n_distinct=("text", "nunique")).reset_index()
        show(tab)
        n_e9 = rep[(rep["condition"] == "real") & rep["ecg_id"].isin(_ids("e9"))].groupby("model").size()
        print(f"E9 (ECG thật) theo mô hình: {n_e9.to_dict()} (cần {experiments()['e9']['n_ecg']} mỗi mô hình)")


def cmd_e9_sheets() -> None:
    from ecgmeta.experiments.e9 import make_sheets

    sheet, second = make_sheets()
    print(f"annotations/E9_annotation.csv: {len(sheet)} báo cáo (mô hình ẩn tên A/B/C); "
          f"annotations/E9_annotation_second.csv: {len(second)} báo cáo cho người thứ hai. "
          "Bản điền xong lưu *_filled.csv")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--model", required=True)
    r.add_argument("--set", choices=["e9", "e7"], default="e9")
    r.add_argument("--conditions", nargs="+", default=["real"], choices=experiments()["e7"]["conditions"])
    r.add_argument("--skip-e9", action="store_true", help="với --set e7: bỏ ECG của E9 nếu đã chạy (thật ra log tự bỏ qua)")
    r.add_argument("--adapter", choices=["openai_vision", "command"], default=None)
    r.add_argument("--command", default=None)
    r.add_argument("--base-url", default="http://localhost:8000/v1")
    r.add_argument("--max-tokens", type=int, default=768)
    d = sub.add_parser("render", help="vẽ ảnh bằng bộ vẽ của chính mô hình (render_profiles)")
    d.add_argument("--model", required=True)
    d.add_argument("--set", choices=["e9", "e7"], default="e9")
    d.add_argument("--conditions", nargs="+", default=["real"], choices=experiments()["e7"]["conditions"])
    d.add_argument("--render-py", default=os.environ.get("RENDER_PY", "python"),
                   help="Python của venv bộ vẽ (scripts/generators/setup_render.sh); mặc định $RENDER_PY")
    d.add_argument("--tool-dir", required=True, type=Path, help="thư mục repo của bộ vẽ, đúng commit đã ghim")
    sub.add_parser("collect")
    sub.add_parser("e9-sheets")
    a = ap.parse_args()
    {"run": lambda: cmd_run(a), "render": lambda: cmd_render(a), "collect": cmd_collect,
     "e9-sheets": cmd_e9_sheets}[a.cmd]()


if __name__ == "__main__":
    main()
