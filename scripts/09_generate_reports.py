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

Pilot 20 ECG (DATA-08; mục 5.7, TABLE 24): --set pilot20 = 4 ECG mỗi siêu lớp của splits/e9.csv (rút bằng seed
e9_sample), chạy ĐẦU TIÊN cho từng mô hình (gpu_queue_B.sh pilot). Báo cáo pilot nằm cùng log với E9, nên lượt E9 sau
đó chỉ sinh 80 ECG còn lại (chỉ đúng khi cấu hình sinh không đổi sau pilot). Mỗi lượt `run` ghi tốc độ (giây / báo cáo)
và kiểm tra đầu ra vào outputs/generation/speed/<thời điểm>_<phiên>.jsonl; `speed` in bảng tổng hợp để chép vào LOG.md
làm mốc "chậm hơn 2 lần" của TABLE 24 (cột s_per_report_steady: tốc độ sau khi nạp xong mô hình; với 20 ECG,
thời gian nạp/tải trọng số chiếm phần lớn s_per_report của bộ sinh adapter command).
    python scripts/09_generate_reports.py run --model GEM --set pilot20 --conditions real --command "..."
    python scripts/09_generate_reports.py speed --set pilot20
--limit N: chỉ N ECG đầu (theo ecg_id) của tập, để thử nhanh.
"""
from __future__ import annotations

import argparse
import os
import statistics
import time
from pathlib import Path

import pandas as pd
from _common import header, show

from ecgmeta.config import PATHS, experiments, models
from ecgmeta.io_utils import read_jsonl, read_jsonl_dir, session_id, timestamped, write_jsonl
from ecgmeta.data.structured import build_records, load_records, save_records
from ecgmeta.generation import run_generators as G
from ecgmeta.splits import split_map


PILOT_PER_SUPERCLASS = 4
SETS = ["e9", "e7", "pilot20"]


def pilot20_ids(e9: pd.DataFrame | None = None) -> list[int]:
    """4 ECG per superclass of splits/e9.csv (seed e9_sample; superclass order of pool.superclasses)."""
    e9 = pd.read_csv(PATHS.splits_dir / "e9.csv") if e9 is None else e9
    seed = int(experiments()["seeds"]["e9_sample"])
    order = list(experiments()["pool"]["superclasses"])
    out: list[int] = []
    for sc in order + sorted(set(e9["superclass"]) - set(order)):
        g = e9[e9["superclass"] == sc].sort_values("ecg_id")
        if len(g):
            out += [int(x) for x in g.sample(n=min(PILOT_PER_SUPERCLASS, len(g)), random_state=seed)["ecg_id"]]
    return sorted(out)


def _ids(which: str) -> list[int]:
    if which == "pilot20":
        return pilot20_ids()
    return sorted(int(x) for x in pd.read_csv(PATHS.splits_dir / f"{which}.csv")["ecg_id"])


def sanity(rows: list[dict]) -> dict:
    """Output check of one generator's reports: ok / empty / distinct texts / median length (characters)."""
    texts = [r.get("text") for r in rows]
    ok = [t for t in texts if isinstance(t, str) and t.strip()]
    lens = [len(t) for t in ok]
    return {"n": len(rows), "ok": len(ok), "empty_or_failed": len(rows) - len(ok), "distinct": len(set(ok)),
            "median_chars": statistics.median(lens) if lens else None,
            "think_tags": sum("<think>" in t for t in ok)}


def steady_rate(batch_dir: Path | None, t0: float | None = None) -> dict:
    """Seconds per report once the model is loaded, from the finish times of the batch outputs (adapter=command:
    one process loads the weights, maybe downloading them first, then writes <key>.txt per item). The wall time
    of a 20-ECG pilot is dominated by that load, so it is not the TABLE 24 speed baseline; this rate is."""
    times = sorted(p.stat().st_mtime for p in Path(batch_dir).glob("*.txt")) if batch_dir and Path(batch_dir).is_dir()         else []
    out: dict = {"s_per_report_steady": None, "s_to_first_report": None}
    if len(times) >= 2:
        out["s_per_report_steady"] = round((times[-1] - times[0]) / (len(times) - 1), 2)
    if times and t0 is not None:
        out["s_to_first_report"] = round(times[0] - t0, 1)
    return out


def speed_row(model: str, set_name: str, conditions: list[str], n_items: int, seconds: float,
              out: Path | None, t0: float | None = None) -> dict:
    """Seconds per report of one `run` (model calls only: reports reused for an identical input are not timed).
    s_per_report = wall time / calls (includes the model load for adapter=command); s_per_report_steady = the rate
    after the first report (adapter=command batches; for openai_vision the server is up before the clock starts,
    so s_per_report is already the steady rate)."""
    rows = list(read_jsonl(out)) if out and Path(out).exists() else []
    calls = [r for r in rows if not r.get("reused_from")]
    n_calls = len(calls)
    batch = PATHS.generation_dir / "tmp" / model / Path(out).stem if out else None
    return {"model": model, "set": set_name, "conditions": conditions, "n_items": n_items, "n_logged": len(rows),
            "n_model_calls": n_calls, "seconds": round(seconds, 1),
            "s_per_report": round(seconds / n_calls, 2) if n_calls else None, **steady_rate(batch, t0),
            **sanity(calls), "profile": os.environ.get("ECGMETA_PROFILE", ""), "session": session_id(),
            "output": str(out or "")}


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
    if a.limit:
        ids = ids[:a.limit]
    man = G.prepare_model_inputs(a.model, ids, a.conditions)
    header(f"{a.model}: {len(man)} lần sinh ({len(ids)} ECG x {a.conditions})")
    adapter = a.adapter or cfg.get("adapter", "openai_vision")
    t0 = time.time()
    if adapter == "openai_vision":
        out = G.generate_openai_vision(a.model, man, a.base_url, max_tokens=a.max_tokens)
    else:
        command = a.command or cfg.get("command")
        if not command:
            raise SystemExit("adapter command cần --command (hoặc khóa command trong configs/models.yaml)")
        out = G.generate_command(a.model, man, command)
    print(f"-> {out or '(không còn gì để chạy)'}")
    if out:
        row = speed_row(a.model, a.set, a.conditions, len(man), time.time() - t0, out, t0=t0)
        write_jsonl(timestamped(PATHS.generation_dir / "speed"), [row])
        print(f"[tốc độ] {a.model}: {row['n_model_calls']} lần sinh, {row['seconds']} s, "
              f"{row['s_per_report']} s/báo cáo (sau khi nạp mô hình: {row['s_per_report_steady']}); "
              f"ok {row['ok']}/{row['n']}, rỗng/lỗi {row['empty_or_failed']}, "
              f"{row['distinct']} báo cáo khác nhau, trung vị {row['median_chars']} ký tự")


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


def cmd_speed(a) -> None:
    """Speed rows of the runs on a set + an output check of every generator's logged reports on that set."""
    rows = [r for r in read_jsonl_dir(PATHS.generation_dir / "speed") if r.get("set") == a.set]
    if rows:
        header(f"tốc độ ({a.set}): giây / báo cáo theo lượt chạy")
        cols = ["model", "conditions", "n_model_calls", "seconds", "s_per_report", "s_per_report_steady",
                "s_to_first_report", "ok", "n", "distinct", "median_chars", "profile", "session"]
        df = pd.DataFrame(rows)
        show(df[[c for c in cols if c in df.columns]])
        print("mốc TABLE 24: s_per_report_steady (adapter command: bỏ thời gian nạp/tải mô hình); "
              "openai_vision: s_per_report")
    ids = set(_ids(a.set))
    raw = PATHS.generation_dir / "raw"
    out = []
    for d in sorted(p for p in raw.iterdir() if p.is_dir()) if raw.exists() else []:
        logged = [r for r in read_jsonl_dir(d) if r.get("condition") == "real" and int(r.get("ecg_id", -1)) in ids]
        latest = {int(r["ecg_id"]): r for r in logged}
        out.append({"model": d.name, "ecg_expected": len(ids), "ecg_logged": len(latest),
                    **sanity(list(latest.values()))})
    if out:
        header(f"kiểm tra đầu ra ({a.set}, ECG thật): chép bảng này vào LOG.md")
        show(pd.DataFrame(out))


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
    r.add_argument("--set", choices=SETS, default="e9")
    r.add_argument("--conditions", nargs="+", default=["real"], choices=experiments()["e7"]["conditions"])
    r.add_argument("--limit", type=int, default=None, help="chỉ N ECG đầu của tập (theo ecg_id)")
    r.add_argument("--skip-e9", action="store_true", help="với --set e7: bỏ ECG của E9 nếu đã chạy (thật ra log tự bỏ qua)")
    r.add_argument("--adapter", choices=["openai_vision", "command"], default=None)
    r.add_argument("--command", default=None)
    r.add_argument("--base-url", default="http://localhost:8000/v1")
    r.add_argument("--max-tokens", type=int, default=768)
    d = sub.add_parser("render", help="vẽ ảnh bằng bộ vẽ của chính mô hình (render_profiles)")
    d.add_argument("--model", required=True)
    d.add_argument("--set", choices=SETS, default="e9")
    d.add_argument("--conditions", nargs="+", default=["real"], choices=experiments()["e7"]["conditions"])
    d.add_argument("--render-py", default=os.environ.get("RENDER_PY", "python"),
                   help="Python của venv bộ vẽ (scripts/generators/setup_render.sh); mặc định $RENDER_PY")
    d.add_argument("--tool-dir", required=True, type=Path, help="thư mục repo của bộ vẽ, đúng commit đã ghim")
    sub.add_parser("collect")
    sub.add_parser("e9-sheets")
    sp = sub.add_parser("speed", help="giây / báo cáo và kiểm tra đầu ra (pilot 20 ECG: mốc TABLE 24)")
    sp.add_argument("--set", choices=SETS, default="pilot20")
    a = ap.parse_args()
    {"run": lambda: cmd_run(a), "render": lambda: cmd_render(a), "collect": cmd_collect,
     "e9-sheets": cmd_e9_sheets, "speed": lambda: cmd_speed(a)}[a.cmd]()


if __name__ == "__main__":
    main()
