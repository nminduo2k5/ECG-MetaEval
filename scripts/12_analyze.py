"""Mục 9-10, 13: thống kê E1-E9, mô hình hỗn hợp, hình F1-F6, RESULTS.md. Mọi bảng -> outputs/tables/ (CSV + MD).

    python scripts/12_analyze.py e1 e2 e3 e4 e6 e7 e8 e9     # 17/12
    python scripts/12_analyze.py e5 figures mixed             # 18/12
    python scripts/12_analyze.py --results                    # 19/12: RESULTS.md
    python scripts/12_analyze.py all                          # tất cả, rồi RESULTS.md
    python scripts/12_analyze.py e2 --split dev               # xem trên dev (trong lúc chỉnh, không báo cáo)
    python scripts/12_analyze.py e6-precision                 # sau pilot ECGJudge trên dev_tuning, TRƯỚC judge-frozen
"""
from __future__ import annotations

import argparse
import traceback

import pandas as pd
from _common import header, show

from ecgmeta.config import PATHS

STEPS = ["e1", "e2", "e3", "e4", "e5", "e6", "e7", "e8", "e9", "mixed", "figures"]
# dev-only steps, never part of "all": e6-precision = H7a pilot rule (RULES.md mục 9.3, DATA-10)
DEV_STEPS = ["e6-precision"]


def run_mixed() -> None:
    from ecgmeta.experiments.common import available_metrics, triple_scores
    from ecgmeta.stats import mixed

    parts = []
    for m in available_metrics():
        ts = triple_scores(m)
        if ts.empty or ts["s_pos"].isna().all():
            continue
        parts.append(ts[ts["split"] == "heldout"].assign(metric=m))
    if not parts:
        print("chưa có điểm nào")
        return
    d = mixed.detection_frame(pd.concat(parts, ignore_index=True))
    cols = ["detected", "metric", "error_type", "realization", "ecg_id"]
    mixed.export_for_r(d[cols], "main")
    out_main = mixed.run_r("main")
    # E4: measurement errors (L1/L2) + delta_norm (|delta| / L0 tolerance of the field) + crosses_threshold, from
    # the triple metadata; 'field' tells PR from QRS inside the interval type
    t = pd.read_parquet(PATHS.ecgerr_dir / "triples.parquet", columns=["triple_id", "delta", "field", "crosses_threshold"])
    e4 = (d[d["error_type"].isin(["interval", "qtc", "axis", "hr"])]
          .merge(t, on="triple_id", how="left").dropna(subset=["delta", "crosses_threshold"]))
    if len(e4):
        mixed.export_for_r(e4[cols + ["delta", "field", "crosses_threshold"]], "e4")
        out_e4 = mixed.run_r("e4", e4=True)
    else:
        out_e4 = None
    if out_main is None:
        print("R/lme4 không có: dùng statsmodels BinomialBayesMixedGLM (ước lượng Bayes xấp xỉ, ghi rõ khi báo cáo)")
        res = mixed.fit_python(d)
        (PATHS.tables_dir / "mixed_main_bayes_vb.txt").write_text(str(res.summary()), encoding="utf-8")
        if len(e4):
            res4 = mixed.fit_python(e4, e4=True)
            (PATHS.tables_dir / "mixed_e4_bayes_vb.txt").write_text(str(res4.summary()), encoding="utf-8")
    print(f"mô hình hỗn hợp: {out_main or 'mixed_main_bayes_vb.txt'}; E4: {out_e4 or 'mixed_e4_bayes_vb.txt'}")


def run_precision() -> pd.DataFrame:
    """H7a pilot rule (RULES.md mục 9.3): projected 90% CI half-width of D_p(ECGJudge) - D_p(Struct-Rule) on the
    template part, from dev_tuning only. Log the result and any eval_set.n increase in LOG.md before judge-frozen."""
    from ecgmeta.experiments import e6

    out = e6.precision_check()
    show(out)
    if len(out) and bool(out.iloc[0].get("enlarge", False)):
        r = out.iloc[0]
        cap_txt = (f" (đã chạm trần {r.get('max_factor')} lần phần template; nửa độ rộng dự kiến ở trần = "
                   f"{r.get('halfwidth_at_cap')})") if bool(r.get("capped", False)) else ""
        print(f"-> nửa độ rộng dự kiến > ngưỡng: tăng eval_set.n lên {r.get('eval_n_needed')} "
              f"trước judge-frozen{cap_txt}, rồi ghi vào LOG.md (trần: phần template tối đa gấp đôi, "
              "thầy duyệt 06/12/2026)")
    return out


def run_step(step: str, split: str) -> None:
    from ecgmeta.experiments import e1, e2, e3, e4, e5, e6, e7, e8, e9

    header(step.upper())
    out: dict | None = None
    if step == "e1":
        out = e1.run()
    elif step == "e2":
        out = e2.run(split=split)
    elif step == "e3":
        out = e3.run(split=split)
    elif step in ("e4", "e5", "e6", "e7", "e8", "e9"):
        out = {"e4": e4.run, "e5": e5.run, "e6": e6.run, "e7": e7.run, "e8": e8.run, "e9": e9.run}[step]()
    elif step == "mixed":
        run_mixed()
        return
    elif step == "e6-precision":
        run_precision()
        return
    elif step == "figures":
        from ecgmeta.figures.make_figures import make_all

        failed = make_all()
        print("figures/F1-F6 (.png + .pdf); hình thiếu bảng đầu vào thì bỏ qua")
        if failed:
            raise RuntimeError(f"Hình lỗi: {failed}")
        return
    for k, v in (out or {}).items():
        if isinstance(v, pd.DataFrame) and len(v):
            print(f"\n-- {k} ({len(v)} dòng)")
            show(v.drop(columns=[c for c in v.columns if c == "boot"], errors="ignore"), n=25)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("steps", nargs="*", choices=STEPS + DEV_STEPS + ["all"])
    ap.add_argument("--split", default="heldout", choices=["heldout", "dev"])
    ap.add_argument("--results", action="store_true", help="viết RESULTS.md từ các bảng đã có")
    a = ap.parse_args()
    steps = STEPS if "all" in a.steps else a.steps
    failed = []
    for s in steps:
        try:
            run_step(s, a.split)
        except FileNotFoundError as e:
            print(f"[bỏ qua {s}] thiếu dữ liệu: {e}")
            failed.append(s)
        except Exception:
            traceback.print_exc()
            failed.append(s)
    if a.results or "all" in a.steps:
        from ecgmeta.experiments.results import verdicts, write

        write()
        header("RESULTS.md: giả thuyết")
        for k, v in verdicts().items():
            print(f"{k:4s} {v}")
    if failed:
        print(f"\nbước lỗi / thiếu dữ liệu: {failed}")


if __name__ == "__main__":
    main()
