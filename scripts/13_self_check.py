"""Mục 13 (19/12): tự kiểm tra trước khi gửi thầy. In ĐẠT / KHÔNG ĐẠT / CHƯA KIỂM được cho từng mục.

    python scripts/13_self_check.py
"""
from __future__ import annotations

import datetime as dt
import json
import re
import subprocess

import pandas as pd
from _common import ROOT, header

from ecgmeta.config import PATHS
from ecgmeta.guard import JUDGE_TAG, RULES_TAG, tag_exists

RESULTS: list[tuple[str, str, str]] = []


def record(item: str, status: str, detail: str = "") -> None:
    RESULTS.append((item, status, detail))


def git(*a: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True)


def _file_time(p) -> dt.datetime:
    m = re.match(r"(\d{8}T\d{6})", p.stem)
    return dt.datetime.strptime(m.group(1), "%Y%m%dT%H%M%S") if m else dt.datetime.fromtimestamp(p.stat().st_mtime)


def check_heldout_after_freeze() -> None:
    item = "Không có điểm held-out nào trước tag rules-frozen"
    if not tag_exists(RULES_TAG):
        record(item, "KHÔNG ĐẠT", "chưa có tag rules-frozen")
        return
    t_tag = dt.datetime.fromisoformat(git("log", "-1", "--format=%cI", RULES_TAG).stdout.strip()).replace(tzinfo=None)
    pp = PATHS.outputs_dir / "pairs.parquet"
    if not pp.exists():
        record(item, "CHƯA KIỂM", "chưa có outputs/pairs.parquet")
        return
    pairs = pd.read_parquet(pp, columns=["pair_key", "split"])
    ho = set(pairs.loc[pairs["split"] == "heldout", "pair_key"])
    bad = []
    for f in PATHS.raw_dir.rglob("*.jsonl"):
        if "_calls" in f.parts or _file_time(f) >= t_tag:
            continue
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                try:
                    if json.loads(line).get("pair_key") in ho:
                        bad.append(str(f.relative_to(PATHS.raw_dir)))
                        break
                except json.JSONDecodeError:
                    continue
    record(item, "KHÔNG ĐẠT" if bad else "ĐẠT", f"{len(bad)} file: {bad[:5]}" if bad else f"tag lúc {t_tag}")


def check_judge_frozen() -> None:
    item = "Không đổi prompt/code ECGJudge sau tag judge-frozen"
    if not tag_exists(JUDGE_TAG):
        record(item, "KHÔNG ĐẠT", "chưa có tag judge-frozen")
        return
    ch = [x for x in git("diff", "--name-only", JUDGE_TAG, "--", "prompts/ecgjudge", "prompts/single_judge",
                         "src/ecgmeta/judges").stdout.split() if x]
    record(item, "KHÔNG ĐẠT" if ch else "ĐẠT", ", ".join(ch))


def check_ci_ties() -> None:
    item = "Mỗi D_p có CI và tỷ lệ hòa"
    p = PATHS.tables_dir / "E2_cells_heldout.csv"
    if not p.exists():
        record(item, "CHƯA KIỂM", "chưa có E2_cells_heldout.csv")
        return
    t = pd.read_csv(p)
    miss = t[t["dp"].notna() & (t["lo"].isna() | t["hi"].isna() | t["ties"].isna())]
    record(item, "KHÔNG ĐẠT" if len(miss) else "ĐẠT", f"{len(miss)} ô thiếu" if len(miss) else f"{len(t)} ô")


def check_leak() -> None:
    item = "Không metric nào D_p = 1,0 trên mọi loại lỗi (nghi rò rỉ, ví dụ C+ = R)"
    p = PATHS.tables_dir / "E2_cells_heldout.csv"
    if not p.exists():
        record(item, "CHƯA KIỂM", "")
        return
    t = pd.read_csv(p)
    t = t[t["realization"] == "all"]
    sus = [m for m, g in t.groupby("metric") if len(g) > 1 and (g["dp"] >= 0.9999).all()]
    record(item, "CẦN XEM" if sus else "ĐẠT", ", ".join(sus))
    pp = PATHS.outputs_dir / "pairs.parquet"
    if pp.exists():
        e = pd.read_parquet(pp, columns=["dataset", "which", "cand", "ref"])
        e = e[(e["dataset"] == "ecgerr") & (e["which"] == "Cpos")]
        n = int((e["cand"] == e["ref"]).sum())
        record("ECGErr: không bộ ba nào có C+ == R", "KHÔNG ĐẠT" if n else "ĐẠT", f"{n} bộ ba" if n else "")


def check_example_2_7() -> None:
    item = "Tái hiện ví dụ mục 2.7 (ROUGE-L 0,700/0,650/0,585; BLEU 40,8/36,5/32,1)"
    fx = ROOT / "tests" / "fixtures" / "de_cuong_2_7.json"
    if not fx.exists():
        record(item, "CHƯA KIỂM", "chép R và 3 ứng viên của ví dụ 2.7 vào tests/fixtures/de_cuong_2_7.json")
        return
    from ecgmeta.metrics.base import get_metric

    d = json.loads(fx.read_text(encoding="utf-8"))
    rl, bl = get_metric("rougeL"), get_metric("bleu4")
    got_r = [round(rl.score(c, d["reference"]), 3) for c in d["candidates"]]
    got_b = [round(bl.score(c, d["reference"]), 1) for c in d["candidates"]]
    ok = got_r == d["expected_rougeL"] and got_b == d["expected_bleu"]
    record(item, "ĐẠT" if ok else "KHÔNG ĐẠT", f"ROUGE-L {got_r}, BLEU {got_b}")


def unlabelled_reconstructions(t: pd.DataFrame) -> list[str]:
    """Values of the metric / baseline / rubric columns naming a metric of RECONSTRUCTION_LABEL without its exact
    label (also at an E5 backbone, 'ce_f1@q30b_4bit/run0')."""
    from ecgmeta.experiments.common import RECONSTRUCTION_LABEL, base_metric

    bad = []
    for col in ("metric", "baseline", "rubric"):
        if col not in t:
            continue
        for v in sorted(set(t[col].dropna().astype(str))):
            lab = RECONSTRUCTION_LABEL.get(base_metric(v))
            if lab and not v.endswith(f"({lab})"):
                bad.append(v)
    return bad


def check_reconstruction_labels() -> None:
    item = 'Metric tái tạo mang đúng nhãn "bản tái tạo ..." trong mọi bảng (RULES.md mục 11)'
    bad = []
    for p in PATHS.tables_dir.glob("*.csv"):
        try:
            t = pd.read_csv(p)
        except Exception:
            continue
        hit = unlabelled_reconstructions(t)
        if hit:
            bad.append(f"{p.name}:{hit[:3]}")
    record(item, "KHÔNG ĐẠT" if bad else "ĐẠT", "; ".join(bad[:5]))


def _doc_files() -> list:
    """Documents a reader sees: README, RESULTS, RULES, markdown tables, and paper/ and docs/ if present."""
    files = [ROOT / "RESULTS.md", ROOT / "README.md", ROOT / "RULES.md", *PATHS.tables_dir.glob("*.md")]
    for d in ("paper", "docs"):
        if (ROOT / d).is_dir():
            files += sorted((ROOT / d).rglob("*.md"))
    return [p for p in files if p.exists()]


# claims that clinicians checked or labelled the benchmark (DATA-17); lines in an allowed context are skipped:
# PTB-XL / MIMIC labels made by cardiologists, the conditional E9 adjudicator, explicit denials
CLINICIAN_CLAIM = [
    re.compile(r"(clinician|physician|expert|cardiologist)s?[- ](annotated|labell?ed|reviewed|verified|checked|validated)", re.I),
    re.compile(r"(annotated|labell?ed|reviewed|verified|checked|validated) by (an? )?(clinician|physician|expert|cardiologist)", re.I),
    re.compile(r"bác sĩ( tim mạch)? (đã )?(gán nhãn|kiểm tra|xác nhận|duyệt|chấm)", re.I),
]
CLAIM_ALLOWED = re.compile(r"PTB-XL|SCP|MIMIC|nếu mời được|phân xử|adjudicat|if available|không cần bác sĩ|"
                           r"không gọi là|not (a )?physician|not called", re.I)


def wording_hits(files: list, patterns: list, allowed: re.Pattern | None = None) -> list[str]:
    hits = []
    for p in files:
        for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if allowed is not None and allowed.search(line):
                continue
            if any(pt.search(line) for pt in patterns):
                hits.append(f"{p.name}:{i}")
    return hits


def check_wording(files: list | None = None) -> None:
    files = _doc_files() if files is None else files
    item = 'Không có cụm "cardiologist-validated"'
    hits = wording_hits(files, [re.compile(r"cardiologist[- ]validated", re.I)])
    record(item, "KHÔNG ĐẠT" if hits else "ĐẠT", ", ".join(hits))
    item = "Không ghi bác sĩ / chuyên gia kiểm tra hay gán nhãn ECGErr (sinh viên y ghi đúng là sinh viên y)"
    hits = wording_hits(files, CLINICIAN_CLAIM, CLAIM_ALLOWED)
    record(item, "CẦN XEM" if hits else "ĐẠT", ", ".join(hits[:10]))


SEVERITY_PRIOR = "guideline-derived severity prior"
# the severity rubric is a prior fixed from AHA/ACCF/HRS, never a physician rating (proposal mục 6.1, ECGE-16)
PHYSICIAN_SEVERITY = [
    re.compile(r"(physician|cardiologist|clinician|expert)s?[- ](rated|assigned|graded|judged|derived) severit", re.I),
    re.compile(r"severit(y|ies)( levels?| ratings?)? (were |was |are |is )?(rated|assigned|graded|judged) by "
               r"(an? )?(physician|cardiologist|clinician|expert)", re.I),
    re.compile(r"mức nghiêm trọng (do|được) bác sĩ", re.I),
    re.compile(r"đánh giá (mức nghiêm trọng )?của bác sĩ", re.I),
]


def check_severity_prior(files: list | None = None) -> None:
    item = f'Rubric mức nghiêm trọng gọi là "{SEVERITY_PRIOR}", không gọi là đánh giá của bác sĩ'
    files = _doc_files() if files is None else files
    readers = [p for p in files if p.name != "RULES.md"]          # the paper / README, not the internal rules
    named = [p.name for p in readers if SEVERITY_PRIOR in p.read_text(encoding="utf-8").lower()]
    bad = wording_hits(files, PHYSICIAN_SEVERITY, re.compile(r"không gọi là|not (a )?physician|not called", re.I))
    if bad:
        record(item, "KHÔNG ĐẠT", "gọi như đánh giá của bác sĩ: " + ", ".join(bad[:10]))
    elif not named:
        record(item, "KHÔNG ĐẠT", "README / RESULTS / bài chưa dùng tên này")
    else:
        record(item, "ĐẠT", ", ".join(named))


def check_rules_deviation() -> None:
    p = ROOT / "RULES.md"
    ok = p.exists() and "Sai lệch so với kế hoạch" in p.read_text(encoding="utf-8")
    record('RULES.md có mục "Sai lệch so với kế hoạch"', "ĐẠT" if ok else "KHÔNG ĐẠT")


def check_results_present() -> None:
    need = ["E1_T2", "E2_overall_heldout", "E3_tau_heldout", "E4_ptbxl_vs_mimic", "E5_backbones", "E6_T5", "E7_T6",
            "E8", "E9_T7"]
    from ecgmeta.io_utils import read_table

    miss = [n for n in need if read_table(n) is None]     # missing or no rows
    record("Bảng T2-T7 đã sinh từ code", "KHÔNG ĐẠT" if miss else "ĐẠT", f"thiếu hoặc rỗng {miss}" if miss else "")
    # F1 (pipeline + ECGJudge diagram) is hand-drawn (TABLE 22, RULES.md §16): any image file F1_*; F2-F6 from code
    figs = [f"F{i}" for i in range(2, 7) if not list(PATHS.figures_dir.glob(f"F{i}_*.png"))]
    if not [p for p in PATHS.figures_dir.glob("F1_*") if p.suffix.lower() in (".png", ".pdf", ".svg")]:
        figs.insert(0, "F1 (vẽ tay)")
    record("Hình F1-F6", "KHÔNG ĐẠT" if figs else "ĐẠT", f"thiếu {figs}" if figs else "")
    record("RESULTS.md", "ĐẠT" if (ROOT / "RESULTS.md").exists() else "KHÔNG ĐẠT")


def main() -> None:
    for fn in (check_heldout_after_freeze, check_judge_frozen, check_ci_ties, check_leak, check_example_2_7,
               check_reconstruction_labels, check_wording, check_severity_prior, check_rules_deviation,
               check_results_present):
        try:
            fn()
        except Exception as e:  # a broken check must be visible, not silent
            record(fn.__name__, "LỖI", repr(e)[:200])
    header("Tự kiểm tra mục 13")
    w = max(len(r[0]) for r in RESULTS)
    for item, st, det in RESULTS:
        print(f"{st:10s} {item:{w}s}  {det}")
    print("\nCòn phải tự làm: chạy lại một lệnh ra đúng số (python scripts/12_analyze.py all) và so với bảng đã gửi.")


if __name__ == "__main__":
    main()
