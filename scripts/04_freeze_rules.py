"""Mục 4.2: kiểm tra file quy tắc trước khi cố định (quy tắc vàng 1), đóng gói cho OSF, và (chỉ khi có
--commit) commit + tag `rules-frozen`.

    python scripts/04_freeze_rules.py              # chỉ kiểm tra + tạo outputs/osf/rules_bundle_<ngày>.zip
    python scripts/04_freeze_rules.py --commit     # kiểm tra, rồi git commit "Freeze rules <ngày chạy>" + tag rules-frozen
    python scripts/04_freeze_rules.py --commit --force   # cố định dù còn mục CHẶN (ghi rõ lý do vào RULES.md)

Mục CHẶN: thiếu RULES.md / dòng "đã duyệt ngày 03/12/2026"; taxonomy còn split TODO; còn mục chờ thầy quyết
("chờ thầy", "cần thầy chốt" trong RULES.md hoặc configs/*.yaml: khi thầy quyết, thay bằng quyết định và ngày);
thiếu splits dev/held-out; cột PTB-XL+ chưa verified; prompt gốc (prompts/rubrics/original) hoặc mã CRIMSON chép
nguyên bị sửa (sha256).
Mục CẢNH BÁO (được phép, nhưng ghi "giá trị tạm ... trước ngày ..." trong RULES.md): số trang AHA, revision mô
hình, TODO trong prompt rubric.
"""
from __future__ import annotations

import argparse
import datetime as dt
import re
import subprocess
import zipfile

from _common import ROOT, header

from ecgmeta.config import PATHS, ptbxl_plus_columns, taxonomy
from ecgmeta.guard import RULES_TAG, tag_exists

APPROVED = "đã duyệt ngày 03/12/2026"
PENDING_ADVISOR = re.compile(r"chờ thầy|cần thầy chốt|thầy cần chốt", re.IGNORECASE)
REQUIRED_SPLITS = ["dev.csv", "heldout.csv", "e7.csv", "e9.csv", "e7_swap.csv"]
OPTIONAL_SPLITS = ["mimic_dev.csv", "mimic_heldout.csv", "e8.csv"]
RULES_SECTIONS = ["Phạm vi", "Seed", "Taxonomy", "Ngưỡng chẩn đoán", "Dung sai", "Mức nghiêm trọng", "Trọng số",
                  "FAR", "kiểm định", "ngân sách", "Danh sách metric", "Sai lệch so với kế hoạch"]


def checks() -> tuple[list[str], list[str]]:
    block, warn = [], []
    rules = ROOT / "RULES.md"
    if not rules.exists():
        block.append("thiếu RULES.md")
        txt = ""
    else:
        txt = rules.read_text(encoding="utf-8")
        if APPROVED not in txt:
            block.append(f'RULES.md thiếu dòng "{APPROVED}"')
        for s in RULES_SECTIONS:
            if s.lower() not in txt.lower():
                block.append(f"RULES.md thiếu mục '{s}'")
        n_todo = len(re.findall(r"TODO|__\b|\bchưa điền\b", txt))
        if n_todo:
            warn.append(f"RULES.md còn {n_todo} chỗ TODO/chưa điền (ghi 'giá trị tạm, sẽ thay bằng X trước ngày Y')")
    pending = []
    for f in [rules, *sorted((ROOT / "configs").glob("*.yaml"))]:
        if f.exists():
            for i, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
                if PENDING_ADVISOR.search(line):
                    pending.append(f"{f.relative_to(ROOT).as_posix()}:{i}")
    if pending:
        block.append(f"{len(pending)} dòng còn chờ thầy quyết: " + ", ".join(pending))
    for et, spec in taxonomy()["error_types"].items():
        if str(spec.get("split_source", "")).startswith("TODO"):
            block.append(f"taxonomy.yaml: {et} còn split_source TODO (chép từ bảng 6.1 đề cương)")
        if str(spec.get("severity_source", "")).startswith("TODO"):
            warn.append(f"taxonomy.yaml: {et} còn severity_source TODO")
    for f in REQUIRED_SPLITS:
        if not (PATHS.splits_dir / f).exists():
            block.append(f"thiếu splits/{f} (scripts/03_make_splits.py)")
    for f in OPTIONAL_SPLITS:
        if not (PATHS.splits_dir / f).exists():
            warn.append(f"thiếu splits/{f}")
    if not ptbxl_plus_columns().get("verified"):
        block.append("configs/ptbxl_plus_columns.yaml: verified = false (scripts/01b_inspect_ptbxl_plus.py)")
    thr = (ROOT / "configs" / "thresholds.yaml").read_text(encoding="utf-8")
    if "tr. __" in thr:
        warn.append("thresholds.yaml: chưa có số trang AHA/ACCF/HRS 2009")
    no_src = re.findall(r'^\s*source:\s*"CHƯA CÓ NGUỒN', thr, flags=re.M)
    if no_src:
        warn.append(f"thresholds.yaml: {len(no_src)} ngưỡng chưa có văn bản nguồn (RULES.md mục 4, điểm 7)")
    mdl = (ROOT / "configs" / "models.yaml").read_text(encoding="utf-8")
    n_rev = len(re.findall(r"revision:\s*TODO", mdl))
    if n_rev:
        warn.append(f"models.yaml: {n_rev} revision còn TODO (điền commit hash HF trước khi chạy mô hình)")
    from ecgmeta.judges.rubrics import check_originals
    from ecgmeta.metrics.transfer import check_crimson_vendor

    block += [f"prompt gốc bị sửa: {b}" for b in check_originals()]
    block += [f"mã CRIMSON gốc bị sửa: {b}" for b in check_crimson_vendor()]
    # bản tái tạo (ce_f1, deepecgtok) là có chủ ý: bản gốc không công khai (prompts/rubrics/original/SOURCES.md)
    n_todo = [p.name for p in (PATHS.prompts_dir / "rubrics").glob("*.txt") if "TODO" in p.read_text(encoding="utf-8")]
    if n_todo:
        warn.append(f"prompts/rubrics: còn TODO trong {', '.join(n_todo)}")
    return block, warn


def bundle() -> str:
    out = PATHS.outputs_dir / "osf"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"rules_bundle_{dt.date.today():%Y%m%d}.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(ROOT / "RULES.md", "RULES.md")
        for d in ("configs", "splits", "prompts"):
            for p in sorted((ROOT / d).rglob("*")):
                if p.is_file():
                    z.write(p, str(p.relative_to(ROOT)))
    return str(path)


def git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--commit", action="store_true", help="git commit + tag rules-frozen")
    ap.add_argument("--force", action="store_true", help="cố định dù còn mục CHẶN")
    args = ap.parse_args()

    block, warn = checks()
    header("CHẶN")
    print("\n".join(f"  - {b}" for b in block) or "  (không có)")
    header("CẢNH BÁO")
    print("\n".join(f"  - {w}" for w in warn) or "  (không có)")
    if block and not args.force:
        raise SystemExit("\nChưa cố định được: sửa các mục CHẶN (hoặc --force và ghi lý do vào RULES.md).")

    header("Gói OSF")
    print(f"  {bundle()}  -> tải lên OSF, bấm Register (hoặc lưu phiên bản có dấu thời gian).")

    if not args.commit:
        print("\nKiểm tra xong. Khi đã sẵn sàng: python scripts/04_freeze_rules.py --commit")
        return
    if git("rev-parse", "--git-dir").returncode != 0:
        raise SystemExit("Chưa có repo git: chạy `git init` và commit đầu trước.")
    if tag_exists(RULES_TAG):
        raise SystemExit(f"Tag {RULES_TAG} đã tồn tại: quy tắc đã cố định. Mọi thay đổi sau đó ghi vào "
                         "RULES.md mục 'Sai lệch so với kế hoạch'.")
    r = git("add", "RULES.md", "configs", "splits", "prompts", "src", "scripts", "tests", "third_party",
            "pyproject.toml", "requirements.txt", ".gitignore", "README.md", "LOG.md")
    if r.returncode != 0:
        raise SystemExit(r.stderr)
    r = git("commit", "-m", f"Freeze rules {dt.date.today():%Y-%m-%d}")
    print(r.stdout or r.stderr)
    r = git("tag", RULES_TAG)
    if r.returncode != 0:
        raise SystemExit(r.stderr)
    print(f"Đã tạo tag {RULES_TAG} tại {git('rev-parse', '--short', 'HEAD').stdout.strip()}. "
          "Nhớ `git push --tags` và tải gói lên OSF.")


if __name__ == "__main__":
    main()
