"""Đóng gói mã + dữ liệu cho một phiên GPU trên Colab/Kaggle (chạy ở nhà, CPU). Không ghi gì lên C:.

    python scripts/pack_for_gpu.py --stages smoke train_b
    python scripts/pack_for_gpu.py --stages rubrics_main transfer_crimson --out H:/ecg_metaval_transfer
    python scripts/pack_for_gpu.py --stages e5 --with-state e5      # chuyển một stage đang chạy dở sang nền tảng khác

Kết quả: <out>/<YYYYmmdd>_<sha7>/
    code_<sha7>.bundle              git bundle --all (mọi nhánh, mọi tag), đã `git bundle verify`
    inputs_<stage>_<sha7>.tar.gz.bin  file đầu vào của stage (src/ecgmeta/stages.py; đường dẫn theo gốc repo, dữ liệu
                                    dưới data/...; đường dẫn PTB-XL+ đọc từ configs/ptbxl_plus_columns.yaml)
    state_<stage>_<sha7>.tar.gz.bin   (--with-state) output thô canonical của stage ở nhà
    MANIFEST.json                   transfer, commit (notebook lấy EXPECT_COMMIT từ đây), tags, sha256 + byte từng
                                    file, stage, danh sách file trọng số của mỗi mô hình (hf_pin.select_files: chỉ đọc
                                    metadata Hugging Face, không tải) để preflight tính chỗ đĩa
    dataset-metadata.json           (--kaggle-dataset user/ecgmeta-transfer) để `kaggle datasets version -p .`
Cây git phải sạch và đã commit: bundle và MANIFEST ghi đúng commit HEAD, nên thay đổi chưa commit sẽ không tới phiên GPU.
Từ chối: working tree bẩn (file đã track khác HEAD), thiếu file đầu vào bắt buộc (vd. e5 / e9_backbones khi
outputs/pairs.parquet chưa có báo cáo E9), danh sách tập con chưa commit, đĩa đích còn < 2× dung lượng cần.
Cảnh báo: e5 / e9_backbones chưa có bản ghi smoke_e5 trên họ GPU của E5; stage held-out thiếu env/lock-*.txt đã commit.
outputs/pairs.parquet có cặp MIMIC-IV-ECG (ODbL): chỉ tải lên Drive riêng / Kaggle dataset PRIVATE.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

from _common import header

from ecgmeta import stages as S
from ecgmeta.config import REPO_ROOT, models

DEFAULT_OUT = "H:/ecg_metaval_transfer"
TAGS = (S.RULES_TAG, S.JUDGE_TAG)


# gzip tars end in .bin: Kaggle unpacks an uploaded .tar.gz, which breaks the sha256 check (notebook_main exit 11)
ARCHIVE_EXT = ".tar.gz.bin"

def git(*args: str, check: bool = True) -> str:
    out = subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, encoding="utf-8",
                         errors="replace")
    if check and out.returncode != 0:
        raise SystemExit(f"git {' '.join(args)}: {out.stderr.strip()}")
    return out.stdout.strip()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def use_tmp_on(out_root: Path) -> Path:
    """TMP/TEMP and tempfile on the transfer disk (never C:)."""
    tmp = out_root / ".tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    os.environ["TMP"] = os.environ["TEMP"] = os.environ["TMPDIR"] = str(tmp)
    tempfile.tempdir = str(tmp)
    return tmp


def refuse_dirty() -> None:
    dirty = git("status", "--porcelain", "--untracked-files=no")
    if dirty:
        raise SystemExit("working tree bẩn (file đã track khác HEAD): commit trước khi đóng gói\n" + dirty)


def tag_shas() -> dict[str, str]:
    out = {}
    for base in TAGS:
        for t in git("tag", "--list", base, f"{base}-*", check=False).split():
            out[t] = git("rev-parse", f"{t}^{{commit}}")
    return out


def resolve_model_files(stage: S.Stage, api=None) -> list[dict]:
    """Per served/loaded model of the stage: the files an offline server needs (runtime.prefetch_files, built on
    hf_pin.select_files) and their size. Metadata only: nothing is downloaded."""
    from ecgmeta.runtime import prefetch_files

    m = models()
    if api is None:
        from huggingface_hub import HfApi

        api = HfApi()
    out = []
    for ref in (*stage.models, *stage.loads):
        section, key = ref.split(".", 1)
        entries = m.get(section) or {}
        keys = [k for k, v in entries.items() if isinstance(v, dict)] if key == "*" else [key]
        for k in keys:
            spec = entries.get(k) or {}
            hf_id, rev = spec.get("hf_id"), spec.get("revision")
            if not hf_id or str(hf_id).startswith("TODO"):
                continue
            try:
                info = api.model_info(hf_id, revision=rev, files_metadata=True)
            except Exception as e:  # noqa: BLE001 (gated / offline): reported, packing goes on
                out.append({"model": f"{section}.{k}", "hf_id": hf_id, "revision": rev,
                            "error": f"{type(e).__name__}: {e}"[:300]})
                continue
            sizes = {s.rfilename: (s.size or 0) for s in info.siblings or []}
            files = prefetch_files(list(sizes))
            out.append({"model": f"{section}.{k}", "hf_id": hf_id, "revision": rev, "files": files,
                        "bytes": int(sum(sizes.get(f, 0) for f in files))})
    return out


def inputs_fingerprint(files: list[str]) -> str:
    """sha256 over (name, size, mtime) of the files of one archive: an archive already in the transfer folder is
    reused only when its inputs have not changed since (outputs/pairs.parquet is rebuilt at the same commit after
    the E7 generation, so the commit alone does not identify the inputs)."""
    rows = []
    for rel in files:
        st = S._abs(rel).stat()
        rows.append([rel, st.st_size, int(st.st_mtime)])
    return hashlib.sha256(json.dumps(rows).encode("utf-8")).hexdigest()


def bundle_is_current(bundle: Path) -> bool:
    """The bundle holds every branch and tag of the repo at their current commits (a tag added after the first pack
    of the day, e.g. rules-frozen, must reach the GPU session)."""
    heads = set(git("bundle", "list-heads", str(bundle), check=False).splitlines())
    refs = set(git("show-ref", "--heads", "--tags", check=False).splitlines())
    have = {ln.split()[1]: ln.split()[0] for ln in heads if len(ln.split()) == 2}
    want = {ln.split()[1]: ln.split()[0] for ln in refs if len(ln.split()) == 2 and not ln.endswith("^{}")}
    return all(have.get(ref) == sha for ref, sha in want.items())


def write_tar(dst: Path, files: list[str]) -> None:
    tmp = dst.with_name(dst.name + ".tmp")
    with tarfile.open(tmp, "w:gz", compresslevel=6) as tf:
        for rel in files:
            tf.add(S._abs(rel), arcname=rel, recursive=False)
    os.replace(tmp, dst)


def pack_warnings(stage: S.Stage, env=None, bench_dir=None, repo=None) -> list[str]:
    """What preflight on the GPU will FAIL (smoke records, METR-09 item 3) or WARN (locks) for this stage, seen from
    home: the smoke records go in the input tar, so a tar packed before they are synced home is of no use."""
    out = []
    if stage.needs_smoke:
        from ecgmeta.runtime import RefusedCombo, e5_gpu_family

        fam = None
        try:
            fam = e5_gpu_family(env=env)
        except RefusedCombo as e:
            out.append("; ".join(e.reasons))
        missing = S.missing_smoke(stage.name, fam, env=env, bench_dir=bench_dir) if fam else {}
        if missing:
            out.append(f"chưa có bản ghi smoke thành công trên {fam} cho {' '.join(missing)}: preflight sẽ FAIL. "
                       f"Chạy stage {S.SMOKE_STAGE} trên {fam}, sync_home.py, rồi đóng gói lại")
    if S.RULES_TAG in stage.needs_tags:
        bad = S.uncommitted_locks(stage.name, repo)
        if bad:
            out.append(f"lock chưa commit ({', '.join(bad)}): venv sẽ cài không ghim (preflight WARN)")
    return out


def state_files(stage: S.Stage) -> list[str]:
    out = []
    for d in stage.state_dirs:
        root = REPO_ROOT / d
        if root.exists():
            out += [p.relative_to(REPO_ROOT).as_posix() for p in sorted(root.rglob("*")) if p.is_file()]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", nargs="+", required=True, choices=sorted(S.STAGES))
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--with-state", nargs="*", default=[], choices=sorted(S.STAGES))
    ap.add_argument("--no-resolve-models", action="store_true", help="không hỏi metadata Hugging Face")
    ap.add_argument("--kaggle-dataset", default=None, help="<user>/ecgmeta-transfer: ghi dataset-metadata.json")
    a = ap.parse_args()

    out_root = Path(a.out)
    drive = Path(out_root.anchor or "/")
    if not drive.exists():
        raise SystemExit(f"không thấy {drive}: ổ đã rời (H: disconnected?) — cắm lại rồi chạy lại")
    use_tmp_on(out_root)
    refuse_dirty()
    sha = git("rev-parse", "HEAD")
    sha7 = sha[:7]
    tdir = out_root / f"{dt.datetime.now(dt.timezone.utc):%Y%m%d}_{sha7}"
    header(f"đóng gói {sha7} -> {tdir}")

    plan: dict[str, list[str]] = {}
    for st in a.stages:
        present, missing = S.stage_inputs(st)
        if missing:
            raise SystemExit(f"stage {st}: thiếu file đầu vào {missing[:5]} (chạy các bước CPU ở nhà trước)")
        untracked = S.untracked_files(st)
        if untracked:
            raise SystemExit(f"stage {st}: danh sách tập con phải được commit (đóng băng cùng tag): {untracked}")
        plan[f"inputs_{st}_{sha7}{ARCHIVE_EXT}"] = present
        for w in pack_warnings(S.get_stage(st)):
            print(f"[cảnh báo] {st}: {w}")
    for st in a.with_state:
        plan[f"state_{st}_{sha7}{ARCHIVE_EXT}"] = state_files(S.get_stage(st))
    need = sum(S._abs(r).stat().st_size for files in plan.values() for r in files)
    free = shutil.disk_usage(drive).free
    if free < 2 * need:
        raise SystemExit(f"{drive}: còn {free / 2**30:.1f} GiB < 2 × {need / 2**30:.1f} GiB cần")

    man_path = tdir / "MANIFEST.json"
    old = json.loads(man_path.read_text(encoding="utf-8")) if man_path.exists() else {}
    fingerprints = {name: inputs_fingerprint(files) for name, files in plan.items()}
    for name in plan:
        if (tdir / name).exists() and (old.get("inputs_fingerprint") or {}).get(name) != fingerprints[name]:
            raise SystemExit(f"{tdir / name} đã có nhưng file đầu vào đã đổi từ lần đóng gói đó (vd. dựng lại "
                             "outputs/pairs.parquet sau khi sinh E7): đóng vào thư mục transfer mới (--out <khác>); "
                             "không ghi đè bản đã tải lên")

    tdir.mkdir(parents=True, exist_ok=True)
    bundle = tdir / f"code_{sha7}.bundle"
    if bundle.exists() and not bundle_is_current(bundle):
        print(f"  {bundle.name}: thiếu nhánh/tag mới (vd. tag vừa tạo) -> đóng lại; tải lại bundle và MANIFEST.json")
        tmp_bundle = bundle.with_name(bundle.name + ".tmp")
        git("bundle", "create", str(tmp_bundle), "--all")
        os.replace(tmp_bundle, bundle)
    if not bundle.exists():
        git("bundle", "create", str(bundle), "--all")
    git("bundle", "verify", str(bundle))
    for name, files in plan.items():
        dst = tdir / name
        if dst.exists():
            print(f"  {name}: đã có (đầu vào không đổi), giữ nguyên")
            continue
        write_tar(dst, files)
        print(f"  {name}: {len(files)} file")

    stages = dict(old.get("stages") or {})
    for st in a.stages:
        s = S.get_stage(st)
        stages[st] = {"archive": f"inputs_{st}_{sha7}{ARCHIVE_EXT}", "n_inputs": len(plan[f"inputs_{st}_{sha7}{ARCHIVE_EXT}"]),
                      "needs_tags": list(s.needs_tags), "profiles": list(s.profiles), "hours": list(s.hours),
                      "state_dirs": list(s.state_dirs),
                      "models": [] if a.no_resolve_models else resolve_model_files(s)}
    files = {p.name: {"sha256": sha256_file(p), "bytes": p.stat().st_size}
             for p in sorted(tdir.iterdir()) if p.is_file() and p.name not in ("MANIFEST.json", "dataset-metadata.json")
             and not p.name.endswith(".tmp")}
    man = {"transfer": tdir.name, "commit": sha, "sha7": sha7, "tags": tag_shas(), "files": files, "stages": stages,
           "inputs_fingerprint": {**(old.get("inputs_fingerprint") or {}), **fingerprints},
           "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
    tmp = man_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(man, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, man_path)
    if a.kaggle_dataset:
        (tdir / "dataset-metadata.json").write_text(json.dumps(
            {"title": a.kaggle_dataset.split("/", 1)[1], "id": a.kaggle_dataset, "licenses": [{"name": "other"}]},
            indent=1), encoding="utf-8")
    for st, info in stages.items():
        for mm in info.get("models", []):
            if mm.get("error"):
                print(f"[cảnh báo] {st}: {mm['model']} {mm['hf_id']}: {mm['error']} (xin quyền gated trước phiên GPU)")
    print(f"-> {man_path}\n   commit {sha}\n   tags {man['tags'] or '(chưa có)'}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except OSError as e:
        if "H:" in str(e) and ("cannot find" in str(e).lower() or "No such" in str(e)):
            raise SystemExit("H: disconnected: cắm lại ổ H: rồi chạy lại") from e
        raise
