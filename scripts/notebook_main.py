"""Phần thân của notebook GPU (notebooks/run_on_gpu.ipynb chỉ là cái vỏ mỏng gọi file này). Chạy bằng Python hệ thống
của Colab/Kaggle, từ bản clone đúng commit (cái vỏ đã kiểm sha256 của bundle và checkout commit ghi trong MANIFEST.json).

    python scripts/notebook_main.py run --stage rubrics_main --transfer-dir /kaggle/input/ecgmeta-transfer \
        --work /kaggle/temp/ecgmeta --hours 10.5 [--state-target hf:<user>/ecgmeta-state/rubrics_main]

Các bước của `run` (một tiến trình, nên biến môi trường đi tới mọi bước con):
  1. kiểm sha256 của archive đầu vào (và state) của stage theo MANIFEST.json; HEAD phải là MANIFEST["commit"]
  2. giải nén đầu vào vào repo (không đường dẫn tuyệt đối / '..'; file đã có mà khác thì dừng, không ghi đè)
  3. $ECGMETA_STATE (Kaggle: /kaggle/working/state; Colab: /content/state); thư mục output của repo thành symlink vào đó
  4. kéo state cũ về (resume): Kaggle: output của version trước của notebook (/kaggle/input/*/state, cp -an) và/hoặc
     repo HF riêng tư; Colab: thư mục Drive. Không ghi đè gì
  5. biến môi trường: HF_HOME trên ổ lớn, ECGMETA_VENV, ECGMETA_SESSION, ECGMETA_DEADLINE_UTC (= bây giờ + --hours)
  6. bash scripts/bootstrap_env.sh (venv uv, requirements-gpu.txt, freeze)
  7. đẩy state định kỳ (luồng nền: Colab mỗi 10 phút lên Drive, Kaggle mỗi 30 phút lên repo HF nếu có --state-target)
  8. bash scripts/run_stage.sh <stage> (preflight, các lệnh của stage) -> $ECGMETA_STATE/logs/stage_<phiên>.log
  9. đẩy state lần cuối, in tóm tắt. Không bao giờ ném lỗi ra notebook: Kaggle vẫn lưu output khi stage lỗi.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import secrets
import shutil
import subprocess
import sys
import tarfile
import threading
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

PUSH_EVERY_S = {"colab": 600.0, "kaggle": 1800.0, "local": 600.0}
BIG_CANDIDATES = {"kaggle": ["/kaggle/temp", "/kaggle/tmp", "/tmp"], "colab": ["/content"], "local": ["."]}
# gzip tars end in .bin: Kaggle (and some Drive clients) unpack an uploaded .tar.gz, which breaks the sha256 check
ARCHIVE_EXT = ".tar.gz.bin"
STATE_DEFAULT = {"kaggle": "/kaggle/working/state", "colab": "/content/state"}
COLAB_DRIVE_STATE = "/content/drive/MyDrive/ecgmeta/state"


def platform() -> str:
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or Path("/kaggle/working").exists():
        return "kaggle"
    if os.environ.get("COLAB_RELEASE_TAG") or os.environ.get("COLAB_GPU") is not None:
        return "colab"
    return "local"


def pick_big(candidates: list[str], free=lambda p: shutil.disk_usage(p).free) -> Path:
    """The candidate directory with the most free space (Kaggle: never /kaggle/working, which becomes output)."""
    ok = [c for c in candidates if Path(c).exists()]
    if not ok:
        raise SystemExit(f"none of {candidates} exists")
    return Path(max(ok, key=free))


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def load_manifest(tdir: Path) -> dict:
    return json.loads((Path(tdir) / "MANIFEST.json").read_text(encoding="utf-8"))


def verify_files(tdir: Path, man: dict, names: list[str]) -> list[str]:
    """Names whose sha256 / size differ from MANIFEST.json (missing files included)."""
    bad = []
    for n in names:
        p, want = Path(tdir) / n, (man.get("files") or {}).get(n)
        if want is None or not p.is_file() or p.stat().st_size != want["bytes"] or sha256_file(p) != want["sha256"]:
            bad.append(n)
    return bad


def head_commit(repo: Path = REPO) -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True).stdout.strip()


def safe_extract(archive: Path, dest: Path) -> dict[str, int]:
    """Extract without overwriting: identical files are skipped, a different existing file is an error; absolute
    paths, '..' and links are refused."""
    dest = Path(dest)
    stats = {"written": 0, "identical": 0}
    with tarfile.open(archive, "r:*") as tf:
        for m in tf.getmembers():
            name = m.name
            if name.startswith("/") or ".." in Path(name).parts or m.issym() or m.islnk():
                raise SystemExit(f"{archive.name}: unsafe member {name!r}")
            if m.isdir():
                continue
            target = dest / name
            data = tf.extractfile(m).read()
            if target.exists():
                if target.read_bytes() == data:
                    stats["identical"] += 1
                    continue
                raise SystemExit(f"{archive.name}: {name} exists with other content (nothing overwritten)")
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_name(target.name + ".tmp")
            tmp.write_bytes(data)
            os.replace(tmp, target)
            stats["written"] += 1
    return stats


def deadline_iso(hours: float, now: dt.datetime | None = None) -> str:
    now = now or dt.datetime.now(dt.timezone.utc)
    return (now + dt.timedelta(hours=hours)).isoformat(timespec="seconds").replace("+00:00", "Z")


def new_session(plat: str) -> str:
    return f"{plat}-{dt.datetime.now(dt.timezone.utc):%Y%m%dT%H%M%SZ}-{secrets.token_hex(2)}"


def previous_kaggle_states(root: Path = Path("/kaggle/input")) -> list[Path]:
    """state/ folders of earlier versions of this notebook attached as input (Notebook Output). Kaggle mounts an
    input at /kaggle/input/<slug>/ or, in newer layouts, deeper (/kaggle/input/notebooks/<user>/<slug>/): look up
    to three levels down."""
    if not root.exists():
        return []
    found = {p for pat in ("*/state", "*/*/state", "*/*/*/state") for p in root.glob(pat)}
    return sorted(p for p in found if (p / "outputs").is_dir())


def state_target(plat: str, stage: str, given: str) -> str | None:
    if given:
        return given
    if plat == "colab" and Path("/content/drive/MyDrive").exists():
        return f"{COLAB_DRIVE_STATE}/{stage}"
    return None


def log(msg: str) -> None:
    print(f"[notebook {dt.datetime.now():%H:%M:%S}] {msg}", flush=True)


def cmd_run(a) -> int:
    from ecgmeta import stages as S

    plat = platform()
    stage = S.get_stage(a.stage)
    tdir = Path(a.transfer_dir)
    man = load_manifest(tdir)
    if head_commit() != man["commit"]:
        log(f"STOP: repo HEAD {head_commit()[:12]} != MANIFEST commit {man['commit'][:12]}")
        return 10
    names = [f"inputs_{a.stage}_{man['sha7']}{ARCHIVE_EXT}"]
    st_arch = f"state_{a.stage}_{man['sha7']}{ARCHIVE_EXT}"
    if st_arch in (man.get("files") or {}):
        names.append(st_arch)
    bad = verify_files(tdir, man, names)
    if bad:
        log(f"STOP: sha256 mismatch / missing in the transfer: {bad} (pack this stage: scripts/pack_for_gpu.py)")
        return 11
    log(f"inputs: {safe_extract(tdir / names[0], REPO)}")

    work = Path(a.work) if a.work else pick_big(BIG_CANDIDATES[plat]) / "ecgmeta"
    state = Path(a.state or os.environ.get("ECGMETA_STATE") or STATE_DEFAULT.get(plat, str(work / "state")))
    state.mkdir(parents=True, exist_ok=True)
    if st_arch in names:
        log(f"state archive: {safe_extract(tdir / st_arch, state)}")
    if plat == "kaggle":
        for prev in previous_kaggle_states():
            log(f"previous version {prev}: {S.copy_no_overwrite(prev, state)} files")
    target_spec = state_target(plat, a.stage, a.state_target or "")
    target = S.make_target(target_spec) if target_spec else None
    if target is not None:
        try:
            log(f"pull {target}: {({k: len(v) for k, v in S.pull(state, target).items()})}")
        except Exception as e:  # noqa: BLE001
            log(f"pull failed ({type(e).__name__}: {e}): going on with the local state")
    elif plat == "kaggle":
        log("WARNING: no --state-target: state survives only if this version finishes (keep --hours <= 6)")
    S.link_state(state, sorted(set(stage.state_dirs) | set(S.COMMON_STATE)))

    sid = os.environ.get("ECGMETA_SESSION") or new_session(plat)
    env = os.environ
    env.update({"ECGMETA_STATE": str(state), "ECGMETA_SESSION": sid, "ECGMETA_DEADLINE_UTC": deadline_iso(a.hours),
                "ECGMETA_VENV": str(work / "venv"), "WORK": str(work), "HF_HOME": str(work.parent / "hf"),
                "HF_HUB_DISABLE_TELEMETRY": "1", "PYTHONPATH": f"{REPO / 'src'}:{env.get('PYTHONPATH', '')}",
                "ECGMETA_TRANSFER": man["transfer"], "ECGMETA_STAGE": a.stage})
    for kv in a.env or []:
        k, _, v = kv.partition("=")
        env[k] = v
    log(f"session {sid}; deadline {env['ECGMETA_DEADLINE_UTC']}; state {state}; work {work}")
    (state / "logs").mkdir(parents=True, exist_ok=True)

    rc = subprocess.run(["bash", str(REPO / "scripts" / "bootstrap_env.sh")], cwd=REPO).returncode
    if rc != 0:
        log(f"STOP: bootstrap_env.sh failed (exit {rc})")
        return 12

    stop_flag = state / ".persist" / f"stop_{sid}"
    pusher = None
    if target is not None:
        every = a.push_every or PUSH_EVERY_S[plat]
        pusher = threading.Thread(target=S.push_loop, args=(state, target, every, stop_flag), daemon=True)
        pusher.start()
    stage_log = state / "logs" / f"stage_{sid}.log"
    with open(stage_log, "a", encoding="utf-8") as fh:
        p = subprocess.Popen(["bash", str(REPO / "scripts" / "run_stage.sh"), a.stage], cwd=REPO,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
        for line in p.stdout:
            sys.stdout.write(line)
            fh.write(line)
        rc = p.wait()
    log(f"stage {a.stage} exit {rc} (log {stage_log})")
    stop_flag.parent.mkdir(parents=True, exist_ok=True)
    stop_flag.touch()
    if pusher is not None:
        pusher.join(timeout=3600)
    n = sum(1 for q in state.rglob("*") if q.is_file())
    size = sum(q.stat().st_size for q in state.rglob("*") if q.is_file()) / 1e9
    log(f"state: {n} files, {size:.2f} GB. Bring it home: docs/COLAB_KAGGLE.md, then scripts/sync_home.py")
    return rc


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--stage", required=True)
    r.add_argument("--transfer-dir", required=True)
    r.add_argument("--work", default=None, help="thư mục làm việc trên ổ lớn (venv, hf cache ở cạnh)")
    r.add_argument("--state", default=None)
    r.add_argument("--hours", type=float, default=10.5)
    r.add_argument("--state-target", default="", help="Drive dir hoặc hf:<user>/<repo>[/<prefix>]")
    r.add_argument("--push-every", type=float, default=None)
    r.add_argument("--env", nargs="*", help="KEY=VALUE cho stage (vd. SHARD, E5_BACKBONES, A7_PARTS)")
    v = sub.add_parser("verify")
    v.add_argument("--transfer-dir", required=True)
    a = ap.parse_args()
    if a.cmd == "verify":
        man = load_manifest(Path(a.transfer_dir))
        bad = verify_files(Path(a.transfer_dir), man, sorted(man.get("files") or {}))
        print("OK" if not bad else f"BAD: {bad}")
        return 1 if bad else 0
    try:
        return cmd_run(a)
    except SystemExit as e:
        log(f"STOP: {e}")
        return 13
    except Exception as e:  # noqa: BLE001  (the notebook must finish so Kaggle saves the output)
        log(f"STOP: {type(e).__name__}: {e}")
        return 14


if __name__ == "__main__":
    sys.exit(main())
