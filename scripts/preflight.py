"""Kiểm tra trước khi chạy một stage trên Colab/Kaggle (scripts/run_stage.sh gọi; dừng sớm thay vì hỏng giữa chừng).

    python scripts/preflight.py --stage rubrics_main            # mã 0 = đạt; 1 = có mục FAIL
    python scripts/preflight.py --stage e5 --skip-hf            # không hỏi Hugging Face (máy không có mạng)

Các mục (FAIL dừng stage; WARN chỉ in ra):
  guard     ECGMETA_UNSAFE_SKIP_GUARD không được đặt (chỉ dành cho unit test)
  venv      Python đang chạy là venv của phiên ($ECGMETA_VENV), vLLM đúng phiên bản ghim (stage có vLLM)
  profile   GPU của máy khớp một profile (env/gpu_profiles.yaml) nằm trong danh sách của stage
  commit    working tree sạch; tag mà stage cần (rules-frozen, judge-frozen) là tổ tiên và file đóng băng không đổi
  inputs    đủ file đầu vào của stage (src/ecgmeta/stages.py)
  smoke     (e5, e9_backbones) mỗi backbone sẽ phục vụ có bản ghi bench thành công (stage smoke_e5) trên CÙNG họ GPU
            (outputs/bench/summary_*.jsonl, đi trong tar đầu vào); thiếu -> FAIL (METR-09 mục 3)
  locks     (stage held-out, cần rules-frozen) env/lock-*.txt của stage đã commit; thiếu -> WARN (venv cài không ghim)
  models    mỗi mô hình vLLM của stage qua được runtime.check_serve (R1-R11) trên profile này
  hf        HF_TOKEN có mặt (không in ra) và quyền đọc từng repo (gated: lỗi 403 lộ ngay, không phải sau 1 giờ)
  disk      đĩa của HF_HOME còn đủ chỗ cho trọng số
  state     dung lượng $ECGMETA_STATE (Kaggle: /kaggle/working giới hạn 20 GB, ngưỡng 15 GB)
  deadline  ECGMETA_DEADLINE_UTC còn đủ giờ cho ít nhất một phần của stage
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from _common import header

from ecgmeta import guard as G
from ecgmeta import stages as S
from ecgmeta.config import REPO_ROOT, models

STATE_LIMIT_GB = {"kaggle": 15.0}
DISK_MARGIN = 1.2


class Report:
    def __init__(self) -> None:
        self.items: list[tuple[str, str, str]] = []

    def add(self, level: str, check: str, msg: str) -> None:
        self.items.append((level, check, msg))

    def ok(self, check: str, msg: str) -> None:
        self.add("PASS", check, msg)

    def fail(self, check: str, msg: str) -> None:
        self.add("FAIL", check, msg)

    def warn(self, check: str, msg: str) -> None:
        self.add("WARN", check, msg)

    @property
    def failed(self) -> bool:
        return any(lv == "FAIL" for lv, _, _ in self.items)

    def print(self) -> None:
        for lv, ck, msg in self.items:
            print(f"[{lv}] {ck:9s} {msg}")


# ---------------------------------------------------------------- checks (each testable on its own)
def check_guard_env(rep: Report, env=os.environ) -> None:
    if env.get("ECGMETA_UNSAFE_SKIP_GUARD"):
        rep.fail("guard", "ECGMETA_UNSAFE_SKIP_GUARD is set: never on a GPU session (unit tests only)")
    else:
        rep.ok("guard", "golden-rule guard active")


def check_venv(rep: Report, stage: S.Stage, env=os.environ, prefix: str | None = None) -> None:
    want = env.get("ECGMETA_VENV")
    prefix = prefix or sys.prefix
    if want and Path(prefix).resolve() != Path(want).resolve():
        rep.fail("venv", f"python runs from {prefix}, not the session venv {want} (activate it: run_stage.sh)")
    elif not want:
        rep.warn("venv", f"ECGMETA_VENV not set; python = {prefix}")
    else:
        rep.ok("venv", f"python = {prefix}")
    if stage.models:
        from ecgmeta.runtime import installed_vllm

        ver, pinned = installed_vllm(), str((models().get("runtime") or {}).get("vllm_version"))
        if ver is None:
            rep.fail("venv", "vLLM is not installed in this python")
        elif ver != pinned:
            rep.warn("venv", f"vLLM {ver} != pinned {pinned} (allowed only through a declared fallback; "
                             "check_serve decides)")
        else:
            rep.ok("venv", f"vLLM {ver}")


def check_profile(rep: Report, stage: S.Stage, profile: str | None) -> None:
    if profile is None:
        rep.fail("profile", "no GPU profile matches this machine (python -m ecgmeta.runtime detect)")
    elif profile not in stage.profiles:
        rep.fail("profile", f"{profile} is not allowed for stage {stage.name} ({', '.join(stage.profiles)})")
    else:
        rep.ok("profile", profile)


def _git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=G.REPO_ROOT, capture_output=True, text=True, encoding="utf-8",
                          errors="replace")


def check_commit(rep: Report, stage: S.Stage) -> None:
    dirty = _git("status", "--porcelain", "--untracked-files=no").stdout.strip()
    if dirty:
        rep.fail("commit", f"tracked files differ from HEAD: {dirty.splitlines()[:3]}")
    else:
        rep.ok("commit", _git("rev-parse", "HEAD").stdout.strip()[:12])
    checks = {S.RULES_TAG: (G.RULES_FROZEN_PATHS, "MD"), S.JUDGE_TAG: (G.JUDGE_FROZEN_PATHS, None)}
    for tag in stage.needs_tags:
        paths, filt = checks[tag]
        try:
            if not G.tag_exists(tag):
                rep.fail("commit", f"tag {tag} does not exist (stage {stage.name} needs it)")
                continue
            active = G.active_freeze_tag(tag, "HEAD")
            if active is None:
                rep.fail("commit", f"HEAD does not descend from {tag}")
                continue
            changed = G.frozen_changes(active, paths, "HEAD", diff_filter=filt)
            if changed:
                rep.fail("commit", f"files frozen at {active} changed: {changed[:5]}")
            else:
                rep.ok("commit", f"descends from {active}; frozen files unchanged")
        except G.GoldenRuleViolation as e:
            rep.fail("commit", str(e))


def check_inputs(rep: Report, stage: S.Stage) -> None:
    present, missing = S.stage_inputs(stage.name)
    if missing:
        rep.fail("inputs", f"{len(missing)} missing, e.g. {missing[:3]}")
    else:
        rep.ok("inputs", f"{len(present)} files")
    bad = S.untracked_files(stage.name)
    if bad:
        rep.fail("inputs", f"subset lists must be committed (frozen with the tag): {bad}")
    elif stage.tracked:
        rep.ok("inputs", f"subset lists committed: {', '.join(stage.tracked)}")


def _family(profile: str) -> str | None:
    from ecgmeta.runtime import get_profile

    try:
        return get_profile(profile)["gpu_family"]
    except Exception:  # noqa: BLE001  (unknown profile: check_profile already failed)
        return None


def check_smoke(rep: Report, stage: S.Stage, profile: str | None, env=os.environ, bench_dir=None) -> None:
    """METR-09 item 3: e5 / e9_backbones refuse to start for a backbone without a successful smoke_e5 record on the
    GPU family of this machine."""
    if not stage.needs_smoke:
        return
    family = _family(profile) if profile else None
    if family is None:
        rep.fail("smoke", "no GPU family (profile unknown): cannot match the smoke records")
        return
    missing = S.missing_smoke(stage.name, family, env=env, bench_dir=bench_dir)
    if missing:
        names = " ".join(missing)
        why = "; ".join(f"{k}: {v}" for k, v in missing.items())
        rep.fail("smoke", f"no successful smoke on {family} for {names} ({why}) -> run stage {S.SMOKE_STAGE} on "
                          f"{family} (STAGE_ENV BENCH_MODELS=\"{names}\"), sync home, re-pack")
    else:
        rep.ok("smoke", f"smoke records on {family} for {' '.join(S.e5_backbones_for_run(env))}")


def check_locks(rep: Report, stage: S.Stage, repo=None) -> None:
    """Held-out stages (need rules-frozen) should install from committed env/lock-*.txt: WARN when one is missing."""
    if S.RULES_TAG not in stage.needs_tags:
        return
    bad = S.uncommitted_locks(stage.name, repo)
    if bad:
        rep.warn("locks", f"{', '.join(bad)}: the venv is installed unpinned (commit the freeze of the first session "
                          "as the lock: docs/COLAB_KAGGLE.md)")
    else:
        rep.ok("locks", ", ".join(stage.locks))


def check_models(rep: Report, stage: S.Stage, profile: str | None, check=None) -> None:
    if not stage.models or profile is None:
        return
    from ecgmeta.runtime import RefusedCombo, check_serve

    check = check or check_serve
    for m in stage.models:
        section, key = m.split(".", 1)
        try:
            p = check(section, key, profile)
            rep.ok("models", f"{m}: {p['numerics']} tp={p['tensor_parallel_size']}")
        except RefusedCombo as e:
            rep.fail("models", f"{m}: " + "; ".join(e.reasons))


def _hf_targets(stage: S.Stage) -> list[tuple[str, str, str | None]]:
    m = models()
    out = []
    for ref in (*stage.models, *stage.loads):
        section, key = ref.split(".", 1)
        entries = m.get(section) or {}
        keys = [k for k, v in entries.items() if isinstance(v, dict)] if key == "*" else [key]
        for k in keys:
            spec = entries.get(k) or {}
            hf_id = spec.get("hf_id")
            if hf_id and not str(hf_id).startswith("TODO"):
                out.append((f"{section}.{k}", str(hf_id), spec.get("revision")))
    return out


def check_hf(rep: Report, stage: S.Stage, env=os.environ, api=None) -> None:
    targets = _hf_targets(stage)
    if not targets:
        return
    if not env.get("HF_TOKEN"):
        rep.warn("hf", "HF_TOKEN not set: gated models (Llama 3.1, MedGemma) will fail")
    if api is None:
        from huggingface_hub import HfApi

        api = HfApi()
    for ref, hf_id, rev in targets:
        try:
            api.model_info(hf_id, revision=rev, files_metadata=False)
            # model_info answers for a gated repo without access (07/12: Llama 3.1 passed here, then the download
            # got 403); auth_check raises GatedRepoError unless the token's account is on the authorized list
            api.auth_check(hf_id)
            rep.ok("hf", f"{ref}: {hf_id}@{str(rev)[:8]} readable, access granted")
        except Exception as e:  # noqa: BLE001  (GatedRepoError, RepositoryNotFoundError, HTTP 401/403)
            rep.fail("hf", f"{ref}: {hf_id}@{str(rev)[:8]}: {type(e).__name__} (request access on the model page "
                           "with the account of HF_TOKEN)")


def weights_gib(stage: S.Stage) -> float:
    """Largest model of the stage (servers run one after another and the cache is purged between E5 backbones)."""
    from ecgmeta.runtime import model_facts

    sizes = [float(model_facts(*m.split(".", 1)).get("weights_gib") or 0) for m in (*stage.models, *stage.loads)
             if "*" not in m]
    return max(sizes or [0.0])


def check_disk(rep: Report, stage: S.Stage, env=os.environ) -> None:
    need = weights_gib(stage) * DISK_MARGIN
    hf_home = Path(env.get("HF_HOME") or Path.home() / ".cache" / "huggingface")
    probe = hf_home if hf_home.exists() else hf_home.parent
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    free = shutil.disk_usage(probe).free / 2 ** 30
    if free < need:
        rep.fail("disk", f"{free:.1f} GiB free at {probe} < {need:.1f} GiB needed for the weights")
    else:
        rep.ok("disk", f"{free:.1f} GiB free at {probe} (need ~{need:.1f})")


def dir_size_gb(path: Path) -> float:
    return sum(p.stat().st_size for p in Path(path).rglob("*") if p.is_file() and not p.is_symlink()) / 1e9


def check_state(rep: Report, platform: str, env=os.environ) -> None:
    st = env.get("ECGMETA_STATE")
    if not st:
        rep.warn("state", "ECGMETA_STATE not set: outputs stay in the repo clone (lost with the session)")
        return
    size, limit = dir_size_gb(Path(st)), STATE_LIMIT_GB.get(platform)
    if limit is not None and size > limit:
        rep.fail("state", f"{size:.1f} GB in {st} > {limit} GB ({platform} output limit): sync home, start a "
                          "fresh notebook copy")
    else:
        rep.ok("state", f"{size:.1f} GB in {st}")


def check_deadline(rep: Report, stage: S.Stage, env=os.environ, now: dt.datetime | None = None) -> None:
    v = env.get("ECGMETA_DEADLINE_UTC")
    if not v:
        rep.warn("deadline", "ECGMETA_DEADLINE_UTC not set: the stage cannot stop cleanly before the platform limit")
        return
    t = dt.datetime.fromisoformat(v.replace("Z", "+00:00"))
    now = now or dt.datetime.now(dt.timezone.utc)
    left = (t - now).total_seconds() / 3600
    if left <= 0.25:
        rep.fail("deadline", f"deadline {v} has passed or is < 15 min away")
    elif left < stage.hours[1]:
        rep.warn("deadline", f"{left:.1f} h left < {stage.hours[1]:g} h for the whole stage: it will stop and resume")
    else:
        rep.ok("deadline", f"{left:.1f} h left")


def run(stage_name: str, skip_hf: bool = False, profile: str | None = None) -> Report:
    from ecgmeta.io_utils import detect_platform
    from ecgmeta.runtime import RefusedCombo, detect_profile

    stage = S.get_stage(stage_name)
    rep = Report()
    check_guard_env(rep)
    check_venv(rep, stage)
    if profile is None:
        try:
            profile = detect_profile()
        except RefusedCombo as e:
            rep.fail("profile", "; ".join(e.reasons))
    check_profile(rep, stage, profile)
    check_commit(rep, stage)
    check_inputs(rep, stage)
    check_smoke(rep, stage, profile)
    check_locks(rep, stage)
    check_models(rep, stage, profile)
    if not skip_hf:
        check_hf(rep, stage)
    check_disk(rep, stage)
    check_state(rep, detect_platform())
    check_deadline(rep, stage)
    return rep


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=sorted(S.STAGES))
    ap.add_argument("--skip-hf", action="store_true")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    header(f"preflight {a.stage} ({REPO_ROOT})")
    rep = run(a.stage, a.skip_hf)
    rep.print()
    if a.json:
        print(json.dumps([{"level": lv, "check": ck, "msg": m} for lv, ck, m in rep.items], ensure_ascii=False))
    print("PREFLIGHT " + ("FAIL" if rep.failed else "OK"))
    return 1 if rep.failed else 0


if __name__ == "__main__":
    sys.exit(main())
