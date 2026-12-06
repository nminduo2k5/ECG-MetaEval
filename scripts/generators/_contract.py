"""Shared helpers for the report-generator wrappers (scripts/generators/<model>.py).

The wrappers run inside each model's own Python (a Python 3.10 venv with the model repo's pinned packages), so this
module uses the standard library only and never imports ecgmeta.

Contract with src/ecgmeta/generation/run_generators.py (generate_command, batch template):
  * the manifest is JSONL, one item per line:
        {"key", "ecg_id", "condition", "source_ecg_id", "image", "signal", "wfdb", "input_id", "out", "generation"}
  * for each item the wrapper writes the report to item["out"] + ".part", then renames it to item["out"]
    (os.replace), so the harness never reads half a file; an item that already has its out file is skipped
  * a sidecar item["out"] + ".meta.json" (written BEFORE the rename) holds per-item facts: seconds, device, flags
"""
from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Iterator


def read_manifest(path: str | Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def pending(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Items whose report is not written yet (a rerun after a crash does only these)."""
    return [it for it in items if not Path(it["out"]).exists()]


def write_report(item: dict[str, Any], text: str, meta: dict[str, Any] | None = None) -> None:
    """Atomic write: meta first, then <out>.part, then os.replace -> <out>."""
    out = Path(item["out"])
    out.parent.mkdir(parents=True, exist_ok=True)
    if meta is not None:
        Path(f"{out}.meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    part = Path(f"{out}.part")
    part.write_text(text, encoding="utf-8")
    os.replace(part, out)


def git_head(repo: str | Path) -> str | None:
    r = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else None


def check_commit(repo: str | Path, expected: str | None) -> str | None:
    """The model repo must be at the commit pinned in configs/models.yaml (repo_commit)."""
    head = git_head(repo)
    if expected and head and head != expected:
        sys.exit(f"{repo} is at {head}, configs/models.yaml pins {expected}")
    return head


def environment(packages: tuple[str, ...] = ("torch", "transformers", "tokenizers", "accelerate")) -> dict[str, Any]:
    """Python, package versions and GPUs of this process (logged once per batch next to the reports)."""
    from importlib import metadata

    env: dict[str, Any] = {"python": sys.version.split()[0], "platform": platform.platform(), "packages": {}}
    for p in packages:
        try:
            env["packages"][p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            env["packages"][p] = None
    try:
        import torch

        env["cuda_visible_devices"] = os.environ.get("CUDA_VISIBLE_DEVICES")
        env["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        env["torch_cuda"] = torch.version.cuda
    except Exception as e:  # torch missing or no CUDA: still log what we have
        env["gpus"] = f"unavailable: {type(e).__name__}: {e}"
    return env


def write_environment(manifest: str | Path, name: str, extra: dict[str, Any]) -> Path:
    """<manifest folder>/<name>_env.json: environment + wrapper settings, one per process."""
    path = Path(manifest).parent / f"{name}_env.json"
    path.write_text(json.dumps({**environment(), **extra}, ensure_ascii=False, indent=1), encoding="utf-8")
    return path


def degenerate(text: str) -> list[str]:
    """Flags for outputs that look broken (fp16 overflow gives '!!!!' / empty strings; loops repeat a line)."""
    t = text.strip()
    flags = []
    if not t:
        flags.append("empty")
    elif t.count("!") > 0.5 * len(t):
        flags.append("mostly_exclamation")
    lines = [x.strip() for x in t.splitlines() if x.strip()]
    if len(lines) >= 6 and len(set(lines)) <= len(lines) // 3:
        flags.append("repeated_lines")
    return flags


def split_round_robin(items: list[dict[str, Any]], n: int) -> list[list[dict[str, Any]]]:
    return [items[i::n] for i in range(n)]


def run_workers(script: str, argv: list[str], items: list[dict[str, Any]], gpus: list[str],
                manifest: str | Path) -> int:
    """One child process per GPU (CUDA_VISIBLE_DEVICES=<gpu>), each with its share of the pending items in its own
    manifest. Returns the worst exit code. Used where one model copy fits on one GPU (2xT4 = 2x throughput)."""
    procs = []
    for gpu, share in zip(gpus, split_round_robin(items, len(gpus))):
        if not share:
            continue
        sub = Path(manifest).parent / f"manifest_gpu{gpu}.jsonl"
        with open(sub, "w", encoding="utf-8") as fh:
            for it in share:
                fh.write(json.dumps(it, ensure_ascii=False) + "\n")
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}
        cmd = [sys.executable, script, *argv, "--manifest", str(sub), "--worker"]
        procs.append(subprocess.Popen(cmd, env=env))
    codes = [p.wait() for p in procs]
    return max(codes, default=0)


def stamp() -> float:
    return time.perf_counter()


def iter_new_jsonl(path: Path, seen: int) -> Iterator[tuple[int, dict[str, Any]]]:
    """Complete JSON lines of a file another process is appending to, from line number `seen` on."""
    if not path.exists():
        return
    with open(path, encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if i < seen:
                continue
            if not line.endswith("\n"):   # still being written
                return
            yield i, json.loads(line)


def missing_inputs(items: list[dict]) -> list[str]:
    """Input files that do not exist: the image and, for a WFDB record, its .hea and .dat. The authors' loops have no
    try/except, so one missing file kills the whole run (GEM model_ecg_resume.py, swift infer with strict=True)."""
    need = []
    for it in items:
        if it.get("image"):
            need.append(it["image"])
        if it.get("wfdb"):
            need += [it["wfdb"] + ".hea", it["wfdb"] + ".dat"]
    return [f for f in need if not Path(f).is_file()]
