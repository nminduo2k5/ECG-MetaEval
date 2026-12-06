"""GEM report generation through the authors' own inference code (batch wrapper, mục 3 / Kiểm tra 3).

Runs inside the GEM venv (Python 3.10, the LLaVA pins; scripts/generators/setup_gem.sh). It writes one question
file for the pending items and runs llava/eval/model_ecg_resume.py exactly as evaluation/gem_bench/bench_ecgbench.sh
calls it (conv llava_v1, greedy, max_new_tokens 1024, fp16, batch 1). That script flushes its answers file after
every answer, so the wrapper copies each answer to the item's out file while the model is still running. GEM reads
both the image (GEM's own 12x1 render) and the WFDB record (500 Hz); the manifest gives both as absolute paths.

    Kaggle 2xT4: one model copy per GPU (each fits in fp16, about 1 GiB to spare), half the items each:
    GEN_COMMAND_GEM="/kaggle/tmp/venv-gem/bin/python scripts/generators/gem.py --manifest {manifest} \
        --repo /kaggle/tmp/GEM --model-dir /kaggle/tmp/models/GEM --gpus 0,1"

The answers file is always new: the original resume logic reads the ids already answered and then reopens the
file with 'w', which would delete earlier answers.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _contract as C  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--repo", required=True, help="checkout of github.com/lanxiang1017/GEM at repo_commit")
    ap.add_argument("--model-dir", required=True,
                    help="local copy of LANSG/GEM at the pinned revision, config.json mm_ecg_tower set "
                         "(setup_gem.sh); the folder name must contain 'gem' and not 'qwen'")
    ap.add_argument("--repo-commit", default="c8a580faae819c57c008e94fa080f5d3c6881769")
    ap.add_argument("--gpus", default=None, help="comma list: one model copy per GPU, items split between them")
    ap.add_argument("--poll", type=float, default=5.0)
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()

    items = C.pending(C.read_manifest(a.manifest))
    if not items:
        return
    model_dir = Path(a.model_dir).resolve()
    name = model_dir.name.lower()
    if "gem" not in name or any(w in name for w in ("qwen", "quyen", "mpt", "mistral")):
        sys.exit(f"--model-dir {model_dir}: the folder name must contain 'gem' and none of qwen / quyen / mpt / "
                 "mistral (builder.py L48, L105-116 pick the loader from it)")
    repo = Path(a.repo).resolve()
    head = C.check_commit(repo, a.repo_commit)
    missing = [it["key"] for it in items if not it.get("wfdb")]
    if missing:
        sys.exit(f"GEM reads the signal: {len(missing)} items have no wfdb path (e.g. {missing[0]})")
    absent = C.missing_inputs(items)       # model_ecg_resume.py has no try/except around a sample
    if absent:
        sys.exit(f"{len(absent)} input files missing (e.g. {absent[0]})")

    if a.gpus and not a.worker:
        gpus = [g.strip() for g in a.gpus.split(",") if g.strip()]
        argv = ["--repo", str(repo), "--model-dir", str(model_dir), "--repo-commit", a.repo_commit,
                "--poll", str(a.poll)]
        sys.exit(C.run_workers(__file__, argv, items, gpus, a.manifest))

    gen = items[0]["generation"]
    dec = gen.get("decoding", {})
    tag = f"gem_gpu{os.environ.get('CUDA_VISIBLE_DEVICES', 'all')}"
    C.write_environment(a.manifest, tag, {"repo_head": head, "model_dir": str(model_dir), "generation": gen})
    tmp = Path(tempfile.mkdtemp(prefix=f"{tag}_", dir=Path(a.manifest).parent))
    q, ans = tmp / "questions.json", tmp / "answers.jsonl"
    by_key = {it["key"]: it for it in items}
    q.write_text(json.dumps([{"id": it["key"], "image": it["image"], "ecg": it["wfdb"],
                              "conversations": [{"from": "human", "value": "<image>\n" + gen["prompt"]},
                                                {"from": "gpt", "value": ""}]} for it in items]), encoding="utf-8")
    cmd = [sys.executable, "llava/eval/model_ecg_resume.py", "--model-path", str(model_dir), "--image-folder", "",
           "--ecg-folder", "", "--question-file", str(q), "--answers-file", str(ans),
           "--conv-mode", gen.get("conv_template", "llava_v1"), "--temperature", str(dec.get("temperature", 0)),
           "--num_beams", "1", "--max_new_tokens", str(dec.get("max_new_tokens", 1024))]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(repo), os.environ.get("PYTHONPATH", "")]).rstrip(os.pathsep)}
    seen, t_last = 0, C.stamp()

    def sweep() -> None:
        nonlocal seen, t_last
        for i, row in C.iter_new_jsonl(ans, seen):
            seen = i + 1
            it = by_key.get(row.get("question_id"))
            if it is None:
                sys.exit(f"answer for unknown question id {row.get('question_id')!r}")
            now = C.stamp()
            C.write_report(it, row["text"], {"seconds_since_previous": round(now - t_last, 2),
                                             "flags": C.degenerate(row["text"]), "model_id": row.get("model_id"),
                                             "answer_id": row.get("answer_id")})
            t_last = now

    with open(tmp / "process.log", "w", encoding="utf-8") as log:
        log.write(" ".join(cmd) + "\n")
        log.flush()
        p = subprocess.Popen(cmd, cwd=repo, env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            while p.poll() is None:
                sweep()
                time.sleep(a.poll)
        finally:
            if p.poll() is None:
                p.terminate()
                p.wait()
    sweep()
    if p.returncode != 0:
        sys.exit(p.returncode)


if __name__ == "__main__":
    main()
