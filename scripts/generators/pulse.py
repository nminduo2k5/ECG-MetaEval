"""PULSE-7B report generation through the authors' own inference code (batch wrapper, mục 3 / Kiểm tra 3).

Runs inside the PULSE venv (Python 3.10, the LLaVA pins; scripts/generators/setup_pulse.sh). For every pending item
it calls eval_model() of LLaVA/llava/eval/model_ecg_resume.py, the script evaluation/pulse/bench_ecgbench.sh uses
for ECGBench report generation, on a one-item question file, so prompt building (conv llava_v1), image processing
(anyres), generation (greedy, max_new_tokens 1024, fp16) and decoding are the authors' code. Two changes only:
  * the model is loaded once (load_pretrained_model is cached), not once per question file;
  * each answer is written as soon as it exists (the original writes its answers file when the whole file is
    done, so a dropped Colab/Kaggle session would lose everything).

    Example (Kaggle 2xT4: both GPUs visible, accelerate splits the fp16 model over them):
    GEN_COMMAND_PULSE_7B="/kaggle/tmp/venv-pulse/bin/python scripts/generators/pulse.py --manifest {manifest} \
        --repo /kaggle/tmp/PULSE --model-dir /kaggle/tmp/models/PULSE-7B"

One T4 alone does not hold the fp16 model plus the prefill (about 15.3 GiB): use 2xT4, an L4 or an A100. The
--max-memory option (CPU offload, e.g. "0=12GiB,cpu=40GiB") keeps fp16 arithmetic but is slower; it is logged.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _contract as C  # noqa: E402


def parse_max_memory(spec: str | None) -> dict | None:
    if not spec:
        return None
    out: dict = {}
    for part in spec.split(","):
        dev, mem = part.split("=")
        out[int(dev) if dev.strip().isdigit() else dev.strip()] = mem.strip()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--repo", required=True, help="checkout of github.com/AIMedLab/PULSE at repo_commit")
    ap.add_argument("--model-dir", required=True,
                    help="local copy of PULSE-ECG/PULSE-7B at the pinned revision; the folder name must contain "
                         "'pulse' (builder.py picks the loader from it)")
    ap.add_argument("--repo-commit", default="8496ead809f37344fa06dcbc6dccdc94d4f527a0")
    ap.add_argument("--max-memory", default=None, help='CPU offload for one 16 GB GPU, e.g. "0=12GiB,cpu=40GiB"')
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()

    items = C.pending(C.read_manifest(a.manifest))
    if not items:
        return
    model_dir = Path(a.model_dir).resolve()
    if "pulse" not in model_dir.name.lower():
        sys.exit(f"--model-dir {model_dir}: the folder name must contain 'pulse' (LLaVA builder.py)")
    head = C.check_commit(a.repo, a.repo_commit)
    sys.path.insert(0, str(Path(a.repo).resolve() / "LLaVA" / "llava" / "eval"))
    import model_ecg_resume as m  # the authors' script

    cache: dict = {}
    original = m.load_pretrained_model
    max_memory = parse_max_memory(a.max_memory)

    def load_once(*args, **kwargs):
        if "model" not in cache:
            if max_memory:
                kwargs["max_memory"] = max_memory
            cache["model"] = original(*args, **kwargs)
        return cache["model"]

    m.load_pretrained_model = load_once
    gen = items[0]["generation"]
    dec = gen.get("decoding", {})
    C.write_environment(a.manifest, "pulse", {"repo_head": head, "model_dir": str(model_dir),
                                             "max_memory": max_memory, "generation": gen})
    tmp = Path(tempfile.mkdtemp(prefix="pulse_", dir=Path(a.manifest).parent))
    for it in items:
        q, ans = tmp / f"q_{it['key']}.json", tmp / f"a_{it['key']}.jsonl"
        q.write_text(json.dumps([{"id": it["key"], "image": it["image"],
                                  "conversations": [{"from": "human", "value": gen["prompt"]},
                                                    {"from": "gpt", "value": ""}]}]), encoding="utf-8")
        args = argparse.Namespace(model_path=str(model_dir), model_base=None, image_folder="", question_file=str(q),
                                  answers_file=str(ans), conv_mode=gen.get("conv_template", "llava_v1"),
                                  num_chunks=1, chunk_idx=0, temperature=float(dec.get("temperature", 0.0)),
                                  top_p=None, num_beams=1, max_new_tokens=int(dec.get("max_new_tokens", 1024)))
        t0 = C.stamp()
        m.eval_model(args)
        rows = [json.loads(x) for x in ans.read_text(encoding="utf-8").splitlines() if x.strip()]
        if len(rows) != 1 or rows[0].get("question_id") != it["key"]:
            sys.exit(f"{it['key']}: expected one answer, got {len(rows)}")
        text = rows[0]["text"]
        C.write_report(it, text, {"seconds": round(C.stamp() - t0, 2), "flags": C.degenerate(text),
                                  "model_id": rows[0].get("model_id"), "answer_id": rows[0].get("answer_id")})


if __name__ == "__main__":
    main()
