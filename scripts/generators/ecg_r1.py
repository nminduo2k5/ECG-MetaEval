"""ECG-R1-8B report generation through the authors' own inference path (batch wrapper, mục 3 / Kiểm tra 3).

Runs inside the ECG-R1 venv (Python 3.10, torch 2.8.0, the repo's vendored and modified ms-swift 3.9.0 installed
with --no-deps; scripts/generators/setup_ecg_r1.sh). It writes the pending items in the authors' swift JSONL format
and runs `swift infer` with the PT backend, as scripts/shells/inference.sh does (template ecg_r1, greedy,
max_new_tokens 2048, repetition_penalty 1.0, IMAGE_MAX_TOKEN_NUM 768, ECG 12 x 5000). swift writes its result file
every --write-batch-size rows; the wrapper maps rows to items by position, checks the image and ECG paths, and
writes each full response (<think>...</think> summary <answer>...</answer>) as the item's report.

Differences from inference.sh, all recorded in <manifest folder>/ecg_r1_env.json:
  * one process, no DDP (NPROC_PER_NODE unset); with 2 visible GPUs swift splits the model (device_map auto);
  * --torch_dtype float16 on T4 (no bf16 on Turing); use --dtype bfloat16 on L4 / A100 (the authors' dtype);
  * batch 8 instead of 32 (memory); greedy text can change with batch shape, dtype and GPU, so keep them fixed;
  * --strict true and --result_path, for bookkeeping only;
  * --load_args false always: the authors passed a local checkpoint folder, so swift also read its args.json
    (system prompt, bf16, attn_impl). We pass those values explicitly instead (setup_ecg_r1.sh checks that the
    system prompt in configs/models.yaml equals the one in args.json);
  * --dataset_shuffle false / --val_dataset_shuffle false, so result rows keep the job order (rows map by position).
Leads go in PTB-XL order (I, II, III, aVR, aVL, aVF, V1-V6), as the authors' load_ecg reads any record; their MIMIC
training records store aVF before aVL (RULES.md quyết định 27).

    Kaggle 2xT4:
    GEN_COMMAND_ECG_R1_8B="/kaggle/tmp/venv-ecgr1/bin/python scripts/generators/ecg_r1.py --manifest {manifest} \
        --repo /kaggle/tmp/ECG-R1 --dtype float16"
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

ECG_ENV = {"IMAGE_MAX_TOKEN_NUM": "768", "ECG_SEQ_LENGTH": "5000", "ECG_PATCH_SIZE": "50",
           "ECG_TOWER_PATH": "ecg_coca/checkpoint/cpt_wfep_epoch_20.pt", "ECG_PROJECTOR_TYPE": "mlp2x_gelu",
           "ECG_MODEL_CONFIG": "coca_ViT-B-32", "FREEZE_ECG_TOWER": "True", "FREEZE_ECG_PROJECTOR": "True"}


def job_row(it: dict, gen: dict) -> dict:
    """The authors' format (ecg_jsons/test_set/ecg-grounding-test-mimiciv_full.jsonl): '<ecg><image>\\n' + prompt."""
    return {"messages": [{"role": "system", "content": gen["system_prompt"]},
                         {"role": "user", "content": "<ecg><image>\n" + gen["prompt"]}],
            "images": [it["image"]], "objects": {"ecg": [it["wfdb"]]}}


def same_path(a: str, b: str) -> bool:
    return os.path.normcase(os.path.realpath(a)) == os.path.normcase(os.path.realpath(b))


def result_paths(row: dict) -> tuple[str | None, str | None]:
    imgs = row.get("images") or []
    img = imgs[0].get("path") if imgs and isinstance(imgs[0], dict) else (imgs[0] if imgs else None)
    ecg = (row.get("objects") or {}).get("ecg") or [None]
    return img, ecg[0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--repo", required=True, help="checkout of github.com/PKUDigitalHealth/ECG-R1 at repo_commit, "
                                                  "with ecg_coca/checkpoint/cpt_wfep_epoch_20.pt in place")
    ap.add_argument("--model", default="PKUDigitalHealth/ECG-R1-8B-RL", help="hub id, or a local snapshot folder")
    ap.add_argument("--model-revision", default="f9257759e2e3d6b1864c2e1af4dfaa8e96eb84ea")
    ap.add_argument("--repo-commit", default="1c5487801d3f131364a27f54a43ca94c5d81c5af")
    ap.add_argument("--dtype", default="float16", choices=["float16", "bfloat16"])
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--device-map", default=None, help="JSON device map if device_map auto splits the ECG tower")
    ap.add_argument("--quant-bits", type=int, default=None, choices=[4, 8],
                    help="bitsandbytes fallback for one 16 GB GPU: changes outputs, never pool with fp16/bf16 runs")
    ap.add_argument("--swift", nargs="+", default=[str(Path(sys.executable).with_name("swift"))],
                    help="the swift CLI of this venv (one or more tokens)")
    ap.add_argument("--poll", type=float, default=10.0)
    a = ap.parse_args()

    items = C.pending(C.read_manifest(a.manifest))
    if not items:
        return
    repo = Path(a.repo).resolve()
    head = C.check_commit(repo, a.repo_commit)
    if not (repo / ECG_ENV["ECG_TOWER_PATH"]).exists():
        sys.exit(f"missing {repo / ECG_ENV['ECG_TOWER_PATH']} (setup_ecg_r1.sh)")
    bad = [it["key"] for it in items if not it.get("wfdb") or not it.get("image")]
    if bad:
        sys.exit(f"ECG-R1 reads image and signal: {len(bad)} items lack one (e.g. {bad[0]})")
    # swift infer runs with strict=True: one missing file raises and kills the whole run (pt_engine.py L512-513)
    missing = [f for it in items for f in (it["image"], it["wfdb"] + ".hea", it["wfdb"] + ".dat")
               if not Path(f).is_file()]
    if missing:
        sys.exit(f"{len(missing)} input files missing (e.g. {missing[0]})")
    gen = items[0]["generation"]
    dec = gen.get("decoding", {})
    tmp = Path(tempfile.mkdtemp(prefix="ecg_r1_", dir=Path(a.manifest).parent))
    jobs, result = tmp / "jobs.jsonl", tmp / "result.jsonl"
    jobs.write_text("".join(json.dumps(job_row(it, gen), ensure_ascii=False) + "\n" for it in items), encoding="utf-8")
    cmd = [*a.swift, "infer", "--model", a.model, "--use_hf", "true", "--model_type", "ecg_r1", "--template", "ecg_r1",
           "--custom_register_path", "ecg_r1/register.py", "--torch_dtype", a.dtype, "--attn_impl", "sdpa",
           "--infer_backend", "pt", "--task_type", "causal_lm", "--val_dataset", str(jobs), "--result_path", str(result),
           "--max_batch_size", str(a.batch_size), "--write_batch_size", str(a.batch_size), "--strict", "true",
           "--max_new_tokens", str(dec.get("max_new_tokens", 2048)), "--temperature", str(dec.get("temperature", 0.0)),
           "--repetition_penalty", str(dec.get("repetition_penalty", 1.0)), "--load_args", "false",
           "--dataset_shuffle", "false", "--val_dataset_shuffle", "false"]
    if not Path(a.model).exists():
        cmd += ["--model_revision", a.model_revision]
    if a.device_map:
        cmd += ["--device_map", a.device_map]
    if a.quant_bits:
        cmd += ["--quant_method", "bnb", "--quant_bits", str(a.quant_bits)]
    env = {k: v for k, v in os.environ.items() if k != "NPROC_PER_NODE"}
    env.update(ECG_ENV)
    env.setdefault("ROOT_IMAGE_DIR", str(tmp))
    env.setdefault("ROOT_ECG_DIR", str(tmp))
    C.write_environment(a.manifest, "ecg_r1", {"repo_head": head, "command": cmd, "ecg_env": ECG_ENV,
                                               "generation": gen, "batch_size": a.batch_size, "dtype": a.dtype,
                                               "quant_bits": a.quant_bits})
    seen, t_last = 0, C.stamp()

    def sweep() -> None:
        nonlocal seen, t_last
        for i, row in C.iter_new_jsonl(result, seen):
            seen = i + 1
            if i >= len(items):
                sys.exit(f"swift wrote more rows ({i + 1}) than jobs ({len(items)})")
            it = items[i]
            img, ecg = result_paths(row)
            if not (img and ecg and same_path(img, it["image"]) and same_path(ecg, it["wfdb"])):
                sys.exit(f"row {i}: result paths {img!r}, {ecg!r} do not match item {it['key']} (row order lost)")
            text = row.get("response") or ""
            now = C.stamp()
            C.write_report(it, text, {"seconds_since_previous": round(now - t_last, 2), "batch_size": a.batch_size,
                                      "dtype": a.dtype, "flags": C.degenerate(text) + think_flags(text)})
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
    if seen != len(items):
        sys.exit(f"swift wrote {seen} rows for {len(items)} jobs")


def think_flags(text: str) -> list[str]:
    """Format checks with the authors' own markers (plugin.py RL rewards): a looping answer ends without them."""
    flags = []
    if "</think>" not in text:
        flags.append("no_think_close")
    if "<answer>" not in text or "</answer>" not in text:
        flags.append("no_answer")
    return flags


if __name__ == "__main__":
    main()
