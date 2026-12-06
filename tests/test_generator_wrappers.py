"""Generator wrappers (scripts/generators/*.py) against stand-ins of the authors' scripts: the wrappers must feed the
original entry point, write one report per item atomically, load the model once and skip items already written."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GEN = ROOT / "scripts" / "generators"

FAKE_PULSE_SCRIPT = r'''
import json, os
LOADS = os.environ["FAKE_LOADS"]

def load_pretrained_model(model_path, model_base, model_name, **kw):
    with open(LOADS, "a") as fh:
        fh.write(json.dumps(kw) + "\n")
    return ("tok", "model", "proc", 4096)

def eval_model(args):
    load_pretrained_model(args.model_path, args.model_base, os.path.basename(args.model_path))
    qs = json.load(open(args.question_file))
    rows = []
    for q in qs:
        assert args.image_folder == "" and os.path.isabs(q["image"]) and len(q["conversations"]) == 2
        rows.append({"question_id": q["id"], "prompt": q["conversations"][0]["value"], "model_id": "PULSE-7B",
                     "answer_id": "x", "metadata": {},
                     "text": f"report for {os.path.basename(q['image'])} t={args.temperature} n={args.max_new_tokens}"})
    with open(args.answers_file, "w") as fh:          # written once, at the end, like the original
        for r in rows:
            fh.write(json.dumps(r) + "\n")
'''

FAKE_GEM_SCRIPT = r'''
import argparse, json, os
ap = argparse.ArgumentParser()
for f in ("--model-path", "--image-folder", "--ecg-folder", "--question-file", "--answers-file", "--conv-mode",
          "--temperature", "--num_beams", "--max_new_tokens"):
    ap.add_argument(f)
a = ap.parse_args()
assert a.image_folder == "" and a.ecg_folder == "" and a.conv_mode == "llava_v1"
with open(os.environ["FAKE_LOADS"], "a") as fh:
    fh.write(os.environ.get("CUDA_VISIBLE_DEVICES", "-") + "\n")
qs = json.load(open(a.question_file))
with open(a.answers_file, "w") as fh:
    for q in qs:
        assert q["conversations"][0]["value"].startswith("<image>\n") and q["ecg"].endswith("_hr")
        fh.write(json.dumps({"question_id": q["id"], "prompt": "p", "text": "gem " + os.path.basename(q["ecg"]),
                             "answer_id": "y", "model_id": "GEM", "metadata": {}}) + "\n")
        fh.flush()
'''


def _manifest(tmp_path: Path, n: int = 3) -> Path:
    out = tmp_path / "batch"
    out.mkdir()
    gen = {"prompt": "Write a diagnostic report for this ECG image.", "conv_template": "llava_v1",
           "decoding": {"temperature": 0.0, "max_new_tokens": 1024}}
    items = [{"key": f"real_{e}", "ecg_id": e, "condition": "real", "source_ecg_id": e,
              "image": str(tmp_path / f"{e:05d}_hr-0.png"), "signal": "", "wfdb": str(tmp_path / f"{e:05d}_hr"),
              "input_id": f"id{e}", "out": str(out / f"real_{e}.txt"), "generation": gen} for e in range(11, 11 + n)]
    m = out / "manifest.jsonl"
    m.write_text("".join(json.dumps(it) + "\n" for it in items), encoding="utf-8")
    for it in items:                       # wrappers refuse to start when an input file is missing
        for f in (it["image"], it["wfdb"] + ".hea", it["wfdb"] + ".dat"):
            Path(f).write_bytes(b"x")
    return m


def test_pulse_wrapper_loads_once_and_writes_each_report(tmp_path):
    repo = tmp_path / "PULSE"
    (repo / "LLaVA" / "llava" / "eval").mkdir(parents=True)
    (repo / "LLaVA" / "llava" / "eval" / "model_ecg_resume.py").write_text(FAKE_PULSE_SCRIPT, encoding="utf-8")
    model = tmp_path / "PULSE-7B"
    model.mkdir()
    man = _manifest(tmp_path)
    (man.parent / "real_13.txt").write_text("already done", encoding="utf-8")   # a rerun skips finished items
    loads = tmp_path / "loads.txt"
    cmd = [sys.executable, str(GEN / "pulse.py"), "--manifest", str(man), "--repo", str(repo),
           "--model-dir", str(model), "--max-memory", "0=12GiB,cpu=40GiB"]
    r = subprocess.run(cmd, capture_output=True, text=True, env={**_env(), "FAKE_LOADS": str(loads)})
    assert r.returncode == 0, r.stderr
    assert [json.loads(x) for x in loads.read_text().splitlines()] == [{"max_memory": {"0": "12GiB", "cpu": "40GiB"}}]
    assert (man.parent / "real_11.txt").read_text() == "report for 00011_hr-0.png t=0.0 n=1024"
    assert (man.parent / "real_13.txt").read_text() == "already done"
    meta = json.loads((man.parent / "real_12.txt.meta.json").read_text())
    assert meta["flags"] == [] and meta["model_id"] == "PULSE-7B"
    assert not list(man.parent.glob("*.part"))
    env = json.loads((man.parent / "pulse_env.json").read_text())
    assert env["generation"]["prompt"].startswith("Write a diagnostic") and "packages" in env

    (man.parent / "real_11.txt").unlink()                                   # one item pending again
    r = subprocess.run([*cmd[:-4], "--model-dir", str(tmp_path / "models")], capture_output=True, text=True,
                       env={**_env(), "FAKE_LOADS": str(loads)})
    assert r.returncode != 0 and "must contain 'pulse'" in r.stderr


def test_gem_wrapper_tails_the_answers_and_splits_over_gpus(tmp_path):
    repo = tmp_path / "GEM"
    (repo / "llava" / "eval").mkdir(parents=True)
    (repo / "llava" / "eval" / "model_ecg_resume.py").write_text(FAKE_GEM_SCRIPT, encoding="utf-8")
    model = tmp_path / "models" / "GEM"
    model.mkdir(parents=True)
    man = _manifest(tmp_path, n=4)
    loads = tmp_path / "loads.txt"
    cmd = [sys.executable, str(GEN / "gem.py"), "--manifest", str(man), "--repo", str(repo), "--model-dir", str(model),
           "--gpus", "0,1", "--poll", "0.05"]
    r = subprocess.run(cmd, capture_output=True, text=True, env={**_env(), "FAKE_LOADS": str(loads)})
    assert r.returncode == 0, r.stderr
    assert sorted(loads.read_text().split()) == ["0", "1"]                 # one model copy per GPU
    for e in range(11, 15):
        assert (man.parent / f"real_{e}.txt").read_text() == f"gem {e:05d}_hr"
    assert {p.name for p in man.parent.glob("gem_gpu*_env.json")} == {"gem_gpu0_env.json", "gem_gpu1_env.json"}

    loads.unlink()
    r = subprocess.run(cmd, capture_output=True, text=True, env={**_env(), "FAKE_LOADS": str(loads)})
    assert r.returncode == 0 and not loads.exists()                         # nothing pending: no model run


def _env() -> dict:
    import os

    return {k: v for k, v in os.environ.items() if k != "CUDA_VISIBLE_DEVICES"}


FAKE_SWIFT = r'''
import json, os, sys
args = sys.argv[1:]
assert args[0] == "infer"
opt = {args[i]: args[i + 1] for i in range(1, len(args) - 1) if args[i].startswith("--")}
assert os.environ["IMAGE_MAX_TOKEN_NUM"] == "768" and "NPROC_PER_NODE" not in os.environ
assert os.path.exists(opt["--custom_register_path"])          # run from the repo root
assert opt["--torch_dtype"] == "float16" and opt["--strict"] == "true" and opt["--temperature"] == "0.0"
rows = [json.loads(x) for x in open(opt["--val_dataset"])]
bs = int(opt["--write_batch_size"])
with open(opt["--result_path"], "w") as fh:
    for i, r in enumerate(rows):
        u = r["messages"][1]["content"]
        assert u.startswith("<ecg><image>\n") and r["messages"][0]["role"] == "system"
        name = os.path.basename(r["objects"]["ecg"][0])
        text = f"<think>steps {name}</think>\n\nsummary {name}\n\n<answer>Sinus rhythm</answer>" if "13" not in name \
            else "!!!!!!!!!!!!!!!!"
        fh.write(json.dumps({"response": text, "images": [{"path": r["images"][0]}], "objects": r["objects"]}) + "\n")
        if (i + 1) % bs == 0:
            fh.flush()
'''


def test_ecg_r1_wrapper_maps_swift_rows_back_to_items(tmp_path):
    repo = tmp_path / "ECG-R1"
    (repo / "ecg_r1").mkdir(parents=True)
    (repo / "ecg_r1" / "register.py").write_text("", encoding="utf-8")
    (repo / "ecg_coca" / "checkpoint").mkdir(parents=True)
    (repo / "ecg_coca" / "checkpoint" / "cpt_wfep_epoch_20.pt").write_bytes(b"x")
    fake = tmp_path / "fake_swift.py"
    fake.write_text(FAKE_SWIFT, encoding="utf-8")
    man = _manifest(tmp_path, n=3)
    lines = [json.loads(x) for x in man.read_text().splitlines()]
    for it in lines:
        it["generation"] = {**it["generation"], "system_prompt": "You are a helpful, harmless clinical ECG assistant.",
                            "decoding": {"temperature": 0.0, "max_new_tokens": 2048}}
    man.write_text("".join(json.dumps(it) + "\n" for it in lines), encoding="utf-8")
    for it in lines:                       # the wrapper checks every input file before starting swift
        for f in (it["image"], it["wfdb"] + ".hea", it["wfdb"] + ".dat"):
            Path(f).write_bytes(b"x")
    env = {**_env(), "NPROC_PER_NODE": "8"}
    r = subprocess.run([sys.executable, str(GEN / "ecg_r1.py"), "--manifest", str(man), "--repo", str(repo),
                        "--batch-size", "2", "--poll", "0.05", "--swift", sys.executable, str(fake)],
                       capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr
    assert (man.parent / "real_11.txt").read_text().startswith("<think>steps 00011_hr</think>")
    assert json.loads((man.parent / "real_11.txt.meta.json").read_text())["flags"] == []
    flags = json.loads((man.parent / "real_13.txt.meta.json").read_text())["flags"]
    assert {"mostly_exclamation", "no_think_close", "no_answer"} <= set(flags)
    env_json = json.loads((man.parent / "ecg_r1_env.json").read_text())
    assert "--model_revision" in env_json["command"] and env_json["batch_size"] == 2
    cmd = env_json["command"]
    assert cmd[cmd.index("--load_args") + 1] == "false" and cmd[cmd.index("--val_dataset_shuffle") + 1] == "false"
