"""Report generators that run their own inference code (adapter: command), offline with a fake model process.
Batch templates load the model once, log every finished item while the process runs, and resume after a crash."""
from __future__ import annotations

import json
import sys

import pandas as pd

FAKE_MODEL = r'''
import json, os, sys
manifest, fail_key = sys.argv[1], sys.argv[2]
for line in open(manifest, encoding="utf-8"):
    it = json.loads(line)
    if it["key"] == fail_key:
        continue                       # this item produces nothing
    with open(it["out"] + ".part", "w", encoding="utf-8") as fh:
        fh.write(f"report {it['ecg_id']} {it['condition']} | {it['generation']['prompt']}")
    os.replace(it["out"] + ".part", it["out"])
sys.exit(3 if fail_key != "-" else 0)
'''


def _manifest(tmp_path) -> pd.DataFrame:
    rows = [{"ecg_id": e, "condition": c, "source_ecg_id": e, "image": str(tmp_path / f"{c}_{e}.png"),
             "signal": str(tmp_path / f"{c}_{e}.npy")} for e in (11, 12, 13) for c in ("real", "zeroed")]
    return pd.DataFrame(rows)


def test_batch_command_logs_items_and_resumes(sandbox, tmp_path, monkeypatch):
    from ecgmeta.config import PATHS
    from ecgmeta.generation import run_generators as G
    from ecgmeta.io_utils import read_jsonl_dir

    cfg = {"hf_id": "fake/model", "revision": "abc", "prompt": "Write a report.", "decoding": {"temperature": 0.0},
           "system_prompt": "You are a test.", "adapter": "command"}
    monkeypatch.setattr(G, "models", lambda: {"report_generators": {"FAKE": cfg}})
    script = tmp_path / "fake_model.py"
    script.write_text(FAKE_MODEL, encoding="utf-8")
    man = _manifest(tmp_path)
    py = sys.executable

    out1 = G.generate_command("FAKE", man, f'"{py}" "{script}" {{manifest}} zeroed_12', poll_s=0.05)
    rows = list(read_jsonl_dir(PATHS.generation_dir / "raw" / "FAKE"))
    assert len(rows) == 6 and sum(r["ok"] for r in rows) == 5
    bad = next(r for r in rows if not r["ok"])
    assert (bad["ecg_id"], bad["condition"]) == (12, "zeroed") and "exit 3" in bad["error"]
    good = next(r for r in rows if r["ok"])
    assert good["generation"] == {"prompt": "Write a report.", "system_prompt": "You are a test.",
                                  "decoding": {"temperature": 0.0}}
    assert good["text"].endswith("| Write a report.") and good["revision"] == "abc"
    item = json.loads((PATHS.generation_dir / "tmp" / "FAKE" / out1.stem / "manifest.jsonl").read_text(
        encoding="utf-8").splitlines()[0])
    assert set(item) == {"key", "ecg_id", "condition", "source_ecg_id", "image", "signal", "wfdb", "input_id", "out",
                         "generation"}

    out2 = G.generate_command("FAKE", man, f'"{py}" "{script}" {{manifest}} -', poll_s=0.05)   # resume
    assert out2 != out1
    second = [json.loads(x) for x in out2.read_text(encoding="utf-8").splitlines()]
    assert [(r["ecg_id"], r["condition"], r["ok"]) for r in second] == [(12, "zeroed", True)]
    assert G.generate_command("FAKE", man, f'"{py}" "{script}" {{manifest}} -', poll_s=0.05) is None  # all done
