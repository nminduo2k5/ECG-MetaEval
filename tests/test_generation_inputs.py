"""Model-specific generator inputs (generation/inputs.py) and reuse of reports for identical inputs
(run_generators.input_id): swap = the partner's real input, zeroed = one shared zero record."""
from __future__ import annotations

import json
import sys
from types import SimpleNamespace as NS

import pandas as pd
import pytest

COUNTING_MODEL = r'''
import json, os, sys
manifest, calls = sys.argv[1], sys.argv[2]
for line in open(manifest, encoding="utf-8"):
    it = json.loads(line)
    with open(calls, "a", encoding="utf-8") as fh:
        fh.write(it["key"] + "\n")
    with open(it["out"] + ".part", "w", encoding="utf-8") as fh:
        fh.write("report of " + it["image"])
    os.replace(it["out"] + ".part", it["out"])
'''

FAKE_RENDERER = r'''
import pathlib, sys
args = sys.argv[1:]
inp, out = pathlib.Path(args[args.index("-i") + 1]), pathlib.Path(args[args.index("-o") + 1])
here = pathlib.Path(__file__).parent
if (here / "fail.txt").exists():
    sys.exit(0)                      # exits cleanly but draws nothing
for hea in sorted(inp.glob("*.hea")):
    (out / f"{hea.stem}-0.png").write_bytes(("png " + hea.stem).encode())
    with open(here / "drawn.txt", "a", encoding="utf-8") as fh:
        fh.write(hea.stem + "\n")
'''


def _logged(model: str) -> dict:
    from ecgmeta.config import PATHS
    from ecgmeta.io_utils import read_jsonl_dir

    return {(r["ecg_id"], r["condition"]): r for r in read_jsonl_dir(PATHS.generation_dir / "raw" / model)}


def test_identical_inputs_call_the_model_once(sandbox, tmp_path, monkeypatch):
    from ecgmeta.generation import run_generators as G

    cfg = {"hf_id": "fake/model", "revision": "abc", "prompt": "Write a report.", "adapter": "command",
           "inputs": ["image"]}
    monkeypatch.setattr(G, "models", lambda: {"report_generators": {"FAKE": cfg}})
    script = tmp_path / "count.py"
    script.write_text(COUNTING_MODEL, encoding="utf-8")
    calls = tmp_path / "calls.txt"
    rows = []
    for e, partner in ((11, 12), (12, 11)):          # 11 and 12 are each other's swap partner
        rows += [{"ecg_id": e, "condition": "real", "source_ecg_id": e, "image": f"real/{e}.png",
                  "image_sha256": f"sha{e}"},
                 {"ecg_id": e, "condition": "swap", "source_ecg_id": partner, "image": f"real/{partner}.png",
                  "image_sha256": f"sha{partner}"},
                 {"ecg_id": e, "condition": "zeroed", "source_ecg_id": e, "image": "zeroed/zero_hr-0.png",
                  "image_sha256": "sha_zero"}]
    man = pd.DataFrame(rows)
    cmd = f'"{sys.executable}" "{script}" {{manifest}} "{calls}"'

    G.generate_command("FAKE", man[man["condition"] != "swap"], cmd, poll_s=0.05)
    assert calls.read_text(encoding="utf-8").split() == ["real_11", "zeroed_11", "real_12"]   # one zeroed call
    log = _logged("FAKE")
    assert len(log) == 4 and all(r["ok"] for r in log.values())
    z12 = log[(12, "zeroed")]
    assert z12["text"] == log[(11, "zeroed")]["text"] == "report of zeroed/zero_hr-0.png"
    assert (z12["reused_from"]["ecg_id"], z12["reused_from"]["condition"]) == (11, "zeroed")
    assert log[(11, "zeroed")]["reused_from"] is None and z12["input_id"] == log[(11, "zeroed")]["input_id"]

    calls.unlink()
    G.generate_command("FAKE", man, cmd, poll_s=0.05)       # swap items: the partners' real reports, no model call
    assert not calls.exists()
    log = _logged("FAKE")
    assert log[(11, "swap")]["text"] == log[(12, "real")]["text"] == "report of real/12.png"
    assert (log[(11, "swap")]["reused_from"]["ecg_id"], log[(11, "swap")]["reused_from"]["condition"]) == (12, "real")
    assert log[(12, "swap")]["text"] == log[(11, "real")]["text"]
    assert G.generate_command("FAKE", man, cmd, poll_s=0.05) is None


def test_a_failed_input_fails_every_item_that_shares_it(sandbox, tmp_path, monkeypatch):
    from ecgmeta.generation import run_generators as G

    cfg = {"hf_id": "fake/model", "revision": "abc", "prompt": "p", "adapter": "command", "inputs": ["image"]}
    monkeypatch.setattr(G, "models", lambda: {"report_generators": {"FAKE": cfg}})
    man = pd.DataFrame([{"ecg_id": e, "condition": "zeroed", "source_ecg_id": e, "image": "z.png",
                         "image_sha256": "sha_zero"} for e in (11, 12)])
    G.generate_command("FAKE", man, f'"{sys.executable}" -c "import sys; sys.exit(2)" {{manifest}}', poll_s=0.05)
    log = _logged("FAKE")
    assert not any(r["ok"] for r in log.values()) and all("exit 2" in r["error"] for r in log.values())
    assert all(r["reused_from"] is None for r in log.values())


def test_input_id_hashes_only_what_the_model_reads():
    from ecgmeta.generation.run_generators import input_id

    img_only = {"hf_id": "m", "revision": "r", "prompt": "p", "inputs": ["image"]}
    both = {**img_only, "inputs": ["image", "wfdb"]}
    a = NS(image="a.png", image_sha256="x", wfdb="w1", wfdb_sha256="s1")
    b = NS(image="b.png", image_sha256="x", wfdb="w2", wfdb_sha256="s2")
    assert input_id(img_only, a) == input_id(img_only, b)
    assert input_id(both, a) != input_id(both, b)
    for change in ({"prompt": "q"}, {"revision": "r2"}, {"repo_commit": "c2"}, {"decoding": {"max_new_tokens": 9}}):
        assert input_id({**img_only, **change}, a) != input_id(img_only, a)
    assert input_id(img_only, NS(image="c.png")) != input_id(img_only, NS(image="d.png"))   # no sha: the path


def test_zero_record_has_ptbxl_format(tmp_path):
    import numpy as np
    import wfdb

    from ecgmeta.generation.inputs import PTBXL_LEADS, write_zero_record

    r = wfdb.rdrecord(str(write_zero_record(tmp_path)))
    assert r.fs == 500 and r.p_signal.shape == (5000, 12) and not np.any(r.p_signal)
    assert r.sig_name == PTBXL_LEADS and r.units == ["mV"] * 12 and r.fmt == ["16"] * 12
    assert list(r.adc_gain) == [1000.0] * 12 and list(r.baseline) == [0] * 12


def test_render_draws_only_missing_images_and_builds_model_manifests(sandbox, tmp_path, monkeypatch):
    from ecgmeta.config import PATHS
    from ecgmeta.generation import inputs as I

    tool = tmp_path / "tool"
    tool.mkdir()
    (tool / "gen.py").write_text(FAKE_RENDERER, encoding="utf-8")
    gens = {"IMG": {"hf_id": "m", "render": "fake", "inputs": ["image"]},
            "SIG": {"hf_id": "m2", "render": "fake", "inputs": ["image", "wfdb"]}}
    monkeypatch.setattr(I, "models", lambda: {"render_profiles": {"fake": {"script": "gen.py", "args": ["-se", "0"]}},
                                              "report_generators": gens})

    def fake_stage(ids, d):
        d.mkdir(parents=True, exist_ok=True)
        for e in ids:
            for ext in (".hea", ".dat"):
                (d / f"{I.record_name(e)}{ext}").write_text(f"{e}{ext}", encoding="utf-8")
        return {int(e): d / I.record_name(e) for e in ids}

    monkeypatch.setattr(I, "stage_records", fake_stage)
    PATHS.splits_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"ecg_id": [11, 12, 13], "patient_id": [1, 2, 3], "swap_ecg_id": [12, 13, 11],
                  "swap_patient_id": [2, 3, 1]}).to_csv(PATHS.splits_dir / "e7_swap.csv", index=False)
    drawn = tool / "drawn.txt"

    I.render("fake", [11], ["real", "zeroed"], sys.executable, tool)
    assert drawn.read_text(encoding="utf-8").split() == ["00011_hr", "zero_hr"]
    idx = I.render("fake", [11, 12, 13], ["real", "zeroed", "swap"], sys.executable, tool)
    assert drawn.read_text(encoding="utf-8").split() == ["00011_hr", "zero_hr", "00012_hr", "00013_hr"]
    assert len(idx) == 4 and sorted(idx["condition"].unique()) == ["real", "zeroed"]
    assert idx.set_index("record").loc["00012_hr", "image_sha256"] == I.sha256_file(
        I.image_path("fake", "real", "00012_hr"))

    man = I.model_manifest("SIG", [11, 12], ["real", "swap", "zeroed"]).set_index(["ecg_id", "condition"])
    assert man.loc[(11, "swap"), "image"] == man.loc[(12, "real"), "image"]
    assert man.loc[(11, "swap"), "wfdb"].endswith("00012_hr") and man.loc[(11, "swap"), "source_ecg_id"] == 12
    assert man.loc[(11, "zeroed"), "image_sha256"] == man.loc[(12, "zeroed"), "image_sha256"]
    assert man.loc[(12, "zeroed"), "wfdb"].endswith(I.ZERO_RECORD)
    assert man.loc[(11, "zeroed"), "wfdb_sha256"] == I.record_sha256(man.loc[(11, "zeroed"), "wfdb"])
    img_only = I.model_manifest("IMG", [11], ["real"])
    assert (img_only["wfdb"] == "").all() and (img_only["wfdb_sha256"] == "").all()
    with pytest.raises(SystemExit, match="thiếu 1 ảnh"):
        I.model_manifest("SIG", [14], ["real"])

    (tool / "fail.txt").write_text("x", encoding="utf-8")
    with pytest.raises(SystemExit, match="thiếu 1 ảnh"):
        I.render("fake", [14], ["real"], sys.executable, tool)
    assert not I.image_path("fake", "real", "00014_hr").exists()


def test_generators_with_a_render_profile_name_their_inputs():
    from ecgmeta.config import models

    m = models()
    for key, cfg in m["report_generators"].items():
        if cfg.get("render"):
            assert cfg["render"] in m["render_profiles"], key
            assert set(cfg["inputs"]) <= {"image", "wfdb"} and "image" in cfg["inputs"], key
    for name, prof in m["render_profiles"].items():
        assert {"repo", "commit", "subdir", "script", "args"} <= set(prof), name
        assert len(prof["commit"]) == 40, name
    assert json.dumps(m["render_profiles"])  # plain data


def test_report_part_after_think_scores_the_summary_and_labels():
    from ecgmeta.generation.run_generators import report_text

    out = "<think>\n**Step 1** rate 72</think>\n\nSinus rhythm with LVH.\n\n<answer>SR; LVH</answer>"
    assert report_text(out, "after_think") == ("Sinus rhythm with LVH.\n\nSR; LVH", "ok")
    assert report_text(out, "full") == (out, "ok")
    assert report_text("<think>loop loop loop", "after_think") == (None, "no_think_close")
    assert report_text("<think>x</think>  ", "after_think") == (None, "empty_after_think")
    with pytest.raises(ValueError):
        report_text(out, "summary")
