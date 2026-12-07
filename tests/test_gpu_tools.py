"""GPU-session tooling on synthetic data, offline: 11_run_metric subsets (E9 for H5, the fixed MedGemma subset of
the reduced E5, shards), the 20-ECG generator pilot, the dev-only bench, preflight checks, packing, the notebook
driver and the queue scripts (syntax and the steps the audit asks for)."""
from __future__ import annotations

import datetime as dt
import importlib.util
import io
import json
import shutil
import subprocess
import sys
import tarfile
import types
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _script(name):
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        spec = importlib.util.spec_from_file_location("s_" + name.replace(".py", ""), ROOT / "scripts" / name)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(str(ROOT / "scripts"))
    return mod


# ---------------------------------------------------------------- 11_run_metric: E5 MedGemma subset, E9, shards
def _eval5000(n=5000):
    types_ = ["qtc", "axis", "mi_location", "rhythm_sub", "bbb_swap"]
    reals = ["template", "bank", "llm"]
    return pd.DataFrame({"triple_id": [f"t{i:05d}" for i in range(n)], "ecg_id": range(n),
                         "error_type": [types_[i % 5] for i in range(n)],
                         "error_split": "heldout", "realization": [reals[(i // 5) % 3] for i in range(n)]})


def test_medgemma_subset_is_deterministic_proportional_and_ids_only():
    rm = _script("11_run_metric.py")
    ev = _eval5000()
    a = rm.draw_medgemma_subset(ev, 2000, 20261213, ["error_type", "realization"])
    b = rm.draw_medgemma_subset(ev.sample(frac=1, random_state=1), 2000, 20261213, ["error_type", "realization"])
    assert len(a) == 2000 and list(a["triple_id"]) == list(b["triple_id"])       # input order does not matter
    assert set(a["triple_id"]) <= set(ev["triple_id"])
    share = a.groupby(["error_type", "realization"]).size() / 2000
    full = ev.groupby(["error_type", "realization"]).size() / len(ev)
    assert (share - full).abs().max() < 0.002
    c = rm.draw_medgemma_subset(ev, 2000, 1, ["error_type", "realization"])
    assert set(c["triple_id"]) != set(a["triple_id"])                             # the seed matters
    # uneven strata: largest remainder still gives exactly n
    odd = ev.iloc[:1003]
    assert len(rm.draw_medgemma_subset(odd, 400, 7, ["error_type", "realization"])) == 400
    # only IDs and strata are needed: no score column is read
    assert len(rm.draw_medgemma_subset(ev[["triple_id", "error_type", "realization"]], 10, 3, ["error_type"])) == 10


def test_medgemma_subset_file_written_once_and_checked(sandbox):
    from ecgmeta.config import PATHS

    rm = _script("11_run_metric.py")
    PATHS.splits_dir.mkdir(parents=True, exist_ok=True)
    _eval5000(300).to_csv(PATHS.splits_dir / "eval5000.csv", index=False)
    with pytest.raises(SystemExit, match="write-medgemma-subset"):
        rm.medgemma_ids()
    p = rm.write_medgemma_subset()
    ids = rm.medgemma_ids()
    assert len(ids) == 300          # medgemma_n (2000) >= 300 rows: the whole set
    assert rm.write_medgemma_subset() == p                        # same draw: no rewrite
    pd.DataFrame({"triple_id": ["t00001"]}).to_csv(p, index=False)
    with pytest.raises(SystemExit, match="khác"):
        rm.medgemma_ids()                                          # a hand-edited list is refused
    with pytest.raises(SystemExit, match="không ghi đè"):
        rm.write_medgemma_subset()


def _pairs(sandbox_paths):
    rows = []
    for e in (1, 2, 3):
        for model, cond in (("A", "real"), ("A", "zeroed"), ("B", "real"), ("fixed_template", "fixed")):
            rows.append({"dataset": "e7", "item_id": str(e), "which": f"{model}|{cond}", "ecg_id": e,
                         "split": "heldout", "cand": f"{model}{cond}{e}", "ref": f"R{e}", "pair_key": f"{e:02d}{model}{cond}"})
    for i in range(6):
        for which in ("Cpos", "Cneg", "R_as_Cpos"):
            rows.append({"dataset": "ecgerr", "item_id": f"t{i:05d}", "which": which, "ecg_id": 10 + i,
                         "split": "heldout" if i < 4 else "dev", "cand": f"c{i}{which}", "ref": f"r{i}",
                         "pair_key": f"{i:02x}{which}"})
        rows.append({"dataset": "controls", "item_id": f"t{i:05d}", "which": "ctrl_x", "ecg_id": 10 + i,
                     "split": "heldout", "cand": f"k{i}", "ref": f"r{i}", "pair_key": f"{i:02x}ctrl"})
    df = pd.DataFrame(rows)
    sandbox_paths.outputs_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(sandbox_paths.outputs_dir / "pairs.parquet", index=False)
    return df


def test_e9_subset_is_real_condition_on_e9_ecgs(sandbox):
    from ecgmeta.config import PATHS

    rm = _script("11_run_metric.py")
    _pairs(PATHS)
    PATHS.splits_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"ecg_id": [1, 3], "superclass": ["NORM", "MI"]}).to_csv(PATHS.splits_dir / "e9.csv", index=False)
    sel = rm.select_pairs(["ecgerr"], None, "e9", True)        # datasets are ignored: E9 = dataset e7
    assert set(sel["which"]) == {"A|real", "B|real"} and set(sel["ecg_id"]) == {1, 3}


def test_e5_medgemma_subset_adds_dev_tuning_and_shards_partition(sandbox):
    from ecgmeta.config import PATHS

    rm = _script("11_run_metric.py")
    _pairs(PATHS)
    PATHS.splits_dir.mkdir(parents=True, exist_ok=True)
    ev = _eval5000(4)
    ev.to_csv(PATHS.splits_dir / "eval5000.csv", index=False)
    pd.DataFrame({"triple_id": ["t00004"]}).to_csv(PATHS.splits_dir / "dev_tuning.csv", index=False)
    rm.write_medgemma_subset()
    sel = rm.select_pairs(None, None, "e5_medgemma", False)
    assert set(sel["item_id"]) == {"t00000", "t00001", "t00002", "t00003", "t00004"}
    assert "R_as_Cpos" not in set(sel["which"]) and set(sel["dataset"]) == {"ecgerr", "controls"}
    full = rm.select_pairs(None, None, "all", True)
    keys = [set(rm.select_pairs(None, None, "all", True, f"{i}/3")["pair_key"]) for i in range(3)]
    assert set.union(*keys) == set(full["pair_key"]) and sum(map(len, keys)) == full["pair_key"].nunique()
    with pytest.raises(SystemExit):
        rm.shard_filter(full, "3/3")


# ---------------------------------------------------------------- 09_generate_reports: pilot20 + speed
def test_pilot20_takes_four_ecgs_per_superclass():
    g = _script("09_generate_reports.py")
    e9 = pd.DataFrame({"ecg_id": range(100), "superclass": [["NORM", "MI", "STTC", "CD", "HYP"][i % 5]
                                                             for i in range(100)]})
    ids = g.pilot20_ids(e9)
    assert len(ids) == 20 and ids == sorted(ids) and ids == g.pilot20_ids(e9.sample(frac=1, random_state=3))
    assert e9.set_index("ecg_id").loc[ids, "superclass"].value_counts().to_dict() == {s: 4 for s in
                                                                                        ["NORM", "MI", "STTC", "CD", "HYP"]}


def test_speed_row_counts_model_calls_only(tmp_path):
    g = _script("09_generate_reports.py")
    out = tmp_path / "x.jsonl"
    rows = [{"ecg_id": 1, "text": "Sinus rhythm.", "reused_from": None},
            {"ecg_id": 2, "text": "", "reused_from": None},
            {"ecg_id": 3, "text": "Sinus rhythm.", "reused_from": {"ecg_id": 1}}]
    out.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    r = g.speed_row("GEM", "pilot20", ["real"], 3, 10.0, out)
    assert r["n_model_calls"] == 2 and r["s_per_report"] == 5.0 and r["ok"] == 1 and r["empty_or_failed"] == 1


# ---------------------------------------------------------------- bench: dev only
def test_bench_refuses_heldout_and_keeps_dev_types(sandbox, tmp_path):
    from ecgmeta.guard import GoldenRuleViolation

    b = _script("bench_vllm.py")
    tri = pd.DataFrame({"split": ["dev"] * 4, "error_type": ["qtc"] * 4,
                        "error_split": ["dev", "dev", "heldout", "dev"], "R": ["r1", "r2", "r3", "r4"],
                        "Cpos": ["p1", "p2", "p3", None], "Cneg": ["n1", "n2", "n3", "n4"]})
    f = tmp_path / "pilot.parquet"
    tri.to_parquet(f)
    pairs, counts = b.load_dev_pairs(f)
    assert counts["rows_dev_types"] == 3 and len(pairs) == 5           # 2 x (Cpos, Cneg) + 1 Cneg; heldout type dropped
    assert not pairs["cand"].isin(["p3", "n3"]).any()
    tri.loc[0, "split"] = "heldout"
    tri.to_parquet(f)
    with pytest.raises(GoldenRuleViolation, match="outside dev"):
        b.load_dev_pairs(f)
    with pytest.raises(GoldenRuleViolation):
        b.load_dev_pairs(tri.drop(columns=["split"]).to_parquet(f) or f)
    from ecgmeta.config import PATHS

    PATHS.outputs_dir.mkdir(parents=True, exist_ok=True)
    tri.assign(split="dev").to_parquet(PATHS.outputs_dir / "pairs.parquet")
    with pytest.raises(GoldenRuleViolation, match="pairs.parquet"):
        b.load_dev_pairs(PATHS.outputs_dir / "pairs.parquet")


def test_bench_summary_and_projection():
    b = _script("bench_vllm.py")
    R = types.SimpleNamespace
    resps = [R(ok=True, completion_tokens=100, prompt_tokens=1000, latency_s=2.0, finish_reason="stop"),
             R(ok=True, completion_tokens=300, prompt_tokens=1000, latency_s=4.0, finish_reason="length"),
             R(ok=False, completion_tokens=0, prompt_tokens=0, latency_s=0.0, finish_reason=None)]
    s = b.summarize(resps, 10.0)
    assert s["n_ok"] == 2 and s["out_tok_per_s"] == 40.0 and s["finish_length"] == 1 and s["calls_per_s"] == 0.2
    assert b.project_hours(s, 7200) == 10.0


# ---------------------------------------------------------------- preflight
def test_preflight_checks_on_their_own(tmp_path):
    pf = _script("preflight.py")
    from ecgmeta import stages as S
    from ecgmeta.runtime import RefusedCombo

    rep = pf.Report()
    pf.check_guard_env(rep, env={"ECGMETA_UNSAFE_SKIP_GUARD": "1"})
    pf.check_profile(rep, S.STAGES["rubrics_main"], "kaggle_2xt4")
    pf.check_profile(rep, S.STAGES["rubrics_main"], "colab_a100_40")
    pf.check_venv(rep, S.STAGES["train_b"], env={"ECGMETA_VENV": str(tmp_path / "venv")}, prefix=str(tmp_path / "x"))
    levels = [lv for lv, _, _ in rep.items]
    assert levels == ["FAIL", "FAIL", "PASS", "FAIL"] and rep.failed

    def fake_check(section, key, profile):
        if key == "medgemma27b_4bit":
            raise RefusedCombo(["R4: bitsandbytes"])
        return {"numerics": "bfloat16/none/vllm0.32.0/a100", "tensor_parallel_size": 1}

    rep = pf.Report()
    pf.check_models(rep, S.STAGES["e5"], "colab_a100_40", check=fake_check)
    bad = [m for lv, _, m in rep.items if lv == "FAIL"]
    assert len(bad) == 1 and "medgemma" in bad[0]

    class Api:
        def model_info(self, hf_id, revision=None, files_metadata=False):
            if "medgemma" in hf_id:
                raise PermissionError("403 gated")

        def auth_check(self, hf_id):
            pass
    rep = pf.Report()
    pf.check_hf(rep, S.STAGES["e5"], env={}, api=Api())
    assert any(lv == "WARN" and "HF_TOKEN" in m for lv, _, m in rep.items)
    assert any(lv == "FAIL" and "medgemma" in m for lv, _, m in rep.items)

    rep = pf.Report()
    now = dt.datetime(2026, 12, 10, 0, 0, tzinfo=dt.timezone.utc)
    pf.check_deadline(rep, S.STAGES["rubrics_main"], env={"ECGMETA_DEADLINE_UTC": "2026-12-10T00:10:00Z"}, now=now)
    pf.check_deadline(rep, S.STAGES["smoke"], env={"ECGMETA_DEADLINE_UTC": "2026-12-10T05:00:00Z"}, now=now)
    assert [lv for lv, _, _ in rep.items] == ["FAIL", "PASS"]

    st = tmp_path / "state"
    st.mkdir()
    (st / "a.bin").write_bytes(b"0" * 1000)
    rep = pf.Report()
    pf.check_state(rep, "kaggle", env={"ECGMETA_STATE": str(st)})
    assert rep.items[0][0] == "PASS"
    pf.STATE_LIMIT_GB["kaggle"] = 1e-7
    try:
        pf.check_state(rep, "kaggle", env={"ECGMETA_STATE": str(st)})
    finally:
        pf.STATE_LIMIT_GB["kaggle"] = 15.0
    assert rep.items[1][0] == "FAIL"
    assert pf.weights_gib(S.STAGES["e5"]) >= 15.0


# ---------------------------------------------------------------- pack_for_gpu
def test_pack_resolves_model_files_from_metadata_only():
    pk = _script("pack_for_gpu.py")
    from ecgmeta import stages as S

    sib = types.SimpleNamespace
    class Api:
        def model_info(self, hf_id, revision=None, files_metadata=False):
            assert files_metadata
            if "Llama" in hf_id:
                raise PermissionError("gated")
            return types.SimpleNamespace(siblings=[sib(rfilename="config.json", size=10),
                                                   sib(rfilename="model-00001-of-00002.safetensors", size=100),
                                                   sib(rfilename="model-00002-of-00002.safetensors", size=50),
                                                   sib(rfilename="model.safetensors.index.json", size=5),
                                                   sib(rfilename="consolidated.safetensors", size=999),
                                                   sib(rfilename="chat_template.jinja", size=3),
                                                   sib(rfilename="original/x.pth", size=7)])
    out = pk.resolve_model_files(S.STAGES["rewrite"], api=Api())
    by = {m["model"]: m for m in out}
    assert "error" in by["rewriters.main"]
    mi = by["rewriters.third_family"]
    assert "consolidated.safetensors" not in mi["files"] and "chat_template.jinja" in mi["files"]
    assert mi["bytes"] == 10 + 100 + 50 + 5 + 3


def test_pack_tar_and_tmp_dir(tmp_path, monkeypatch):
    pk = _script("pack_for_gpu.py")
    from ecgmeta import stages as S

    for k in ("TMP", "TEMP", "TMPDIR"):          # use_tmp_on sets them: restore after the test
        monkeypatch.setenv(k, str(tmp_path))
    tmp = pk.use_tmp_on(tmp_path / "transfer")
    import tempfile

    try:
        assert Path(tempfile.gettempdir()) == tmp
    finally:
        tempfile.tempdir = None
    f = tmp_path / "a.txt"
    f.write_text("x")
    monkeypatch.setattr(S, "_abs", lambda rel: f)
    pk.write_tar(tmp_path / "o.tar.gz", ["outputs/a.txt"])
    with tarfile.open(tmp_path / "o.tar.gz") as tf:
        assert tf.getnames() == ["outputs/a.txt"]


# ---------------------------------------------------------------- notebook_main
def _tar(path: Path, members: dict[str, bytes]) -> None:
    with tarfile.open(path, "w:gz") as tf:
        for name, data in members.items():
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))


def test_notebook_verify_extract_and_disk(tmp_path):
    nm = _script("notebook_main.py")
    t = tmp_path / "transfer"
    t.mkdir()
    _tar(t / "inputs_x_abc1234.tar.gz", {"outputs/pairs.parquet": b"P", "data/a.csv": b"A"})
    man = {"files": {"inputs_x_abc1234.tar.gz": {"sha256": nm.sha256_file(t / "inputs_x_abc1234.tar.gz"),
                                                  "bytes": (t / "inputs_x_abc1234.tar.gz").stat().st_size}}}
    assert nm.verify_files(t, man, ["inputs_x_abc1234.tar.gz"]) == []
    assert nm.verify_files(t, man, ["missing.tar.gz"]) == ["missing.tar.gz"]
    repo = tmp_path / "repo"
    assert nm.safe_extract(t / "inputs_x_abc1234.tar.gz", repo) == {"written": 2, "identical": 0}
    assert nm.safe_extract(t / "inputs_x_abc1234.tar.gz", repo) == {"written": 0, "identical": 2}
    (repo / "data/a.csv").write_bytes(b"changed")
    with pytest.raises(SystemExit, match="other content"):
        nm.safe_extract(t / "inputs_x_abc1234.tar.gz", repo)
    _tar(t / "evil.tar.gz", {"../x": b"1"})
    with pytest.raises(SystemExit, match="unsafe"):
        nm.safe_extract(t / "evil.tar.gz", repo)
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    assert nm.pick_big([str(a), str(b), "/nope"], free=lambda p: 5 if p == str(b) else 1) == b
    assert nm.deadline_iso(1.5, dt.datetime(2026, 12, 10, tzinfo=dt.timezone.utc)) == "2026-12-10T01:30:00Z"
    assert nm.state_target("kaggle", "e5", "") is None and nm.state_target("kaggle", "e5", "hf:u/r") == "hf:u/r"


# ---------------------------------------------------------------- queue scripts
SHELL = ["_queue_lib.sh", "gpu_queue_A.sh", "gpu_queue_B.sh", "run_stage.sh", "bootstrap_env.sh", "state_sync.sh",
         "serve_vllm.sh"]


@pytest.mark.parametrize("name", SHELL)
def test_shell_scripts_parse(name, tmp_path):
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("no bash")
    text = (ROOT / "scripts" / name).read_bytes().replace(b"\r\n", b"\n")   # git checks out LF (.gitattributes)
    f = tmp_path / name
    f.write_bytes(text)
    out = subprocess.run([bash, "-n", str(f)], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr


def test_queue_b_has_the_audit_steps():
    q = (ROOT / "scripts" / "gpu_queue_B.sh").read_text(encoding="utf-8")
    assert q.index("want pilot") < q.index("want 1 1a")                    # DATA-08: pilot first
    assert "generate \"$g\" pilot20 real" in q and "09_generate_reports.py speed --set pilot20" in q
    assert "--subset e9" in q and "want_only e9" in q                     # HYPO-07 / METR-04 / DATA-01
    assert "e5_medgemma" in q and 'RUNS=0' in q                            # E5 reduced plan
    a = (ROOT / "scripts" / "gpu_queue_A.sh").read_text(encoding="utf-8")
    assert "want_only bench" in a and "bench_vllm.py" in a and "A7_PARTS" in a


def test_notebook_stub_is_thin_and_has_no_outputs():
    nb = json.loads((ROOT / "notebooks" / "run_on_gpu.ipynb").read_text(encoding="utf-8"))
    src = "".join("".join(c["source"]) for c in nb["cells"])
    assert all(c.get("outputs", []) == [] for c in nb["cells"] if c["cell_type"] == "code")
    assert 'MAN["commit"]' in src and "notebook_main.py" in src and "EXPECT_COMMIT == COMMIT" in src
    assert "hf_" not in src.replace("hf:", "")                              # no token in the notebook


# ---------------------------------------------------------------- adversarial review fixes (B2)
def test_steady_rate_excludes_the_model_load(tmp_path):
    import os

    g = _script("09_generate_reports.py")
    batch = tmp_path / "batch"
    batch.mkdir()
    for i, t in enumerate([1000.0, 1010.0, 1020.0, 1030.0]):           # first report 300 s after start (load)
        p = batch / f"real_{i}.txt"
        p.write_text("x")
        os.utime(p, (t, t))
    r = g.steady_rate(batch, t0=700.0)
    assert r == {"s_per_report_steady": 10.0, "s_to_first_report": 300.0}
    assert g.steady_rate(tmp_path / "none") == {"s_per_report_steady": None, "s_to_first_report": None}


def test_bench_refuses_a_file_without_error_type_columns(tmp_path):
    from ecgmeta.guard import GoldenRuleViolation

    b = _script("bench_vllm.py")
    f = tmp_path / "pairs.parquet"
    pd.DataFrame({"split": ["dev"], "cand": ["a"], "ref": ["b"]}).to_parquet(f)
    with pytest.raises(GoldenRuleViolation, match="error_split"):
        b.load_dev_pairs(f)


def test_pack_fingerprint_changes_when_an_input_is_rebuilt(tmp_path, monkeypatch):
    import os

    pk = _script("pack_for_gpu.py")
    from ecgmeta import stages as S

    f = tmp_path / "pairs.parquet"
    f.write_bytes(b"old")
    monkeypatch.setattr(S, "_abs", lambda rel: f)
    a = pk.inputs_fingerprint(["outputs/pairs.parquet"])
    assert pk.inputs_fingerprint(["outputs/pairs.parquet"]) == a
    f.write_bytes(b"rebuilt with E7")
    os.utime(f, (2_000_000_000, 2_000_000_000))
    assert pk.inputs_fingerprint(["outputs/pairs.parquet"]) != a


def test_pack_bundle_must_hold_every_current_tag(monkeypatch):
    pk = _script("pack_for_gpu.py")
    out = {"list-heads": "c1 refs/heads/main\nt1 refs/tags/rules-frozen\nc1 HEAD",
           "show-ref": "c1 refs/heads/main\nt1 refs/tags/rules-frozen"}
    monkeypatch.setattr(pk, "git", lambda *a, check=True: out["list-heads" if "list-heads" in a else "show-ref"])
    assert pk.bundle_is_current(Path("x.bundle"))
    out["show-ref"] += "\nt2 refs/tags/judge-frozen"                      # tag created after the first pack
    assert not pk.bundle_is_current(Path("x.bundle"))
    out["show-ref"] = "c2 refs/heads/main\nt1 refs/tags/rules-frozen"     # branch moved
    assert not pk.bundle_is_current(Path("x.bundle"))


def test_subset_lists_must_be_committed(tmp_path, monkeypatch):
    git = shutil.which("git")
    if git is None:
        pytest.skip("no git")
    from ecgmeta import stages as S

    repo = tmp_path / "r"
    (repo / "splits").mkdir(parents=True)
    run = lambda *a: subprocess.run([git, *a], cwd=repo, capture_output=True, check=True)  # noqa: E731
    run("init", "-q")
    run("config", "user.email", "t@t")
    run("config", "user.name", "t")
    (repo / "splits" / "eval5000.csv").write_text("triple_id\nt1\n")
    run("add", "splits/eval5000.csv")
    run("commit", "-q", "-m", "x")
    (repo / "splits" / "dev_tuning.csv").write_text("triple_id\nd1\n")      # never committed
    st = S.Stage("t", ("true",), (), ("colab_a100_40",), tracked=("splits/eval5000.csv", "splits/dev_tuning.csv",
                                                                  "splits/e5_medgemma.csv"))
    monkeypatch.setitem(S.STAGES, "t", st)
    bad = S.untracked_files("t", repo)
    assert bad == ["splits/dev_tuning.csv (not committed)", "splits/e5_medgemma.csv (missing)"]
    (repo / "splits" / "eval5000.csv").write_text("triple_id\nt9\n")        # edited after the commit
    assert "splits/eval5000.csv (differs from HEAD)" in S.untracked_files("t", repo)
    assert set(S.STAGES["e5"].tracked) >= {"splits/eval5000.csv", "splits/dev_tuning.csv", "splits/e5_medgemma.csv"}
    assert "splits/dev_tuning.csv" in S.STAGES["judge_tune"].tracked


def test_previous_kaggle_states_found_in_nested_input_layouts(tmp_path):
    nm = _script("notebook_main.py")
    for d in ("a/state/outputs", "notebooks/u/b/state/outputs", "c/state"):
        (tmp_path / d).mkdir(parents=True)
    got = nm.previous_kaggle_states(tmp_path)
    assert got == [tmp_path / "a" / "state", tmp_path / "notebooks" / "u" / "b" / "state"]


def test_queue_exits_75_when_the_deadline_cut_it_short(tmp_path):
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("no bash")
    import os

    lib = (ROOT / "scripts" / "_queue_lib.sh").as_posix()        # the library puts <repo>/src on PYTHONPATH itself
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "ECGMETA_DEADLINE_UTC")}
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
    script = f'source "{lib}"; deadline_ok && echo work; finish_queue test'
    kw = dict(cwd=tmp_path, capture_output=True, text=True, encoding="utf-8", errors="replace")
    ok = subprocess.run([bash, "-c", script], env=env, **kw)
    assert ok.returncode == 0 and "work" in ok.stdout, ok.stderr
    past = subprocess.run([bash, "-c", script], env={**env, "ECGMETA_DEADLINE_UTC": "2000-01-01T00:00:00Z"}, **kw)
    assert past.returncode == 75 and "work" not in past.stdout and "75" in past.stderr, past.stderr


def test_generation_stages_render_on_the_gpu_machine(tmp_path, monkeypatch):
    from ecgmeta import stages as S

    q = (ROOT / "scripts" / "gpu_queue_B.sh").read_text(encoding="utf-8")
    gen = q[q.index("generate() {"):]
    assert gen.index('render_inputs "$model" "$set" "$@"') < gen.index("09_generate_reports.py run")
    assert "setup_render.sh" in (ROOT / "scripts" / "bootstrap_env.sh").read_text(encoding="utf-8")
    assert "outputs/generation/inputs" in S.STAGES["gen_e7"].state_dirs
    # index.csv holds absolute paths of the machine that drew the images: never shipped in an input tar
    monkeypatch.setattr(S, "REPO_ROOT", tmp_path)
    for rel in ("outputs/generation/inputs/gem_12x1/images/real/1_hr-0.png",
                "outputs/generation/inputs/gem_12x1/index.csv",
                "outputs/generation/inputs/gem_12x1/wfdb/real/1_hr.hea"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text("x")
    got = [p.relative_to(tmp_path).as_posix() for p in S.INPUT_GROUPS["gen_inputs"][1]()]
    assert got == ["outputs/generation/inputs/gem_12x1/images/real/1_hr-0.png"]


# ---------------------------------------------------------------- smoke gate (METR-09 item 3) and locks
def _smoke_summary(d: Path, rows: list[dict]) -> None:
    d.mkdir(parents=True, exist_ok=True)
    (d / "summary_20261208T010000Z_colab-a.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n",
                                                              encoding="utf-8")


def _ok_row(role, fam="a100"):
    return {"role": role, "n_calls": 5, "n_ok": 5, "numerics": f"bfloat16/none/vllm0.32.0/{fam}"}


def test_preflight_refuses_e5_without_a_smoke_on_the_same_family(tmp_path):
    pf = _script("preflight.py")
    from ecgmeta import stages as S

    d = tmp_path / "bench"
    _smoke_summary(d, [_ok_row("q30b_4bit"), _ok_row("medgemma27b_4bit", fam="t4")])
    env = {"E5_BACKBONES": "q30b_4bit medgemma27b_4bit"}
    rep = pf.Report()
    pf.check_smoke(rep, S.STAGES["e5"], "colab_a100_40", env=env, bench_dir=d)
    (lv, ck, msg), = rep.items
    assert lv == "FAIL" and ck == "smoke" and "medgemma27b_4bit" in msg and "smoke_e5" in msg
    assert "q30b_4bit" not in msg.split("(")[0]
    rep = pf.Report()
    pf.check_smoke(rep, S.STAGES["e9_backbones"], "colab_a100_40", env={"E5_BACKBONES": "q30b_4bit"}, bench_dir=d)
    assert [lv for lv, _, _ in rep.items] == ["PASS"]
    rep = pf.Report()
    pf.check_smoke(rep, S.STAGES["e9_backbones"], "colab_h100", env={"E5_BACKBONES": "q30b_4bit"}, bench_dir=d)
    assert [lv for lv, _, _ in rep.items] == ["FAIL"]                 # an a100 smoke does not cover h100
    rep = pf.Report()
    pf.check_smoke(rep, S.STAGES["e5"], None, env=env, bench_dir=d)
    assert [lv for lv, _, _ in rep.items] == ["FAIL"]
    rep = pf.Report()
    for name in ("rubrics_main", "smoke_e5", "judge_tune"):
        pf.check_smoke(rep, S.STAGES[name], "colab_a100_40", env=env, bench_dir=tmp_path / "none")
    assert rep.items == []                                            # only e5 / e9_backbones are gated


def test_preflight_warns_on_held_out_stages_without_a_committed_lock(tmp_path):
    git = shutil.which("git")
    if git is None:
        pytest.skip("no git")
    pf = _script("preflight.py")
    pk = _script("pack_for_gpu.py")
    from ecgmeta import stages as S

    repo = tmp_path / "r"
    repo.mkdir()
    subprocess.run([git, "init", "-q"], cwd=repo, check=True)
    rep = pf.Report()
    pf.check_locks(rep, S.STAGES["transfer_green"], repo=repo)
    (lv, ck, msg), = rep.items
    assert lv == "WARN" and ck == "locks" and "env/lock-gpu.txt" in msg and "env/lock-green.txt" in msg
    rep = pf.Report()
    for name in ("smoke", "smoke_e5", "judge_tune", "gen_e7"):          # not held-out: no lock check
        pf.check_locks(rep, S.STAGES[name], repo=repo)
    assert rep.items == []
    assert not rep.failed
    # pack_for_gpu sees the same from home
    bench = tmp_path / "bench"
    _smoke_summary(bench, [_ok_row(b) for b in S.e5_backbones_for_run({})])
    assert pk.pack_warnings(S.STAGES["e5"], env={}, bench_dir=bench, repo=repo) == \
        [w for w in pk.pack_warnings(S.STAGES["e5"], env={}, bench_dir=bench, repo=repo) if "lock" in w]
    w = pk.pack_warnings(S.STAGES["e5"], env={}, bench_dir=tmp_path / "none", repo=repo)
    assert any("smoke_e5" in x for x in w) and any("lock" in x for x in w)
    assert pk.pack_warnings(S.STAGES["gen_e9"], env={}, bench_dir=tmp_path / "none", repo=repo) == []


def test_bootstrap_installs_the_bnb_plugin_for_smoke_e5_and_freezes_without_the_repo():
    b = (ROOT / "scripts" / "bootstrap_env.sh").read_text(encoding="utf-8")
    case = next(ln for ln in b.splitlines() if "vllm-bnb-plugin" in ln or "e9_backbones)" in ln)
    assert "smoke_e5" in case
    freezes = [ln for ln in b.splitlines() if "uv pip freeze" in ln and not ln.lstrip().startswith("#")]
    assert len(freezes) == 4 and all("--exclude-editable" in ln for ln in freezes)


def test_runbook_names_only_real_scripts_stages_and_flags():
    import re

    from ecgmeta import stages as S

    doc = (ROOT / "docs" / "COLAB_KAGGLE.md").read_text(encoding="utf-8")
    paths = set(re.findall(r"\b((?:scripts|notebooks|src/ecgmeta|env|configs)/[\w./-]+\.(?:py|sh|ipynb|yaml))", doc))
    assert paths and not [p for p in paths if not (ROOT / p).is_file()], [p for p in paths if not (ROOT / p).is_file()]
    assert "scripts/generators/setup_render.sh" in doc
    assert not re.search(r"(?<!generators/)\bsetup_render\.sh", doc)
    for st in ("smoke_e5", "judge_tune", "judges_heldout", "e5", "e9_backbones", "gen_e9"):
        assert f"`{st}`" in doc and st in S.STAGES
    for needle in ("07_ecgerr.py pilot", "07_ecgerr.py eval-sets", "11_run_metric.py --write-medgemma-subset",
                   "04_freeze_rules.py", "12_analyze.py e6-precision", "git tag judge-frozen",
                   "09_generate_reports.py collect", "10_build_pairs.py", "env/lock-gpu.txt", "BENCH_MODELS",
                   "kaggle.json", "rclone"):
        assert needle in doc, needle



def test_archive_names_survive_kaggle_upload():
    """Kaggle unpacks an uploaded .tar.gz; pack and notebook_main must agree on a name it leaves alone."""
    pk, nm = _script("pack_for_gpu.py"), _script("notebook_main.py")
    assert pk.ARCHIVE_EXT == nm.ARCHIVE_EXT and not pk.ARCHIVE_EXT.endswith((".gz", ".tgz", ".zip", ".tar"))



def test_preflight_hf_fails_when_the_gate_is_closed():
    """model_info succeeds on a gated repo without access; the access itself must be checked (07/12 Llama 403)."""
    from ecgmeta import stages as S

    pf = _script("preflight.py")

    class Api:
        def model_info(self, hf_id, revision=None, files_metadata=False):
            return object()

        def auth_check(self, hf_id):
            if "Llama" in hf_id:
                raise PermissionError("GatedRepoError: not in the authorized list")
    rep = pf.Report()
    pf.check_hf(rep, S.STAGES["rewrite_pilot"], env={"HF_TOKEN": "x"}, api=Api())
    fails = [m for lv, _, m in rep.items if lv == "FAIL"]
    assert len(fails) == 1 and "Llama-3.1-8B-Instruct" in fails[0]
