"""GPU stage registry and session-state persistence (src/ecgmeta/stages.py). Offline: local folders and a fake Hub."""
from __future__ import annotations

import json
import os

import pandas as pd
import pytest

from ecgmeta import stages as S


# ---------------------------------------------------------------- registry
def test_every_stage_is_consistent():
    from ecgmeta.runtime import load_profiles

    profiles = set(load_profiles()["profiles"])
    for s in S.STAGES.values():
        assert s.commands and all("scripts/" in c for c in s.commands), s.name
        assert set(s.profiles) <= profiles, (s.name, set(s.profiles) - profiles)
        assert set(s.inputs) <= set(S.INPUT_GROUPS), s.name
        assert set(s.needs_tags) <= {S.RULES_TAG, S.JUDGE_TAG}, s.name
        assert s.hours[0] <= s.hours[1]
        assert set(S.COMMON_STATE) <= set(s.state_dirs), s.name


def test_held_out_stages_need_the_tags_and_judges_run_on_the_e5_family():
    st = S.STAGES
    for name in ("encoders_labels", "rubrics_main", "transfer_green", "transfer_ratescore", "transfer_crimson",
                 "e5", "e9_backbones", "judges_heldout"):
        assert S.RULES_TAG in st[name].needs_tags, name
    assert S.JUDGE_TAG in st["judges_heldout"].needs_tags
    assert not st["judge_tune"].needs_tags            # dev_tuning only: allowed before the freeze
    for name in ("rubrics_main", "judge_tune", "judges_heldout", "e5", "e9_backbones"):
        assert "kaggle_2xt4" not in st[name].profiles and "colab_l4" not in st[name].profiles, name
    assert "kaggle_2xt4" not in st["transfer_crimson"].profiles       # Gemma 3: bf16 only
    assert {"judges.medgemma27b_4bit", "judges.q30b_4bit", "judges.main"} <= set(st["e5"].models)
    assert "--subset e9" not in st["e9_backbones"].commands[0]          # the queue step owns the subset
    assert "gpu_queue_B.sh e9" in st["e9_backbones"].commands[0]
    assert "gpu_queue_B.sh pilot" in st["gen_pilot20"].commands[0]
    assert all("ECGMETA_GPU_ONLY=1" in c for s in st.values() for c in s.commands)


def test_cli_commands_and_list(capsys):
    assert S.main(["commands", "rubrics_main"]) == 0
    assert "gpu_queue_A.sh 6" in capsys.readouterr().out
    assert S.main(["list"]) == 0
    assert "e5" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        S.get_stage("nope")


def test_stage_inputs_on_a_sandbox(sandbox):
    from ecgmeta.config import PATHS

    present, missing = S.stage_inputs("rubrics_main")
    assert any("pairs.parquet" in m for m in missing) and any("ptbxl_database.csv" in m for m in missing)
    p = PATHS.ptbxl_dir
    p.mkdir(parents=True)
    (p / "ptbxl_database.csv").write_text("ecg_id,filename_hr\n7,records500/00000/00007_hr\n")
    (p / "scp_statements.csv").write_text("x\n")
    PATHS.outputs_dir.mkdir(parents=True, exist_ok=True)
    (PATHS.outputs_dir / "pairs.parquet").write_bytes(b"PAR1")
    present, missing = S.stage_inputs("rubrics_main")
    assert not missing
    assert "data/physionet.org/files/ptb-xl/1.0.3/ptbxl_database.csv" in present
    # records of the E9 ECGs come from filename_hr
    PATHS.splits_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"ecg_id": [7], "superclass": ["NORM"]}).to_csv(PATHS.splits_dir / "e9.csv", index=False)
    present, missing = S.stage_inputs("gen_e9")
    assert any(m.endswith("00007_hr.hea") for m in missing) and any(m.endswith("00007_hr.dat") for m in missing)


def test_link_state_merges_without_overwriting(tmp_path):
    repo, state = tmp_path / "repo", tmp_path / "state"
    (repo / "outputs" / "raw" / "m").mkdir(parents=True)
    (repo / "outputs" / "raw" / "m" / "a.jsonl").write_text("1\n")
    made = S.link_state(state, ["outputs/raw", "logs"], repo=repo)
    if os.name == "nt" and not (repo / "logs").is_symlink():
        pytest.skip("no symlink privilege on this Windows account")
    assert set(made) == {"outputs/raw", "logs"}
    assert (repo / "outputs" / "raw").is_symlink() and (state / "outputs/raw/m/a.jsonl").read_text() == "1\n"
    assert S.link_state(state, ["outputs/raw"], repo=repo) == []       # idempotent


# ---------------------------------------------------------------- persistence
def _write(p, text, mode="w"):
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, mode, encoding="utf-8", newline="\n") as fh:
        fh.write(text)


def test_push_sends_only_new_bytes_and_assemble_rebuilds(tmp_path):
    state, drive, home = tmp_path / "state", tmp_path / "drive", tmp_path / "home"
    t = S.DirTarget(drive)
    raw = state / "outputs/raw/m/run0/20261210T000000Z_colab-x.jsonl"
    cfg = state / "outputs/raw/m/run0/config_abc.json"
    _write(raw, '{"pair_key": "1"}\n')
    _write(cfg, '{"a": 1}')
    first = S.push(state, t)
    assert len(first) == 2 and all(S.parse_part(n)[2] == 0 for n in first)
    assert S.push(state, t) == []                                      # nothing new
    _write(raw, '{"pair_key": "2"}\n', mode="a")
    second = S.push(state, t)
    assert len(second) == 1
    rel, gen, a, b = S.parse_part(second[0])
    assert rel.endswith(".jsonl") and gen == 0 and a == len('{"pair_key": "1"}\n') and b == raw.stat().st_size
    # a rewritten (non-append) file starts a new generation
    _write(cfg, '{"a": 22}')
    os.utime(cfg, ns=(1, 1))
    third = S.push(state, t)
    assert [S.parse_part(n)[1] for n in third] == [1]
    rep = S.assemble(t, home)
    assert sorted(rep["written"]) == sorted([raw.relative_to(state).as_posix(), cfg.relative_to(state).as_posix()])
    assert (home / raw.relative_to(state)).read_bytes() == raw.read_bytes()
    assert (home / cfg.relative_to(state)).read_text() == '{"a": 22}'
    # nothing on the target is ever overwritten: every part is still there
    assert set(first + second + third) <= set(t.list())


def test_assemble_never_truncates_or_overwrites_local(tmp_path):
    state, drive, home = tmp_path / "state", tmp_path / "drive", tmp_path / "home"
    t = S.DirTarget(drive)
    _write(state / "logs/a.log", "abc\n")
    _write(state / "logs/b.log", "xyz\n")
    _write(state / "logs/c.log", "new\n")
    S.push(state, t)
    _write(home / "logs/a.log", "ab")                # prefix of remote -> extended
    _write(home / "logs/b.log", "xyz\nmore\n")       # remote is a prefix -> local-newer, untouched
    _write(home / "logs/c.log", "other\n")           # conflict -> local kept, remote under .conflicts
    rep = S.assemble(t, home)
    assert rep["extended"] == ["logs/a.log"] and rep["local-newer"] == ["logs/b.log"] and rep["conflict"] == ["logs/c.log"]
    assert (home / "logs/a.log").read_text() == "abc\n"
    assert (home / "logs/b.log").read_text() == "xyz\nmore\n"
    assert (home / "logs/c.log").read_text() == "other\n"
    assert (home / ".conflicts/logs/c.log").read_text() == "new\n"


def test_resume_pull_sets_the_ledger_so_no_duplicate_parts(tmp_path):
    s1, s2, drive = tmp_path / "s1", tmp_path / "s2", tmp_path / "drive"
    t = S.DirTarget(drive)
    _write(s1 / "outputs/runs/colab-a.csv", "h\nr1\n")
    S.push(s1, t)
    S.pull(s2, t)                                     # a new machine resumes
    assert (s2 / "outputs/runs/colab-a.csv").read_text() == "h\nr1\n"
    assert S.push(s2, t) == []
    _write(s2 / "outputs/runs/colab-a.csv", "r2\n", mode="a")
    names = S.push(s2, t)
    assert len(names) == 1 and S.parse_part(names[0])[2] == len("h\nr1\n")
    # a session that forgot to pull rebuilds its ledger from the target's part names
    s3 = tmp_path / "s3"
    _write(s3 / "outputs/runs/colab-a.csv", "h\nr1\nr2\nr3\n")
    names = S.push(s3, t)
    assert [S.parse_part(n)[2:] for n in names] == [(len("h\nr1\nr2\n"), len("h\nr1\nr2\nr3\n"))]
    out = tmp_path / "home"
    S.assemble(t, out)
    assert (out / "outputs/runs/colab-a.csv").read_text() == "h\nr1\nr2\nr3\n"


def test_remote_state_picks_the_newest_complete_generation():
    names = [S.part_name("a.json", 0, 0, 5), S.part_name("a.json", 1, 0, 7), S.part_name("b.jsonl", 0, 0, 3),
             S.part_name("b.jsonl", 0, 3, 9), S.part_name("c.jsonl", 2, 4, 9)]     # c: no part from byte 0
    st = S.remote_state(names)
    assert st["a.json"]["gen"] == 1 and st["a.json"]["size"] == 7
    assert st["b.jsonl"]["size"] == 9 and len(st["b.jsonl"]["parts"]) == 2
    assert "c.jsonl" not in st


class FakeApi:
    """Minimal HfApi stand-in: a private dataset repo held in memory."""

    def __init__(self, private=True):
        self.files: dict[str, bytes] = {}
        self.private = private
        self.commits = 0

    def repo_info(self, repo_id, repo_type):
        return type("I", (), {"private": self.private})()

    def list_repo_files(self, repo_id, repo_type):
        return sorted(self.files)

    def create_commit(self, repo_id, operations, repo_type, commit_message):
        self.commits += 1
        for op in operations:
            with open(op.path_or_fileobj, "rb") as fh:
                self.files[op.path_in_repo] = fh.read()


def test_hf_target_pushes_parts_in_one_commit_and_refuses_public_repos(tmp_path, monkeypatch):
    pytest.importorskip("huggingface_hub")
    api = FakeApi()
    t = S.HFTarget("hf:me/ecgmeta-state/rubrics_main", api=api)
    monkeypatch.setattr(t, "read", lambda name: api.files[f"rubrics_main/{name}"])
    state = tmp_path / "state"
    _write(state / "outputs/raw/m/run0/x.jsonl", "1\n")
    _write(state / "logs/y.log", "2\n")
    names = S.push(state, t)
    assert api.commits == 1 and len(names) == 2
    assert all(k.startswith("rubrics_main/") for k in api.files)
    assert not list((state / ".persist" / "tmp").glob("*"))          # temporary range files removed
    S.assemble(t, tmp_path / "home")
    assert (tmp_path / "home/logs/y.log").read_text() == "2\n"
    pub = S.HFTarget("hf:me/public", api=FakeApi(private=False))
    _write(state / "logs/z.log", "3\n")
    with pytest.raises(SystemExit, match="not private"):
        S.push(state, pub, ledger={})


def test_push_loop_stops_after_the_last_push(tmp_path):
    state, drive = tmp_path / "state", tmp_path / "drive"
    _write(state / "logs/a.log", "1\n")
    stop = state / ".persist" / "stop"
    calls = []

    def sleep(_):
        calls.append(1)
        _write(state / "logs/a.log", "2\n", mode="a")
        stop.parent.mkdir(parents=True, exist_ok=True)
        stop.touch()

    rounds = S.push_loop(state, S.DirTarget(drive), 1.0, stop, sleep=sleep)
    assert rounds == 2 and calls == [1]
    out = tmp_path / "home"
    S.assemble(S.DirTarget(drive), out)
    assert (out / "logs/a.log").read_text() == "1\n2\n"


def test_cli_state_round_trip(tmp_path, capsys):
    state, drive, home = tmp_path / "state", tmp_path / "drive", tmp_path / "home"
    _write(state / "logs/a.log", "1\n")
    assert S.main(["state", "push", "--state", str(state), "--target", str(drive)]) == 0
    assert S.main(["state", "assemble", "--target", str(drive), "--out", str(home)]) == 0
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])["written"] == 1


# ---------------------------------------------------------------- smoke_e5 and the e5 / e9_backbones gate (METR-09 item 3)
def test_smoke_e5_stage_benches_the_e5_backbones_on_the_judge_family():
    st = S.STAGES[S.SMOKE_STAGE]
    assert S.SMOKE_STAGE == "smoke_e5" and st.profiles == S.JUDGE and not st.needs_tags and not st.needs_smoke
    assert {"judges.q30b_4bit", "judges.medgemma27b_4bit", "judges.q14b_8bit"} <= set(st.models)
    assert set(st.models) == set(S.STAGES["e5"].models)          # every backbone e5 serves can be benched
    assert "bench" in st.inputs and S.INPUT_GROUPS["bench"][0]    # dev pilot pairs are required
    cmd = st.commands[0]
    assert "gpu_queue_A.sh bench" in cmd and "BENCH_MODELS=" in cmd
    assert S.STAGES["e5"].needs_smoke and S.STAGES["e9_backbones"].needs_smoke
    assert not any(s.needs_smoke for n, s in S.STAGES.items() if n not in ("e5", "e9_backbones"))
    assert "smoke_records" in S.STAGES["e5"].inputs and "smoke_records" in S.STAGES["e9_backbones"].inputs
    assert "pairs_e9_e5" in S.STAGES["e5"].inputs and "pairs_e9" in S.STAGES["e9_backbones"].inputs


def test_smoke_e5_command_defaults_and_narrows_bench_models(tmp_path):
    import shutil
    import subprocess

    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("no bash")
    cmd = S.STAGES[S.SMOKE_STAGE].commands[0].replace("bash scripts/gpu_queue_A.sh bench",
                                                         "bash -c 'echo \"$BENCH_MODELS\"'")
    env = {k: v for k, v in os.environ.items() if k != "BENCH_MODELS"}
    out = subprocess.run([bash, "-c", cmd], env=env, capture_output=True, text=True).stdout.split()
    assert {"q30b_4bit", "medgemma27b_4bit", "q14b_8bit"} <= set(out)
    assert set(out) == set(S.e5_backbones_for_run({}))         # the default = what e5 serves (gate passes)
    out = subprocess.run([bash, "-c", cmd], env={**env, "BENCH_MODELS": "q30b_4bit"}, capture_output=True,
                         text=True).stdout.split()
    assert out == ["q30b_4bit"]


def _bench(d, name, rows):
    d.mkdir(parents=True, exist_ok=True)
    (d / name).write_text("\n".join(json.dumps(r) for r in rows) + "\nnot json\n", encoding="utf-8")


def _row(role, fam="a100", n_calls=10, n_ok=10, **kw):
    return {"rubric": "report_score", "role": role, "n_calls": n_calls, "n_ok": n_ok,
            "numerics": f"bfloat16/none/vllm0.32.0/{fam}", "profile": "x", **kw}


def test_smoke_ok_needs_all_calls_answered_on_the_same_family(tmp_path):
    d = tmp_path / "bench"
    _bench(d, "summary_20261208T010000Z_colab-a.jsonl",
           [_row("q30b_4bit"), _row("q30b_4bit", rubric="gem"),
            _row("medgemma27b_4bit", n_ok=9),                         # one call failed
            _row("q14b_8bit", fam="t4")])                             # wrong family
    _bench(d, "summary_20261208T020000Z_colab-b.jsonl", [_row("q14b_4bit", n_calls=0, n_ok=0)])
    rows = S.smoke_records(d)
    assert all("_file" in r for r in rows) and len(rows) == 5
    assert S.smoke_ok("q30b_4bit", "a100", rows)[0]
    assert not S.smoke_ok("q30b_4bit", "h100", rows)[0]
    ok, why = S.smoke_ok("medgemma27b_4bit", "a100", rows)
    assert not ok and "calls failed" in why
    ok, why = S.smoke_ok("q14b_8bit", "a100", rows)
    assert not ok and "family t4" in why
    assert not S.smoke_ok("q14b_4bit", "a100", rows)[0]               # no call made
    assert S.smoke_ok("main", "a100", rows) == (False, "no bench record")
    # a later file with a success counts; a file mixing two families does not
    _bench(d, "summary_20261208T030000Z_colab-c.jsonl", [_row("medgemma27b_4bit")])
    _bench(d, "summary_20261208T040000Z_colab-d.jsonl", [_row("q14b_8bit"), _row("q14b_8bit", fam="t4")])
    rows = S.smoke_records(d)
    assert S.smoke_ok("medgemma27b_4bit", "a100", rows)[0]
    assert not S.smoke_ok("q14b_8bit", "a100", rows)[0]
    # family from the profile when the numerics class is missing
    assert S._row_family({"profile": "colab_a100_40"}) == "a100" and S._row_family({"profile": "nope"}) is None


def test_missing_smoke_follows_the_backbones_the_run_serves(tmp_path):
    d = tmp_path / "bench"
    _bench(d, "summary_20261208T010000Z_colab-a.jsonl", [_row("q30b_4bit"), _row("main")])
    three = {"E5_BACKBONES": "q30b_4bit medgemma27b_4bit q14b_8bit"}
    assert set(S.missing_smoke("e5", "a100", env=three, bench_dir=d)) == {"medgemma27b_4bit", "q14b_8bit"}
    assert set(S.missing_smoke("e9_backbones", "a100", env={}, bench_dir=d)) == \
        set(S.e5_backbones_for_run({})) - {"q30b_4bit", "main"}
    assert S.missing_smoke("e5", "a100", env={"E5_BACKBONES": "main q30b_4bit"}, bench_dir=d) == {}
    assert S.missing_smoke("rubrics_main", "a100", env={}, bench_dir=d) == {}     # not gated


def test_e5_and_e9_need_the_e9_reports_in_pairs(sandbox, monkeypatch):
    """gen_e9 -> 09_generate_reports.py collect -> 10_build_pairs.py -> re-pack, before the --subset e9 step."""
    from ecgmeta.config import PATHS

    p = PATHS.ptbxl_dir
    p.mkdir(parents=True)
    (p / "ptbxl_database.csv").write_text("ecg_id,filename_hr\n")
    (p / "scp_statements.csv").write_text("x\n")
    PATHS.splits_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"ecg_id": [1, 2], "superclass": ["NORM", "MI"]}).to_csv(PATHS.splits_dir / "e9.csv", index=False)
    PATHS.outputs_dir.mkdir(parents=True, exist_ok=True)
    rows = [{"dataset": "ecgerr", "which": "Cpos", "ecg_id": 1}, {"dataset": "e7", "which": "A|real", "ecg_id": 9},
            {"dataset": "e7", "which": "A|zeroed", "ecg_id": 1}]
    pd.DataFrame(rows).to_parquet(PATHS.outputs_dir / "pairs.parquet", index=False)
    assert S.e9_report_counts() == {}
    monkeypatch.delenv("E9_WITH_E5", raising=False)
    for name, group in (("e5", "pairs_e9_e5"), ("e9_backbones", "pairs_e9")):
        _, missing = S.stage_inputs(name)
        assert any(m.startswith(f"<{group}: FileNotFoundError") and "10_build_pairs" in m for m in missing), name
    monkeypatch.setenv("E9_WITH_E5", "0")                       # e5 without its E9 step: not gated
    assert not S.stage_inputs("e5")[1]
    assert S.stage_inputs("e9_backbones")[1]
    rows += [{"dataset": "e7", "which": "A|real", "ecg_id": 1}, {"dataset": "e7", "which": "B|real", "ecg_id": 2},
             {"dataset": "e7", "which": "B|real", "ecg_id": 1}]
    pd.DataFrame(rows).to_parquet(PATHS.outputs_dir / "pairs.parquet", index=False)
    assert S.e9_report_counts() == {"A": 1, "B": 2}
    monkeypatch.delenv("E9_WITH_E5")
    assert not S.stage_inputs("e5")[1] and not S.stage_inputs("e9_backbones")[1]
    # the smoke records are optional inputs: shipped when present
    (PATHS.outputs_dir / "bench").mkdir()
    (PATHS.outputs_dir / "bench" / "summary_20261208T010000Z_x.jsonl").write_text("{}\n")
    assert "outputs/bench/summary_20261208T010000Z_x.jsonl" in S.stage_inputs("e5")[0]


def test_locks_of_held_out_stages(tmp_path):
    import shutil
    import subprocess

    git = shutil.which("git")
    if git is None:
        pytest.skip("no git")
    assert S.STAGES["transfer_crimson"].locks == (S.LOCK_GPU, "env/lock-crimson.txt")
    assert all(S.LOCK_GPU in s.locks for s in S.STAGES.values())
    repo = tmp_path / "r"
    (repo / "env").mkdir(parents=True)
    run = lambda *a: subprocess.run([git, *a], cwd=repo, capture_output=True, check=True)  # noqa: E731
    run("init", "-q")
    run("config", "user.email", "t@t")
    run("config", "user.name", "t")
    (repo / "env" / "lock-gpu.txt").write_text("vllm==0.32.0\n")
    run("add", "env/lock-gpu.txt")
    run("commit", "-q", "-m", "lock")
    assert S.uncommitted_locks("rubrics_main", repo) == []
    assert S.uncommitted_locks("transfer_crimson", repo) == ["env/lock-crimson.txt (missing)"]



def test_every_stage_profile_can_serve_its_models():
    """A stage may only list profiles on which runtime.check_serve accepts every model it serves; otherwise pack
    accepts it and preflight refuses it on the GPU (the 07/12 smoke-on-T4 failure)."""
    from ecgmeta.runtime import RefusedCombo, check_serve

    bad = []
    for name, st in S.STAGES.items():
        for prof in st.profiles:
            for m in st.models:
                section, key = m.split(".", 1)
                try:
                    # as on the GPU; an h100 profile is legal only when the whole of E5 moves (ECGMETA_E5_GPU_FAMILY)
                    env = {"ECGMETA_E5_GPU_FAMILY": "h100"} if prof == "colab_h100" else {}
                    check_serve(section, key, prof, vllm_version="0.32.0", visible_gpus=None, env=env)
                except RefusedCombo as e:
                    bad.append(f"{name} on {prof}: {m}: {e.reasons[0]}")
    assert not bad, bad
