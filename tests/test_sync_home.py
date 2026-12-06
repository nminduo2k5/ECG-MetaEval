"""scripts/sync_home.py on a throwaway git repo and a sandboxed output tree: per-file rules (identical, new,
extended, local-newer, conflict), session provenance (ancestor, held-out before the tag), MIXED NUMERICS, call rows
without ns, the supersession ledger, secrets, bench files with held-out keys and the runs.csv merge."""
from __future__ import annotations

import csv
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from ecgmeta import guard as G

ROOT = Path(__file__).resolve().parents[1]
SID = "colab-20261210T010203Z-ab12"
CANON = "bfloat16/none/vllm0.32.0/a100"


def _script(name):
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        spec = importlib.util.spec_from_file_location(name.replace(".py", ""), ROOT / "scripts" / name)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(str(ROOT / "scripts"))
    return mod


def _git(repo, *args):
    out = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    return out.stdout.strip()


def _w(p: Path, text: str, mode="w"):
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, mode, encoding="utf-8", newline="\n") as fh:
        fh.write(text)


@pytest.fixture
def env(sandbox, tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "t@example.invalid")
    _git(repo, "config", "user.name", "t")
    _git(repo, "config", "core.autocrlf", "false")
    _w(repo / "RULES.md", "# R\n\n## 16. Sai lệch so với kế hoạch\n| 07/12 | x |\n")
    _w(repo / "configs/a.yaml", "a: 1\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "init")
    commit = _git(repo, "rev-parse", "HEAD")
    monkeypatch.setattr(G, "REPO_ROOT", repo)
    monkeypatch.delenv("ECGMETA_UNSAFE_SKIP_GUARD", raising=False)
    sh = _script("sync_home.py")
    monkeypatch.setattr(sh, "HOME", repo)
    inc = tmp_path / "incoming" / "state"
    return {"repo": repo, "commit": commit, "sh": sh, "inc": inc, "home": sandbox}


def _session(inc, commit, stage="smoke", sid=SID, **kw):
    _w(inc / "outputs/sessions" / f"{sid}.json",
       json.dumps({"session_id": sid, "commit": commit, "dirty": False, "stage": stage, "env": {}, **kw}))


def _actions(plan):
    return {a["rel"]: a["action"] for a in plan["actions"]}


def test_file_rules_and_apply(env):
    from ecgmeta.config import PATHS

    sh, inc = env["sh"], env["inc"]
    _session(inc, env["commit"])
    base = "outputs/raw/bleu4/default"
    _w(inc / base / f"20261210T0102Z_{SID}.jsonl", '{"pair_key": "aaaaaaaaaaaaaaaaaaaa"}\n')          # new
    _w(inc / base / f"20261210T0103Z_{SID}.jsonl", "line1\nline2\n")                                  # extended
    _w(PATHS.raw_dir / "bleu4/default" / f"20261210T0103Z_{SID}.jsonl", "line1\n")
    _w(inc / base / f"20261210T0104Z_{SID}.jsonl", "x\n")                                             # identical
    _w(PATHS.raw_dir / "bleu4/default" / f"20261210T0104Z_{SID}.jsonl", "x\n")
    _w(inc / base / f"20261210T0105Z_{SID}.jsonl", "a\n")                                             # local-newer
    _w(PATHS.raw_dir / "bleu4/default" / f"20261210T0105Z_{SID}.jsonl", "a\nb\n")
    _w(inc / base / f"20261210T0106Z_{SID}.jsonl", "q\n")                                             # conflict
    _w(PATHS.raw_dir / "bleu4/default" / f"20261210T0106Z_{SID}.jsonl", "r\n")
    _w(inc / ".persist/ledger.json", "{}")                                                            # skipped
    plan = sh.plan_sync(inc.parent)
    acts = _actions(plan)
    assert acts[f"{base}/20261210T0102Z_{SID}.jsonl"] == "new"
    assert acts[f"{base}/20261210T0103Z_{SID}.jsonl"] == "extended"
    assert acts[f"{base}/20261210T0104Z_{SID}.jsonl"] == "identical"
    assert acts[f"{base}/20261210T0105Z_{SID}.jsonl"] == "local-newer"
    assert acts[f"{base}/20261210T0106Z_{SID}.jsonl"] == "conflict"
    assert not any(".persist" in r for r in acts)
    assert sh.exit_code(plan) == 2
    # dry-run wrote nothing
    assert not (PATHS.raw_dir / "bleu4/default" / f"20261210T0102Z_{SID}.jsonl").exists()
    sh.apply_plan(plan)
    assert (PATHS.raw_dir / "bleu4/default" / f"20261210T0103Z_{SID}.jsonl").read_text() == "line1\nline2\n"
    assert (PATHS.raw_dir / "bleu4/default" / f"20261210T0105Z_{SID}.jsonl").read_text() == "a\nb\n"
    assert (PATHS.raw_dir / "bleu4/default" / f"20261210T0106Z_{SID}.jsonl").read_text() == "r\n"   # home kept
    q = PATHS.outputs_dir / "quarantine" / SID / base / f"20261210T0106Z_{SID}.jsonl"
    assert q.read_text() == "q\n"


def test_session_not_an_ancestor_is_refused(env):
    sh, inc = env["sh"], env["inc"]
    _session(inc, "0" * 40)
    _w(inc / f"outputs/raw/bleu4/default/x_{SID}.jsonl", "1\n")
    plan = sh.plan_sync(inc.parent)
    assert SID in plan["refused_sessions"] and sh.exit_code(plan) == 3
    assert set(_actions(plan).values()) == {"refused"}


def test_no_session_manifest_refuses_everything(env):
    sh, inc = env["sh"], env["inc"]
    _w(inc / "outputs/raw/bleu4/default/x.jsonl", "1\n")
    plan = sh.plan_sync(inc.parent)
    assert set(_actions(plan).values()) == {"refused"} and sh.exit_code(plan) == 3


def test_heldout_outputs_before_the_tag_are_refused_then_accepted(env):
    from ecgmeta.config import PATHS

    sh, inc, repo = env["sh"], env["inc"], env["repo"]
    pk = "b" * 20
    PATHS.outputs_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"pair_key": [pk, "c" * 20], "split": ["heldout", "dev"]}).to_parquet(PATHS.outputs_dir / "pairs.parquet")
    _session(inc, env["commit"], stage="smoke")      # the stage label says nothing: the pair keys decide
    _w(inc / f"outputs/raw/bleu4/default/x_{SID}.jsonl", json.dumps({"pair_key": pk}) + "\n")
    plan = sh.plan_sync(inc.parent)
    assert "rules-frozen" in " ".join(plan["refused_sessions"][SID])
    _git(repo, "tag", "rules-frozen")
    plan = sh.plan_sync(inc.parent)
    assert not plan["refused_sessions"] and _actions(plan)[f"outputs/raw/bleu4/default/x_{SID}.jsonl"] == "new"
    # a judge metric on held-out also needs judge-frozen
    _w(inc / f"outputs/raw/ecgjudge/main/run0/x_{SID}.jsonl", json.dumps({"pair_key": pk}) + "\n")
    plan = sh.plan_sync(inc.parent)
    assert "judge-frozen" in " ".join(plan["refused_sessions"][SID])


def test_unsafe_guard_and_dirty_sessions_are_refused(env):
    sh, inc = env["sh"], env["inc"]
    _session(inc, env["commit"], env={"ECGMETA_UNSAFE_SKIP_GUARD": "1"}, dirty=True)
    _w(inc / f"logs/x_{SID}.log", "1\n")
    why = " ".join(sh.plan_sync(inc.parent)["refused_sessions"][SID])
    assert "UNSAFE_SKIP_GUARD" in why and "dirty" in why


def _cfg(numerics, backbone="main"):
    return json.dumps({"backbone": backbone, "runtime": {"numerics": numerics}})


def test_mixed_numerics_quarantines_the_variant(env):
    from ecgmeta.config import PATHS

    sh, inc = env["sh"], env["inc"]
    _session(inc, env["commit"])
    v = "outputs/raw/report_score/main/run0"
    _w(inc / v / "config_new.json", _cfg(CANON))
    _w(inc / v / f"20261210T0102Z_{SID}.jsonl", "{}\n")
    _w(PATHS.raw_dir / "report_score/main/run0/config_old.json", _cfg("float16/none/vllm0.32.0/t4"))
    plan = sh.plan_sync(inc.parent)
    assert "MIXED NUMERICS" in plan["bad_variants"][v]
    assert {a for r, a in _actions(plan).items() if r.startswith(v)} == {"quarantine"}
    assert sh.exit_code(plan) == 2


def test_several_configs_in_one_variant_are_quarantined_except_judges(env):
    from ecgmeta.config import PATHS

    sh, inc = env["sh"], env["inc"]
    _session(inc, env["commit"])
    v = "outputs/raw/report_score/main/run1"
    _w(inc / v / "config_new.json", _cfg(CANON))
    _w(inc / v / f"20261210T0102Z_{SID}.jsonl", "{}\n")
    _w(PATHS.raw_dir / "report_score/main/run1/config_old.json", _cfg(CANON))   # same numerics, other config
    j = "outputs/raw/ecgjudge/main/run0"                                       # A8 tuning rounds: exempt
    _w(inc / j / "config_round2.json", _cfg(CANON))
    _w(PATHS.raw_dir / "ecgjudge/main/run0/config_round1.json", _cfg(CANON))
    plan = sh.plan_sync(inc.parent)
    assert "SEVERAL CONFIGS" in plan["bad_variants"][v]
    assert j not in plan["bad_variants"]
    assert {a for r, a in _actions(plan).items() if r.startswith(v)} == {"quarantine"}


def test_non_canonical_numerics_and_registered_deviation(env):
    sh = env["sh"]
    rules_with = "## 16. Sai lệch\n| D-fp16-main | ... |\n"
    assert sh.numerics_allowed(CANON, "main", "") is None
    assert "not canonical" in sh.numerics_allowed("bfloat16/none/vllm0.32.0/l4", "main", "")
    assert "no row" in sh.numerics_allowed("float16/none/vllm0.32.0/t4", "main", "")
    assert sh.numerics_allowed("float16/none/vllm0.32.0/t4", "main", rules_with) is None
    assert sh.numerics_allowed("bfloat16/none/vllm0.34.0/a100", "main", "") is not None


def test_call_rows_need_ns_and_a_known_server(env):
    sh, inc = env["sh"], env["inc"]
    _session(inc, env["commit"])
    srv = "srv-20261210T010203Z-beef"
    _w(inc / "outputs/servers" / f"{srv}.json", json.dumps({"server_id": srv, "session_id": SID}))
    v = "outputs/raw/report_score/main/run0"
    _w(inc / v / "config_a.json", _cfg(CANON))
    ns = "Qwen/Qwen3-8B@b968826d+" + CANON.replace("/", "_")
    good = json.dumps({"key": "k", "ns": ns, "server_id": srv}) + "\n"
    _w(inc / v / f"_calls/20261210T0102Z_{SID}.jsonl", good)
    _w(inc / v / f"_calls/20261210T0103Z_{SID}.jsonl", good + json.dumps({"key": "k2", "ns": None}) + "\n")
    _w(inc / v / f"_calls/20261210T0104Z_{SID}.jsonl",
       json.dumps({"key": "k", "ns": "x+float16_none_vllm0.32.0_t4", "server_id": srv}) + "\n")
    acts = _actions(sh.plan_sync(inc.parent))
    assert acts[f"{v}/_calls/20261210T0102Z_{SID}.jsonl"] == "new"
    assert acts[f"{v}/_calls/20261210T0103Z_{SID}.jsonl"] == "quarantine"
    assert acts[f"{v}/_calls/20261210T0104Z_{SID}.jsonl"] == "quarantine"


def test_superseded_secret_and_bench(env):
    from ecgmeta.config import PATHS

    sh, inc = env["sh"], env["inc"]
    _session(inc, env["commit"])
    rew = f"ecgerr/rewrites/20261209T0000Z_{SID}.jsonl"
    _w(inc / rew, '{"triple_id": "t1"}\n')
    _w(PATHS.ecgerr_dir / "rewrites" / Path(rew).name, '{"triple_id": "t1"}\n')
    sh.supersede(rew, "mixed numerics in role main")
    _w(inc / f"logs/leak_{SID}.log", "token hf_" + "A" * 34 + "\n")
    pk = "d" * 20
    PATHS.outputs_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"pair_key": [pk], "split": ["heldout"]}).to_parquet(PATHS.outputs_dir / "pairs.parquet")
    _w(inc / f"outputs/bench/main/report_score/_calls/x_{SID}.jsonl", json.dumps({"key": pk}) + "\n")
    acts = _actions(sh.plan_sync(inc.parent))
    assert acts[rew] == "superseded"
    assert acts[f"logs/leak_{SID}.log"] == "quarantine"
    assert acts[f"outputs/bench/main/report_score/_calls/x_{SID}.jsonl"] == "quarantine"
    led = (PATHS.ecgerr_dir / "rewrites" / "_superseded.jsonl").read_text().splitlines()
    assert json.loads(led[0])["rel"] == rew


def test_runs_csv_rows_are_merged_once(env):
    from ecgmeta.config import PATHS
    from ecgmeta.io_utils import RUNS_COLUMNS

    sh, inc = env["sh"], env["inc"]
    _session(inc, env["commit"])
    rows = [{c: "" for c in RUNS_COLUMNS} | {"timestamp": f"t{i}", "task": "metric:x"} for i in range(2)]
    p = inc / "outputs/runs" / f"{SID}.csv"
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=RUNS_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    plan = sh.plan_sync(inc.parent)
    stats = sh.apply_plan(plan)
    assert stats["runs_rows_added"] == 2
    assert sh.merge_runs(p, PATHS.runs_csv) == 0                 # second merge adds nothing
    with open(PATHS.runs_csv, newline="", encoding="utf-8") as fh:
        assert [r["timestamp"] for r in csv.DictReader(fh)] == ["t0", "t1"]


def test_main_writes_a_report_and_returns_the_code(env, monkeypatch, capsys):
    from ecgmeta.config import PATHS

    sh, inc = env["sh"], env["inc"]
    _session(inc, env["commit"])
    _w(inc / f"logs/a_{SID}.log", "1\n")
    monkeypatch.setattr(sys, "argv", ["sync_home.py", "--incoming", str(inc.parent)])
    assert sh.main() == 0
    assert "DRY-RUN" in capsys.readouterr().out
    assert len(list((PATHS.outputs_dir / "sync_reports").glob("*.json"))) == 1


def test_machine_local_generation_files_are_not_copied_home(env):
    sh, inc = env["sh"], env["inc"]
    _session(inc, env["commit"])
    _w(inc / "outputs/generation/inputs/gem_12x1/index.csv", "image\n/kaggle/temp/x.png\n")
    _w(inc / "outputs/generation/inputs/gem_12x1/images/real/1_hr-0.png", "png")
    acts = _actions(sh.plan_sync(inc.parent))
    assert acts["outputs/generation/inputs/gem_12x1/index.csv"] == "machine-local"
    assert acts["outputs/generation/inputs/gem_12x1/images/real/1_hr-0.png"] == "new"
