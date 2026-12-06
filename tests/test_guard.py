"""Golden-rule guard (src/ecgmeta/guard.py) on a throwaway git repository: frozen paths (CRIT-02), dated re-freeze
tags with a RULES.md §16 row, commit-aware checks (outputs synced from a GPU session), and the model-family rule
(ECGE-05 / METR-07)."""
from __future__ import annotations

import copy
import subprocess

import pytest

from ecgmeta import guard as G
from ecgmeta.config import models

FILES = {
    "RULES.md": ("# Rules\n\n## 15. Kết quả\nx\n\n## 16. Sai lệch so với kế hoạch\n\n"
                 "| Ngày | Thay đổi |\n|---|---|\n"),
    "configs/a.yaml": "a: 1\n",
    "splits/dev.csv": "ecg_id\n1\n",
    "prompts/rubrics/r.txt": "rubric\n",
    "prompts/ecgjudge/a1.txt": "agent\n",
    "src/ecgmeta/stats/core.py": "X = 1\n",
    "src/ecgmeta/experiments/e2.py": "Y = 1\n",
    "src/ecgmeta/judges/aggregate.py": "Z = 1\n",
    "src/ecgmeta/judges/client.py": "C = 1\n",
    "src/ecgmeta/ecgerr/levels.py": "L = 1\n",
    "src/ecgmeta/ecgerr/consistency.py": "K = 1\n",
    "src/ecgmeta/ecgerr/errors.py": "E = 1\n",
    "README.md": "readme\n",
}


def _run(repo, *args):
    out = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    return out.stdout.strip()


def _write(repo, rel, text):
    p = repo / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8", newline="\n")


def _commit(repo, msg):
    _run(repo, "add", "-A")
    _run(repo, "commit", "-q", "-m", msg)
    return _run(repo, "rev-parse", "HEAD")


@pytest.fixture
def repo(tmp_path, monkeypatch):
    r = tmp_path / "repo"
    r.mkdir()
    _run(r, "init", "-q")
    _run(r, "config", "user.email", "t@example.invalid")
    _run(r, "config", "user.name", "t")
    _run(r, "config", "core.autocrlf", "false")
    for rel, text in FILES.items():
        _write(r, rel, text)
    _commit(r, "init")
    monkeypatch.setattr(G, "REPO_ROOT", r)
    monkeypatch.delenv("ECGMETA_UNSAFE_SKIP_GUARD", raising=False)
    return r


HELD = ["dev", "heldout"]


def test_no_tag_blocks_heldout_but_not_dev(repo):
    G.assert_heldout_allowed(["dev"])
    with pytest.raises(G.GoldenRuleViolation, match="does not exist"):
        G.assert_heldout_allowed(HELD)


@pytest.mark.parametrize("rel", ["RULES.md", "configs/a.yaml", "splits/dev.csv", "prompts/rubrics/r.txt",
                                 "src/ecgmeta/stats/core.py", "src/ecgmeta/experiments/e2.py",
                                 "src/ecgmeta/judges/aggregate.py", "src/ecgmeta/ecgerr/levels.py",
                                 "src/ecgmeta/ecgerr/consistency.py"])
def test_frozen_paths_block_after_the_tag(repo, rel):
    _run(repo, "tag", G.RULES_TAG)
    G.assert_heldout_allowed(HELD)
    _write(repo, rel, "changed\n")
    with pytest.raises(G.GoldenRuleViolation, match="have changed"):
        G.assert_heldout_allowed(HELD)


def test_new_files_and_unfrozen_files_are_allowed(repo):
    _run(repo, "tag", G.RULES_TAG)
    _write(repo, "splits/eval5000.csv", "ecg_id\n2\n")
    _write(repo, "src/ecgmeta/ecgerr/errors.py", "E = 2\n")   # generator code is not in the frozen list
    _write(repo, "README.md", "changed\n")
    _commit(repo, "after")
    G.assert_heldout_allowed(HELD)
    (repo / "configs" / "a.yaml").unlink()                  # deletion is a change
    with pytest.raises(G.GoldenRuleViolation):
        G.assert_heldout_allowed(HELD)


def test_commit_aware_checks(repo):
    c1 = _run(repo, "rev-parse", "HEAD")
    _run(repo, "tag", G.RULES_TAG)
    _write(repo, "src/ecgmeta/stats/core.py", "X = 2\n")
    c2 = _commit(repo, "stats change")
    G.assert_heldout_allowed(HELD, commit=c1)
    with pytest.raises(G.GoldenRuleViolation, match="stats/core.py"):
        G.assert_heldout_allowed(HELD, commit=c2)
    with pytest.raises(G.GoldenRuleViolation):
        G.assert_heldout_allowed(HELD)                       # working tree = c2
    # a commit that does not descend from the tag (a session on an old commit)
    _run(repo, "checkout", "-q", "--orphan", "other")
    _write(repo, "x.txt", "x\n")
    c3 = _commit(repo, "unrelated")
    with pytest.raises(G.GoldenRuleViolation, match="does not descend"):
        G.assert_heldout_allowed(HELD, commit=c3)


def test_dated_refreeze_needs_a_section16_row(repo):
    _run(repo, "tag", G.RULES_TAG)
    _write(repo, "configs/a.yaml", "a: 2\n")
    _commit(repo, "config change")
    _run(repo, "tag", f"{G.RULES_TAG}-20261215")
    with pytest.raises(G.GoldenRuleViolation, match="§16"):
        G.assert_heldout_allowed(HELD)
    _run(repo, "tag", "-d", f"{G.RULES_TAG}-20261215")
    _write(repo, "RULES.md", FILES["RULES.md"] + "| 15/12 | a: 2 (rules-frozen-20261215) |\n")
    _commit(repo, "record deviation")
    _run(repo, "tag", f"{G.RULES_TAG}-20261215")
    assert G.active_freeze_tag(G.RULES_TAG) == f"{G.RULES_TAG}-20261215"
    G.assert_heldout_allowed(HELD)
    _write(repo, "RULES.md", "rewritten\n")
    with pytest.raises(G.GoldenRuleViolation, match="rules-frozen-20261215"):
        G.assert_heldout_allowed(HELD)


def test_judge_freeze(repo):
    with pytest.raises(G.GoldenRuleViolation, match="missing"):
        G.assert_judge_frozen()
    c0 = _run(repo, "rev-parse", "HEAD")
    _run(repo, "tag", G.JUDGE_TAG)
    G.assert_judge_frozen()
    _write(repo, "src/ecgmeta/judges/new_tool.py", "N = 1\n")
    c1 = _commit(repo, "new judge file")
    with pytest.raises(G.GoldenRuleViolation, match="new_tool.py"):  # additions count for the judge freeze
        G.assert_judge_frozen()
    G.assert_judge_frozen(commit=c0)
    with pytest.raises(G.GoldenRuleViolation):
        G.assert_judge_frozen(commit=c1)


def test_override_and_rules_section(repo, monkeypatch):
    monkeypatch.setenv("ECGMETA_UNSAFE_SKIP_GUARD", "1")
    G.assert_heldout_allowed(HELD)
    G.assert_judge_frozen()
    text = "## 15. A\nx\n## 16. Sai lệch\n| d | D-1 |\n## 17. B\ny\n"
    assert "D-1" in G.rules_section(text, 16) and "y" not in G.rules_section(text, 16)
    assert G.rules_section("## 16. Last\nz\n", 16) == "z\n" and G.rules_section("", 16) == ""


# ---------------------------------------------------------------- model families (ECGE-05, METR-07)
def test_llm_judge_families_include_transfer_metrics():
    fams = G.llm_judge_families(models())
    assert fams["transfer_metrics.green"] == "llama" and fams["transfer_metrics.crimson"] == "gemma"
    assert fams["judges.main"] == "qwen" and "transfer_metrics.ratescore" not in fams


def test_family_separation_needs_a_recorded_exception():
    m = models()
    rid = m["family_rule"]["exceptions"][0]["rules_id"]
    used = G.check_family_separation("main", m, rules_text=f"... {rid} chờ thầy ...")
    assert [e["judge"] for e in used] == ["transfer_metrics.green"]
    with pytest.raises(G.GoldenRuleViolation, match="not recorded in RULES.md"):
        G.check_family_separation("main", m, rules_text="no id here")
    assert G.check_family_separation("third_family", m, rules_text="") == []
    m2 = copy.deepcopy(m)
    m2["family_rule"]["exceptions"] = []
    with pytest.raises(G.GoldenRuleViolation, match="no family_rule.exceptions entry"):
        G.check_family_separation("main", m2, rules_text=rid)
    m2["rewriters"]["third_family"]["family"] = "gemma"   # would clash with CRIMSON and MedGemma
    with pytest.raises(G.GoldenRuleViolation, match="crimson"):
        G.check_family_separation("third_family", m2, rules_text="")
