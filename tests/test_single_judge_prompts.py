"""METR-01: the single-judge prompts carry the ECGJudge agents' instructions word for word."""
from __future__ import annotations

import re

import pytest

from ecgmeta.config import PATHS
from ecgmeta.judges import prompts as P

ROLE = re.compile(r"^You are agent \d+ \(.+?\) of an ECG report evaluation system\.\s*$")


def _instruction_lines(agent: str) -> list[str]:
    """Independent of the builder: every line of the agent prompt above 'Return only JSON', minus the role line
    and the shared SCP-ECG list."""
    lines = P.load(f"ecgjudge/{agent}.txt").splitlines()
    stop = next(i for i, l in enumerate(lines) if l.startswith("Return only JSON"))
    return [l for l in lines[:stop] if l.strip() and not ROLE.match(l) and l.strip() not in ("SCP-ECG codes:", "$SCP_LIST")]


@pytest.mark.parametrize("kind", P.SINGLE_JUDGE_BUILT)
def test_committed_file_matches_builder(kind):
    on_disk = (PATHS.prompts_dir / "single_judge" / f"{kind}.txt").read_text(encoding="utf-8")
    assert on_disk == P.build_single_judge(kind), \
        f"prompts/single_judge/{kind}.txt is stale: run PYTHONPATH=src python -m ecgmeta.judges.prompts"


def test_same_info_has_every_agent_instruction_line():
    sent = P.load("single_judge/same_info.txt").splitlines()
    for agent in P.AGENT_FILES:
        missing = [l for l in _instruction_lines(agent) if l not in sent]
        assert not missing, (agent, missing)


def test_with_tool_final_has_agents_1_2_4_5_6_but_not_3():
    sent = P.load("single_judge/with_tool_final.txt").splitlines()
    others = {l for a in P.AGENT_FILES if a != "a3_measure" for l in _instruction_lines(a)}
    for agent in P.AGENT_FILES:
        lines = _instruction_lines(agent)
        if agent == "a3_measure":
            only_a3 = [l for l in lines if l not in others]
            assert only_a3 and not [l for l in only_a3 if l in sent]
        else:
            assert not [l for l in lines if l not in sent], agent
    assert "$TOOL_RESULT" in "\n".join(sent)
    assert sent[0].startswith("Step 2 of 2")     # test_llm_offline tells the two with_tool steps apart this way


def test_framing_is_dropped_and_placeholders_filled():
    for kind in P.SINGLE_JUDGE_BUILT:
        txt = P.fill(f"single_judge/{kind}.txt", REFERENCE="R0", CANDIDATE="C0", TOOL_RESULT="T0")
        assert "You are agent" not in txt
        assert "$REFERENCE_FINDINGS" not in txt and "$CANDIDATE_FINDINGS" not in txt
        assert not re.findall(r"\$[A-Z_]+", txt), kind
        assert txt.count("Return only JSON") == 1 and txt.count("SCP-ECG codes:") == 1
        assert txt.rstrip().endswith("C0")


def test_same_info_states_the_program_comparison_rule():
    txt = P.fill("single_judge/same_info.txt", REFERENCE="R", CANDIDATE="C")
    # same rule as ecgerr.levels.classify_change: crossing a threshold is L2 even within tolerance
    assert "even within tolerance" in txt and '"level": "L2"' in txt and '"level": "L1"' in txt
    assert P.tolerances_text() in txt and P.thresholds_text() in txt


def test_agent_without_role_line_is_rejected(monkeypatch):
    real = P.load

    def fake(rel):
        return "Just do it.\nReturn only JSON: {}\n" if rel == "ecgjudge/a2_rhythm.txt" else real(rel)

    monkeypatch.setattr(P, "load", fake)
    with pytest.raises(ValueError):
        P.agent_instructions("a2_rhythm")
