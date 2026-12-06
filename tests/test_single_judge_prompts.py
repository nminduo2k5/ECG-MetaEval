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


def test_each_agent_block_is_copied_whole_and_in_order():
    """Stronger than line membership: each agent's instruction block (blank lines included) appears as one
    contiguous piece, under its own 'Part N' heading, in agent order."""
    for kind, agents in (("same_info", P.AGENT_FILES),
                         ("with_tool_final", [a for a in P.AGENT_FILES if a != "a3_measure"])):
        txt = P.load(f"single_judge/{kind}.txt")
        pos = []
        for agent in agents:
            num, name, body = P.agent_instructions(agent)
            block = f"Part {num}. Instructions of agent {num} ({name}):\n" + "\n".join(body) + "\n"
            assert txt.count(block) == 1, (kind, agent)
            pos.append(txt.index(block))
        assert pos == sorted(pos), kind


def test_with_tool_measure_keeps_agent_3_normalisation_rules():
    """Step 1 of single_with_tool does agent 3's job; it must carry the same normalisation rules."""
    txt = " ".join(P.load("single_judge/with_tool_measure.txt").split())
    for rule in ("0.096 s -> 96", "Use null when a field is not reported",
                 "If a field is reported twice with different values, use the first", '"PQ" -> PR',
                 '"corrected QT" -> QTc', '"QRS duration/width" -> QRS', '"electrical axis" -> AXIS',
                 "AXIS in degrees with sign"):
        assert rule in txt, rule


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


def test_tolerance_text_uses_each_field_tolerance(monkeypatch):
    from ecgmeta import config

    th = {**config.thresholds(), "tolerances": {"PR": 10, "QRS": 10, "QT": 30, "QTc": 25, "HR": 5, "AXIS": 15}}
    monkeypatch.setattr(P, "thresholds", lambda: th)
    txt = P.tolerances_text()
    assert "QT ±30 ms" in txt and "QTc ±25 ms" in txt


def test_agent_without_role_line_is_rejected(monkeypatch):
    real = P.load

    def fake(rel):
        return "Just do it.\nReturn only JSON: {}\n" if rel == "ecgjudge/a2_rhythm.txt" else real(rel)

    monkeypatch.setattr(P, "load", fake)
    with pytest.raises(ValueError):
        P.agent_instructions("a2_rhythm")
