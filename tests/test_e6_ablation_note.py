"""METR-12: the E6 ablation table says that hr errors belong to agent 3 (RULES.md mục 14, quyết định 7)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ecgmeta.experiments import e6
from ecgmeta.metrics.all_metrics import ABLATIONS


def _scores(dp_target: float, seed: int, n_per_cell: int = 40) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows, k = [], 0
    for et, es in (("avb_grade", "heldout"), ("hr", "dev")):
        for real in ("template", "bank", "llm"):
            for i in range(n_per_cell):
                rows.append({"triple_id": f"{et}-{real}-{i}", "ecg_id": k // 3, "split": "heldout", "error_type": et,
                             "error_split": es, "realization": real})
                k += 1
    d = pd.DataFrame(rows)
    d["s_pos"] = 1.0
    d["s_neg"] = np.where(rng.random(len(d)) < dp_target, 0.0, 2.0)
    return d


def test_row_notes_name_agent_3_for_hr():
    assert "agent 3" in e6.t5_note("ecgjudge_minus_a3") and "hr" in e6.t5_note("ecgjudge_minus_a3")
    assert "agent 2 chỉ so nhịp" in e6.t5_note("ecgjudge_minus_a2")
    assert e6.t5_note("ecgjudge") == "" and e6.t5_note("ecgjudge_minus_a5") == ""
    assert set(e6.ABLATION_ROW_NOTES) <= set(ABLATIONS)


def test_note_table_only_when_ablations_present():
    assert e6.ablation_note_table(["ecgjudge", "struct_rule"]).empty
    t = e6.ablation_note_table(["ecgjudge", "ecgjudge_minus_a3"])
    assert list(t["table"]) == ["E6_T5"] and "agent 3" in t["note"].iloc[0] and "agent 2 chỉ so nhịp" in t["note"].iloc[0]


def test_run_emits_the_ablation_note(sandbox, monkeypatch):
    data = {"ecgjudge": _scores(1.0, 0), "struct_rule": _scores(0.9, 1), "single_same_info": _scores(0.7, 2),
            "single_with_tool": _scores(0.6, 3), "single_same_budget": _scores(0.7, 4),
            "ecgjudge_minus_a2": _scores(0.95, 5), "ecgjudge_minus_a3": _scores(0.8, 6)}
    monkeypatch.setattr(e6, "_ev", lambda m: data[m] if m in data else (_ for _ in ()).throw(FileNotFoundError(m)))
    monkeypatch.setattr(e6, "load_scores", lambda *a, **k: pd.DataFrame())
    out = e6.run()
    t5 = out["E6_T5"].set_index("metric")
    assert "note" in t5.columns
    assert "agent 3" in t5.loc["ecgjudge_minus_a3", "note"]
    assert "agent 2 chỉ so nhịp" in t5.loc["ecgjudge_minus_a2", "note"]
    assert t5.loc["ecgjudge", "note"] == ""
    assert out["E6_ablation_note"]["note"].iloc[0] == e6.ABLATION_NOTE
    from ecgmeta.config import PATHS

    assert (PATHS.tables_dir / "E6_ablation_note.csv").exists()
