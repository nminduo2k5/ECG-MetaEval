"""E7/E9 never contain ECGs the report generators saw in training (RULES.md decision 24)."""
from __future__ import annotations

import copy

import pandas as pd

from ecgmeta import splits


SHARED = {2: 1004, 35: 1007}  # ECG 2 (pool) and 35 (outside) belong to the patients of seen ECGs 4 and 7


def _frames():
    ids = list(range(1, 61))
    pats = [SHARED.get(i, 1000 + i) for i in ids]
    db = pd.DataFrame({"patient_id": pats, "strat_fold": [10 if i <= 50 else 9 for i in ids],
                       "scp_codes": [{"NORM": 100.0} if i % 2 else {"IMI": 100.0} for i in ids]}, index=ids)
    base = pd.DataFrame({"ecg_id": ids[:30], "patient_id": pats[:30],
                         "superclass": ["NORM" if i % 2 else "MI" for i in ids[:30]],
                         "strat_fold": [10] * 30})
    return db, base.iloc[:15].copy(), base.iloc[15:].copy()


def test_e7_e9_skip_seen_ecgs(sandbox, monkeypatch):
    cfg = copy.deepcopy(splits.experiments())
    cfg["e7"]["n_ecg"], cfg["e9"]["n_ecg"] = 25, 6
    monkeypatch.setattr(splits, "experiments", lambda: cfg)
    seen = set(range(1, 61, 3))  # 1, 4, 7, ... in the pool and outside it
    monkeypatch.setattr(splits, "seen_by_generators", lambda: seen)
    statements = pd.DataFrame({"diagnostic_class": ["NORM", "MI"]}, index=["NORM", "IMI"])
    monkeypatch.setattr("ecgmeta.data.ptbxl.main_superclass", lambda d, st=None: "NORM" if "NORM" in d else "MI")
    db, dev, ho = _frames()
    out = splits.make_e7_e9(db, statements, dev, ho)
    e7 = set(out["e7"]["ecg_id"])
    assert len(e7) == 25 and not e7 & seen and set(out["e9"]["ecg_id"]) <= e7
    assert not e7 & set(SHARED)  # another ECG of a seen patient is out too
    assert set(out["e7_swap"]["swap_ecg_id"]) == e7  # the other-patient pairing stays inside E7
    assert {r for r in e7 if r > 30} and all(db.loc[r, "strat_fold"] == 10 for r in e7)  # topped up from fold 10
