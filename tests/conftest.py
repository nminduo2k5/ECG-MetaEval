"""Shared fixtures. Tests never touch the real data folders: `sandbox` redirects every output path
(ecgerr/, splits/, outputs/, annotations/, figures/, checkpoints/) to a temporary directory."""
from __future__ import annotations

import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

SANDBOX_KEYS = ["ecgerr_dir", "splits_dir", "outputs_dir", "raw_dir", "tables_dir", "figures_dir", "generation_dir",
                "annotations_dir", "checkpoints_dir", "runs_csv",
                # data folders point to empty paths: a test that reads real PTB-XL / PTB-XL+ / MIMIC fails loudly
                "ptbxl_dir", "ptbxl_plus_dir", "mimic_dir"]


def _clear_caches() -> None:
    from ecgmeta.data import snomed_bridge
    from ecgmeta.ecgerr.bank import load_bank_index
    from ecgmeta.experiments.common import _pairs_cached

    load_bank_index.cache_clear()
    _pairs_cached.cache_clear()
    snomed_bridge.build_bridge.cache_clear()
    snomed_bridge.statement_groups.cache_clear()


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    from ecgmeta.config import PATHS

    for k in SANDBOX_KEYS:
        monkeypatch.setitem(PATHS._cfg, k, str(tmp_path / PATHS._cfg[k]))
    _clear_caches()
    yield tmp_path
    _clear_caches()


# ---------------------------------------------------------------- synthetic structured records
PROFILES = [
    # (scp codes with likelihoods, measurement generator)
    ({"SR": 0, "NORM": 100}, "normal"),
    ({"SR": 0, "IMI": 100, "STD_": 50}, "normal"),
    ({"SR": 0, "AMI": 80, "INVT": 35}, "normal"),
    ({"AFIB": 0, "LVH": 100}, "afib"),
    ({"SR": 0, "CLBBB": 100}, "wide"),
    ({"SR": 0, "CRBBB": 100, "ASMI": 100}, "wide"),
    ({"SR": 0, "1AVB": 100}, "long_pr"),
    ({"SR": 0, "LVH": 100, "STE_": 100}, "normal"),
    ({"SBRAD": 0, "IMI": 100}, "brady"),
    ({"STACH": 0, "NDT": 100}, "tachy"),
    ({"SR": 0, "LAFB": 100, "PVC": 100}, "normal"),
    ({"SR": 0, "ISC_": 50, "QWAVE": 100}, "normal"),
]


def _meas(kind: str, rng: random.Random) -> dict[str, int]:
    m = {"HR": rng.randint(60, 99), "PR": rng.randint(130, 199), "QRS": rng.randint(76, 118),
         "QTc": rng.randint(395, 495), "AXIS": rng.randint(-28, 88)}
    if kind == "afib":
        m.pop("PR")
    elif kind == "wide":
        m["QRS"] = rng.randint(124, 160)
    elif kind == "long_pr":
        m["PR"] = rng.randint(206, 260)
    elif kind == "brady":
        m["HR"] = rng.randint(42, 58)
    elif kind == "tachy":
        m["HR"] = rng.randint(104, 130)
    return m


def make_records(n: int = 144, seed: int = 0) -> dict[int, dict]:
    """Synthetic records in the format of ecgerr/structured.jsonl (mục 5.1). Patients alternate dev / held-out."""
    rng = random.Random(seed)
    out = {}
    for i in range(n):
        codes, kind = PROFILES[i % len(PROFILES)]
        eid = 1000 + i
        pid = 500 + i // 2           # two ECGs per patient, same split
        split = "dev" if (i // 2) % 2 == 0 else "heldout"
        meas = _meas(kind, rng)
        out[eid] = {
            "ecg_id": eid, "patient_id": pid, "split": split, "age": 40 + i % 40, "sex": "M" if i % 3 else "F",
            "strat_fold": 9 + i % 2, "superclass": "NORM" if "NORM" in codes else "MI",
            "scp": [{"code": c, "likelihood": float(lk)} for c, lk in codes.items()],
            "meas": meas, "meas_valid": {f: f in meas for f in ("HR", "PR", "QRS", "QT", "QTc", "AXIS")},
            "report": "", "heart_axis": None,
        }
    return out


@pytest.fixture(scope="session")
def records() -> dict[int, dict]:
    return make_records()
