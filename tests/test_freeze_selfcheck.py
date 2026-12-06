"""scripts/04_freeze_rules.py (ECGE-12 'Giá trị tạm' warning, CRIT-02 OSF bundle) and scripts/13_self_check.py
(DATA-17 clinician wording, ECGE-16 'guideline-derived severity prior')."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def _script(name: str, mod_name: str):
    sys.path.insert(0, str(REPO / "scripts"))
    try:
        spec = importlib.util.spec_from_file_location(mod_name, REPO / "scripts" / name)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(str(REPO / "scripts"))
    return mod


@pytest.fixture(scope="module")
def freeze():
    return _script("04_freeze_rules.py", "freeze_rules_04")


@pytest.fixture
def selfcheck():
    m = _script("13_self_check.py", "self_check_13")
    m.RESULTS.clear()
    return m


# ---------------------------------------------------------------- 04_freeze_rules
def test_provisional_marker_regex(freeze):
    assert freeze.PROVISIONAL.search("> **Giá trị tạm:** revision của mọi mô hình")
    assert freeze.PROVISIONAL.search("giá trị tạm: 25 ms")
    # the sentence that defines the marker (RULES.md line 7) is not itself a provisional value
    assert not freeze.PROVISIONAL.search("Chỗ nào còn ghi **giá trị tạm** là phần chưa có trong đề cương")


def test_provisional_lines_are_warned(freeze, monkeypatch, tmp_path):
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "thresholds.yaml").write_text("QTc: 25  # giá trị tạm: suy ra từ QT\n", encoding="utf-8")
    (tmp_path / "configs" / "models.yaml").write_text("judges: {}\n", encoding="utf-8")
    (tmp_path / "RULES.md").write_text("đã duyệt ngày 03/12/2026\n> **Giá trị tạm:** QTc ±25 ms\n", encoding="utf-8")
    monkeypatch.setattr(freeze, "ROOT", tmp_path)
    monkeypatch.setattr("ecgmeta.judges.rubrics.check_originals", lambda: [])
    monkeypatch.setattr("ecgmeta.metrics.transfer.check_crimson_vendor", lambda: [])
    block, warn = freeze.checks()
    w = [x for x in warn if "Giá trị tạm" in x]
    assert len(w) == 1 and "RULES.md:2" in w[0] and "configs/thresholds.yaml:1" in w[0]
    assert not [b for b in block if "Giá trị tạm" in b]          # a warning, not a block


def test_bundle_contains_analysis_code(freeze):
    files = {p.relative_to(REPO).as_posix() for p in freeze.bundle_files()}
    assert "RULES.md" in files
    for need in ("src/ecgmeta/stats/core.py", "src/ecgmeta/stats/mixed.py", "src/ecgmeta/experiments/e2.py",
                 "src/ecgmeta/experiments/results.py", "src/ecgmeta/judges/aggregate.py",
                 "src/ecgmeta/ecgerr/consistency.py", "src/ecgmeta/ecgerr/levels.py",
                 "configs/thresholds.yaml", "prompts/single_judge/same_info.txt"):
        assert need in files, need
    assert not [f for f in files if "__pycache__" in f or f.endswith(".pyc")]


def test_bundle_files_on_a_tree(freeze, tmp_path):
    for rel in ("RULES.md", "configs/a.yaml", "src/ecgmeta/stats/core.py", "src/ecgmeta/stats/__pycache__/core.pyc",
                "src/ecgmeta/experiments/e1.py", "src/ecgmeta/judges/aggregate.py", "src/ecgmeta/judges/client.py"):
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("x", encoding="utf-8")
    got = sorted(p.relative_to(tmp_path).as_posix() for p in freeze.bundle_files(tmp_path))
    assert got == ["RULES.md", "configs/a.yaml", "src/ecgmeta/experiments/e1.py", "src/ecgmeta/judges/aggregate.py",
                   "src/ecgmeta/stats/core.py"]


# ---------------------------------------------------------------- 13_self_check
def _doc(tmp_path, name, text):
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return p


def test_wording_flags_clinician_claims(selfcheck, tmp_path):
    bad = _doc(tmp_path, "README.md", "ECGErr is a physician-reviewed benchmark.\nCác bộ ba do bác sĩ kiểm tra.\n")
    ok = _doc(tmp_path, "RESULTS.md",
              "SCP codes assigned by cardiologists in PTB-XL (cardiologist-labelled).\n"
              "Nếu mời được, một bác sĩ tim mạch phân xử các bất đồng.\n"
              "Một sinh viên y kiểm tra 200 C−.\n")
    selfcheck.check_wording([bad, ok])
    st = {i: (s, d) for i, s, d in selfcheck.RESULTS}
    claim = [k for k in st if k.startswith("Không ghi bác sĩ")][0]
    assert st[claim][0] == "CẦN XEM" and st[claim][1] == "README.md:1, README.md:2"
    assert st['Không có cụm "cardiologist-validated"'][0] == "ĐẠT"
    selfcheck.RESULTS.clear()
    selfcheck.check_wording([ok, _doc(tmp_path, "x.md", "A cardiologist-validated set.\n")])
    st = {i: s for i, s, _ in selfcheck.RESULTS}
    assert st['Không có cụm "cardiologist-validated"'] == "KHÔNG ĐẠT"
    assert st[claim] == "CẦN XEM"                                 # the broader pattern sees it too
    selfcheck.RESULTS.clear()
    selfcheck.check_wording([ok])
    assert {i: s for i, s, _ in selfcheck.RESULTS}[claim] == "ĐẠT"


def test_severity_prior_wording(selfcheck, tmp_path):
    named = _doc(tmp_path, "README.md", "Severity follows a guideline-derived severity prior (AHA/ACCF/HRS).\n")
    rules = _doc(tmp_path, "RULES.md", "Rubric gọi là guideline-derived severity prior, không gọi là đánh giá của bác sĩ.\n")
    selfcheck.check_severity_prior([named, rules])
    assert selfcheck.RESULTS[-1][1] == "ĐẠT"
    selfcheck.check_severity_prior([rules])                       # RULES.md alone does not count
    assert selfcheck.RESULTS[-1][1] == "KHÔNG ĐẠT"
    wrong = _doc(tmp_path, "RESULTS.md", "Severity levels were assigned by cardiologists.\n")
    selfcheck.check_severity_prior([named, wrong])
    assert selfcheck.RESULTS[-1][1] == "KHÔNG ĐẠT" and "RESULTS.md:1" in selfcheck.RESULTS[-1][2]
