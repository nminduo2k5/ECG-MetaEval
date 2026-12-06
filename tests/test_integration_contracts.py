"""Cross-lane contracts checked on the real configs, offline (integration of packages A1-A3 and the GPU lane):
backbone score naming (E5 / E9 readers vs the runner), the E5 MedGemma subset key, guard frozen paths vs the OSF
bundle, the model-family exception recorded in RULES.md, hidden configurations in load_scores, and the
reconstruction labels checked by 13_self_check."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd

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


def test_rubric_variant_is_what_e5_and_e9_read():
    from ecgmeta.experiments.common import default_variant
    from ecgmeta.metrics.base import get_metric

    run_metric = _script("11_run_metric.py", "run_metric_11_contract")
    from ecgmeta.metrics.all_metrics import LLM_JUDGE_RUBRICS_E5

    assert run_metric.GROUPS["rubrics"] == LLM_JUDGE_RUBRICS_E5
    for rb in LLM_JUDGE_RUBRICS_E5:
        m = get_metric(rb, backbone="q30b_4bit", run=0)
        # runner writes outputs/raw/<rubric>/<variant>; e9 reads metric_scores('<rubric>@<bb>/run0')
        assert m.variant == "q30b_4bit/run0" == default_variant(rb, "q30b_4bit", 0)


def test_e5_medgemma_subset_key_shared():
    from ecgmeta.config import load_yaml, models

    e5 = load_yaml("experiments")["e5"]
    assert str(e5["medgemma_subset"]).endswith(".csv")
    assert e5["medgemma_backbone"] in models()["e5_backbones"]
    queue = (REPO / "scripts" / "gpu_queue_B.sh").read_text(encoding="utf-8")
    assert "c['e5']['medgemma_backbone']" in queue and "--subset e9" in queue


def test_guard_frozen_paths_are_in_the_osf_bundle():
    from ecgmeta import guard

    freeze = _script("04_freeze_rules.py", "freeze_rules_04_contract")
    bundled = ["RULES.md", *freeze.BUNDLE_DIRS, *freeze.BUNDLE_CODE]
    for p in guard.RULES_FROZEN_PATHS:
        assert any(p == b or p.startswith(b.rstrip("/") + "/") for b in bundled), p


def test_family_exception_recorded_in_rules():
    from ecgmeta.guard import check_family_separation

    used = check_family_separation("main")  # raises when the exception id is not in RULES.md
    assert [e["rules_id"] for e in used] == ["FAM-EXC-GREEN"]
    assert check_family_separation("third_family") == []


def test_load_scores_warns_about_hidden_configs(tmp_path, monkeypatch, capsys):
    from ecgmeta.metrics import runner

    class P:
        raw_dir = tmp_path

    monkeypatch.setattr(runner, "PATHS", P())
    d = tmp_path / "ce_f1" / "q30b_4bit" / "run0"
    d.mkdir(parents=True)
    rows = [{"pair_key": "a", "score": 0.1, "config_hash": "old"},
            {"pair_key": "b", "score": 0.2, "config_hash": "old"},
            {"pair_key": "c", "score": 0.3, "config_hash": "new"}]
    (d / "x.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    df = runner.load_scores("ce_f1", "q30b_4bit/run0")
    assert list(df["pair_key"]) == ["c"]
    assert "2 rows of other configurations are hidden" in capsys.readouterr().err
    runner.load_scores("ce_f1", "q30b_4bit/run0")             # once per directory
    assert capsys.readouterr().err == ""
    assert len(runner.load_scores("ce_f1", "q30b_4bit/run0", config_hash=None)) == 3


def test_self_check_reconstruction_labels():
    sc = _script("13_self_check.py", "self_check_13_contract")
    t = pd.DataFrame({"metric": ["bleu4", "ce_f1 (bản tái tạo với backbone mở)", "report_score",
                                 "f1_ecgbert (bản tái tạo)", "green"],
                      "rubric": ["ce_f1@q30b_4bit/run0 (bản tái tạo với backbone mở)", "gem_grounded@main/run0",
                                 None, None, None]})
    assert sc.unlabelled_reconstructions(t) == ["report_score", "gem_grounded@main/run0"]


def test_rules_open_questions_block_the_tag():
    """The marker still blocks the tag; since 06/12/2026 (thầy duyệt toàn bộ) RULES.md has none left."""
    freeze = _script("04_freeze_rules.py", "freeze_rules_04_block")
    for marker in ("**Câu hỏi, chờ thầy:** x?", "cần thầy chốt", "Thầy cần chốt ba ô này"):
        assert freeze.PENDING_ADVISOR.search(marker), marker
    rules = (REPO / "RULES.md").read_text(encoding="utf-8")
    assert not freeze.PENDING_ADVISOR.search(rules)
    assert "Ngày 06/12/2026 thầy duyệt toàn bộ các mục còn mở (danh sách ở mục 14)" in rules


def test_freeze_warns_on_derived_splits(monkeypatch, tmp_path):
    """eval5000, dev_tuning and the MedGemma subset are drawn after the tag (decision 06/12/2026): missing -> warning,
    while the base splits still block."""
    freeze = _script("04_freeze_rules.py", "freeze_rules_04_splits")

    from ecgmeta.config import PATHS

    class P:
        splits_dir = tmp_path / "splits"
        prompts_dir = PATHS.prompts_dir

    P.splits_dir.mkdir()
    for f in ["dev.csv", "heldout.csv", "e7.csv", "e7_swap.csv", "eval5000.csv"]:
        (P.splits_dir / f).write_text("x\n", encoding="utf-8")
    monkeypatch.setattr(freeze, "PATHS", P())
    monkeypatch.setattr("ecgmeta.judges.rubrics.check_originals", lambda: [])
    monkeypatch.setattr("ecgmeta.metrics.transfer.check_crimson_vendor", lambda: [])
    block, warn = freeze.checks()
    assert [b for b in block if b.startswith("thiếu splits/")] == ["thiếu splits/e9.csv (scripts/03_make_splits.py)"]
    derived = [w for w in warn if w.startswith("chưa có splits/")]
    assert len(derived) == 2 and "dev_tuning.csv" in derived[0] and "e5_medgemma.csv" in derived[1]


def test_derived_split_is_never_overwritten(monkeypatch, tmp_path):
    import pytest

    from ecgmeta import splits as S

    class P:
        splits_dir = tmp_path

    monkeypatch.setattr(S, "PATHS", P())
    a = pd.DataFrame({"triple_id": ["t1", "t2"], "ecg_id": [1, 2]})
    S._save_derived(a, "eval5000.csv")
    S._save_derived(a.iloc[::-1], "eval5000.csv")          # same draw, other order: accepted, file unchanged
    with pytest.raises(RuntimeError):
        S._save_derived(pd.DataFrame({"triple_id": ["t1", "t3"], "ecg_id": [1, 3]}), "eval5000.csv")
    assert set(pd.read_csv(tmp_path / "eval5000.csv")["triple_id"]) == {"t1", "t2"}


def test_analyze_precision_step_is_dev_only(monkeypatch, capsys):
    analyze = _script("12_analyze.py", "analyze_12_contract")
    assert "e6-precision" in analyze.DEV_STEPS and "e6-precision" not in analyze.STEPS   # never part of "all"
    from ecgmeta.experiments import e6

    monkeypatch.setattr(e6, "precision_check",
                        lambda: pd.DataFrame([{"halfwidth_projected": 0.03, "enlarge": True, "eval_n_needed": 11250}]))
    out = analyze.run_precision()
    assert bool(out.iloc[0]["enlarge"]) and "11250" in capsys.readouterr().out


def test_f2_plots_template_and_marks_second_check_disagreement(monkeypatch):
    """The dagger compares the template cell with its second check: the real bank part (rhythm_sub, bbb_swap), or
    the LLM part where the bank part is template text at the error site (qtc; quyết định 24)."""
    from ecgmeta.figures import make_figures as F

    rows = []
    low = {  # error_type -> lo_le_0.5 per realization
        "rhythm_sub": {"template": False, "bank": True, "llm": False, "all": False},   # bank disagrees -> †
        "bbb_swap": {"template": False, "bank": False, "llm": True, "all": False},     # bank agrees (llm ignored)
        "qtc": {"template": False, "bank": False, "llm": True, "all": False},          # llm disagrees -> † (bank ignored)
    }
    for et, per in low.items():
        for real, lo in per.items():
            rows.append({"metric": "bleu4", "error_type": et, "realization": real,
                         "dp": {"template": 0.9, "bank": 0.6, "llm": 0.55, "all": 0.7}[real], "lo_le_0.5": lo})
    monkeypatch.setattr(F, "_read", lambda name: pd.DataFrame(rows))
    got = {}

    def save(fig, name):
        ax = fig.axes[0]
        got["title"] = ax.get_title(loc="left")
        got["texts"] = sorted(x.get_text() for x in ax.texts)
        got["yticks"] = [t.get_text() for t in ax.get_yticklabels()]

    monkeypatch.setattr(F, "_save", save)
    F.f2_heatmap()
    assert "phần template" in got["title"] and "†" in got["title"] and "phần LLM" in got["title"]
    assert got["texts"] == ["0.90", "0.90†", "0.90†"]
    assert "qtc *" in got["yticks"] and "rhythm_sub" in got["yticks"] and "bbb_swap" in got["yticks"]


def test_f2_second_check_reads_e2_detection_column():
    from ecgmeta.figures import make_figures as F

    cells = pd.DataFrame({"metric": ["bleu4"] * 3, "metric_id": ["bleu4"] * 3, "error_type": ["qtc"] * 3,
                          "realization": ["template", "bank", "llm"], "lo_le_0.5": [False, False, True]})
    det = pd.DataFrame({"metric_id": ["bleu4"], "error_type": ["qtc"], "second_check": ["llm"]})
    assert list(F.second_check_cells(cells, det)["realization"]) == ["llm"]
    assert list(F.second_check_cells(cells, None)["realization"]) == ["llm"]       # same rule from taxonomy.yaml
