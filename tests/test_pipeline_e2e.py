"""End-to-end on synthetic records (no PTB-XL needed): ECGErr (template + bank + LLM with fake rewrites)
-> checker A -> controls / multi / L0 -> pair index -> guard -> metrics -> E1-E4 -> RESULTS.md -> figures."""
from __future__ import annotations

import pandas as pd
import pytest

from ecgmeta.config import PATHS, error_split
from ecgmeta.io_utils import timestamped, write_jsonl

METRICS = ["bleu4", "rougeL", "struct_rule_A_TESTONLY"]


def _bank_from_lexicon() -> pd.DataFrame:
    from ecgmeta.ecgerr.bank import sentence_entry
    from ecgmeta.ecgerr.lexicon import get_lexicon

    lex = get_lexicon()
    rows = []
    for code in lex.codes:
        for ph in lex.full_phrases(code)[:3]:
            for sent in (ph[:1].upper() + ph[1:], f"Possible {ph}", f"No {ph}"):
                e = sentence_entry(sent)
                if e and e["code"] == code:
                    rows.append({**e, "n": 1, "sources": "test"})
    return pd.DataFrame(rows).drop_duplicates("sentence")


def _write_splits(records: dict) -> None:
    PATHS.splits_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([{"ecg_id": r["ecg_id"], "patient_id": r["patient_id"], "superclass": r["superclass"],
                        "strat_fold": r["strat_fold"], "split": r["split"]} for r in records.values()])
    for sp in ("dev", "heldout"):
        df[df["split"] == sp].drop(columns="split").to_csv(PATHS.splits_dir / f"{sp}.csv", index=False)


def _fake_rewrites(pending: pd.DataFrame) -> None:
    from ecgmeta.ecgerr.rewrite import prompt_hash, src_hash

    ph = prompt_hash()
    rows = []
    for r in pending.itertuples(index=False):
        for which, src in (("Cpos", r.Cpos_src), ("Cneg", r.Cneg_src)):
            rows.append({"triple_id": r.triple_id, "which": which, "src_hash": src_hash(src), "prompt_hash": ph, "model": "fake",
                         "role": r.rewrite_role, "output": src.replace(". ", ".  "), "ok": True})
    write_jsonl(timestamped(PATHS.ecgerr_dir / "rewrites"), rows)
    # a stale rewrite for the same triple_id but another source text must be ignored
    r0 = pending.iloc[0]
    write_jsonl(timestamped(PATHS.ecgerr_dir / "rewrites"),
                [{"triple_id": r0["triple_id"], "which": "Cpos", "src_hash": "stale", "model": "fake", "role": "main",
                  "prompt_hash": ph, "output": "Atrial flutter.", "ok": True},
                 # the right source text, but written with an earlier rewrite prompt: ignored too
                 {"triple_id": r0["triple_id"], "which": "Cpos", "src_hash": src_hash(r0["Cpos_src"]),
                  "prompt_hash": "oldprmpt", "model": "fake", "role": "main", "output": "Atrial flutter.", "ok": True}])


@pytest.fixture
def built(sandbox, records):
    from ecgmeta.ecgerr import bank as BK
    from ecgmeta.ecgerr import build as B
    from ecgmeta.metrics.pairs import build_pair_index
    from ecgmeta.splits import make_dev_tuning_set, make_eval_set

    _write_splits(records)
    BK.save_bank(_bank_from_lexicon())
    BK.load_bank_index.cache_clear()
    out = B.run_generation(records, per_type=14, realizations=["template", "bank", "llm"])
    assert len(out["pending"]) > 0
    _fake_rewrites(out["pending"])
    fin = B.finalize("")
    t = fin["kept"]
    make_eval_set(t)
    make_dev_tuning_set(t)
    pairs = build_pair_index()
    return {"gen": out, "fin": fin, "pairs": pairs}


def test_ecgerr_invariants(built):
    fin, pairs = built["fin"], built["pairs"]
    t = fin["kept"]
    ret = fin["retention"]
    # retention >= 80% in every error type x realization cell (mục 5.7)
    low = ret[ret["retention"] < 0.8]
    assert low.empty, low.to_string()
    assert set(t["realization"]) == {"template", "bank", "llm"}
    assert (t["R"] != t["Cpos"]).all() and (t["Cpos"] != t["Cneg"]).all()
    assert (t["error_split"] == t["error_type"].map(error_split)).all()
    assert not (set(t.loc[t["split"] == "dev", "patient_id"]) & set(t.loc[t["split"] == "heldout", "patient_id"]))
    llm = t[t["realization"] == "llm"]
    assert len(llm) and not llm["Cpos"].str.contains("Atrial flutter.$").any()   # stale rewrite ignored
    assert len(fin["controls"]) and fin["controls"]["kept"].mean() > 0.8
    assert fin["multi"]["chain_kept"].any()
    e = pairs[(pairs["dataset"] == "ecgerr") & (pairs["which"] == "Cpos")]
    assert (e["cand"] != e["ref"]).all()
    assert {"ecgerr", "controls", "l0", "multi"} <= set(pairs["dataset"])


def test_guard_blocks_heldout_without_tag(built, monkeypatch):
    from ecgmeta.guard import GoldenRuleViolation, tag_exists
    from ecgmeta.metrics.runner import run_metric

    monkeypatch.delenv("ECGMETA_UNSAFE_SKIP_GUARD", raising=False)
    if tag_exists("rules-frozen"):
        pytest.skip("the real repo is already frozen")
    with pytest.raises(GoldenRuleViolation):
        run_metric("bleu4", datasets=["ecgerr"])
    # dev-only scoring is always allowed
    p = built["pairs"]
    assert run_metric("bleu4", pairs=p[p["split"] == "dev"].head(50)) is not None


def test_metrics_and_experiments(built, monkeypatch, tmp_path):
    from ecgmeta.experiments import e1, e2, e3, e4, results
    from ecgmeta.experiments.common import _pairs_cached
    from ecgmeta.metrics.runner import load_scores, run_metric

    monkeypatch.setenv("ECGMETA_UNSAFE_SKIP_GUARD", "1")
    for name, kw in (("bleu4", {}), ("rougeL", {}), ("struct_rule", {"extractor": "A"})):
        assert run_metric(name, **kw) is not None
        assert run_metric(name, **kw) is None                       # resumable: nothing left to do
    s = load_scores("struct_rule_A_TESTONLY")
    assert s["score"].notna().all() and len(s) == built["pairs"]["pair_key"].nunique()
    _pairs_cached.cache_clear()

    e1.run()
    o2 = e2.run(METRICS)
    ov = o2["E2_overall"].set_index("metric")
    sr = ov.loc["struct_rule_A_TESTONLY"]
    assert sr["dp"] > 0.95                                         # ceiling on template-like data
    assert sr["far"] <= 0.1
    cells = o2["E2_cells"]
    assert {"p_dp_gt_0.5", "p_holm_family1"} <= set(cells.columns)
    o3 = e3.run(METRICS)
    tau = o3["E3_tau"].set_index("metric")
    assert tau.loc["struct_rule_A_TESTONLY", "tau_b"] > 0
    o4 = e4.run(METRICS)
    # chênh lệch ngưỡng = D_p(L2) - D_p(L1) on matched pairs. Struct-Rule detects both levels here, so 0.
    gap = o4["ecgerr_gap"].set_index(["metric", "field"])
    g = gap.loc[("struct_rule_A_TESTONLY", "all")]
    assert g["n_pairs"] > 0 and g["gap"] == pytest.approx(0.0, abs=1e-9)
    bd = o4["ecgerr_by_delta"]
    sr = bd[(bd["metric"] == "struct_rule_A_TESTONLY") & bd["level"].isin(["L1", "L2"])]
    assert len(sr) and (sr["detection"] * sr["n"]).sum() / sr["n"].sum() > 0.95
    l0 = o4["ecgerr_l0"].set_index("metric")
    assert l0.loc["struct_rule_A_TESTONLY", "l0_penalty_strict"] == 0.0   # within tolerance: never penalised
    assert l0.loc["bleu4", "l0_penalty_strict"] > 0.5                       # any changed number costs BLEU
    for name in ("E1_T2", "E2_overall_heldout", "E2_cells_heldout", "E3_tau_heldout", "E4_ecgerr_gap"):
        assert (PATHS.tables_dir / f"{name}.csv").exists(), name

    monkeypatch.setattr(results, "REPO_ROOT", tmp_path)
    txt = results.write()
    assert "H1" in txt and (tmp_path / "RESULTS.md").exists()

    from ecgmeta.figures.make_figures import make_all

    assert make_all() == {}
    # F1 is drawn by hand; F5/F6 need E5-E7 tables (GPU runs); S1/S3/S4 are supplementary
    for f in ("F2", "F3", "F4", "S1", "S3", "S4"):
        assert list(PATHS.figures_dir.glob(f"{f}_*.png")), f
