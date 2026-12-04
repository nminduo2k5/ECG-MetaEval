"""Sentence bank hygiene: cleaned PTB-XL reports, truncated reports, one-finding 12SL statements, strict manual
review that never loses hand decisions. No data needed."""
from __future__ import annotations

import pandas as pd

from ecgmeta.data import snomed_bridge as sb
from ecgmeta.data.ptbxl import clean_report, report_truncated
from ecgmeta.ecgerr import bank as B


def test_clean_report_drops_annotator_note():
    r = "sinus rhythm. normal ecg. Edit: NORM 100, rSIII(NORM 50)"
    assert clean_report(r) == "sinus rhythm. normal ecg."
    assert clean_report("Edit: IMI 80, CRBBB") == ""
    assert clean_report(float("nan")) == "" and clean_report(None) == ""
    assert clean_report("sinus rhythm. normal ecg.") == "sinus rhythm. normal ecg."


def test_truncated_report_is_the_255_character_cut():
    cut = ("x" * 250) + " or i"                      # 255 characters, no final full stop
    assert len(cut) == 255 and report_truncated(cut)
    assert not report_truncated(("x" * 254) + ".")   # fills the field but ends a sentence
    assert not report_truncated("sinus rhythm normal ecg")   # short report without a full stop is complete
    assert report_truncated(cut + " Edit: NORM 100")         # the note is removed before the check


def test_bank_sentence_has_nothing_checker_a_cannot_read():
    """Sentences found in the unfiltered pilot bank: checker A saw exactly one code, but the rest of the sentence
    carried content it cannot see. Each would have mislabelled a triple."""
    rejected = [
        "Patient may be at increased risk of developing complete heart block",   # was used as definite 3AVB
        "Sinus rhythm left venricular hypertrophy",                              # typo hides LVH -> 'SR'
        "Sinus rhythm pr interval slightly prolonged",                           # second finding
        "Sinusrhythmus lagetyp normal kammerhypertrophie lvh,moeglich path",     # German
        "These may reflect lvh but cant exclude old infarction",
        "Old inferior myocardial infarction, as before",                         # age + comparison
        "Anterolateral infarct, possibly acute",                                 # age changes meaning
        "Non-specific t wave changes in i, avl",                                 # lead list
        "Posssible left atrial enlargement",                                     # typo in the certainty cue
        "Anterior myocardial infarction of",                                     # broken split
        "Normal sinus rhythm",                    # implies 60-100 bpm (render_exclude); 'Sinus rhythm' is kept
    ]
    for s in rejected:
        assert B.sentence_entry(s) is None, s
    kept = {"Inferior infarct, age undetermined": ("IMI", "definite", False),       # 'age unknown' adds nothing
            "Inferior infarct of indeterminate age": ("IMI", "definite", False),
            "Possible left atrial enlargement": ("LAO/LAE", "possible", False),
            "Left bundle branch block": ("CLBBB", "definite", False),
            "Atrial premature beats": ("PAC", "definite", False),
            "Sinus rhythm": ("SR", "definite", False)}
    for s, (code, cert, neg) in kept.items():
        e = B.sentence_entry(s)
        assert e is not None and (e["code"], e["certainty"], e["negated"]) == (code, cert, neg), s


def _bridge() -> sb.Bridge:
    return sb.Bridge(
        text={"SBRAD": "Sinus bradycardia", "PSVC": "premature supraventricular complexes", "$SWITH": "with",
              "PO": "Possible", "LAE": "Left atrial enlargement"},
        loose={"SBRAD": {"SBRAD", "SR"}, "PSVC": {"SVARR"}, "LAE": {"LAO/LAE"}},
        label={"SBRAD": "SBRAD", "PSVC": sb.UNKNOWN, "$SWITH": sb.MODIFIER, "PO": sb.MODIFIER, "LAE": "LAO/LAE"},
        table=pd.DataFrame())


def test_12sl_statement_needs_exactly_one_finding():
    br = _bridge()
    assert B._entry_12sl("SBRAD;$SWITH;PSVC", br) is None          # second finding checker A cannot see
    e = B._entry_12sl("PO;LAE", br)
    assert e is not None and e["code"] == "LAO/LAE" and e["certainty"] == "possible" and not e["negated"]
    e = B._entry_12sl("SBRAD", br)
    assert e is not None and e["code"] == "SBRAD"
    br.loose["LAE"] = {"RAO/RAE"}                                      # SNOMED disagrees with checker A
    assert B._entry_12sl("LAE", br) is None


def test_manual_review_is_strict_and_survives_a_rebuild(sandbox):
    bank = pd.DataFrame({"sentence": ["Normal ecg", "Ecg within normal limits", "Sinus rhythm", "Sinus rhythm present"],
                         "code": ["NORM", "NORM", "SR", "SR"], "certainty": "definite", "negated": False,
                         "n": [9, 1, 5, 1], "sources": "ptbxl_human"})
    rev = B.export_review(bank, per_code=10)
    assert len(rev) == 4 and B.apply_review(bank).equals(bank)        # nothing reviewed yet: whole bank
    path = sandbox / "annotations" / "bank_review.csv"
    rev.loc[rev["sentence"] == "Normal ecg", "keep"] = "1"
    rev.loc[rev["sentence"] == "Sinus rhythm present", "keep"] = "0"
    rev.to_csv(path, index=False)
    assert B.apply_review(bank)["sentence"].tolist() == ["Normal ecg"]   # only approved; SR -> template
    again = B.export_review(bank, per_code=10)                         # re-running 06 keeps the decisions
    assert dict(zip(again["sentence"], again["keep"]))["Normal ecg"] == "1"
    assert dict(zip(again["sentence"], again["keep"]))["Sinus rhythm present"] == "0"
    assert list((sandbox / "annotations").glob("bank_review.*.bak.csv"))


def test_rerun_never_overwrites_an_output(sandbox):
    from ecgmeta.config import PATHS
    from ecgmeta.ecgerr import outputs

    outputs.save(pd.DataFrame({"x": [1]}), "all_generated_pilot.parquet")
    outputs.save(pd.DataFrame({"x": [2]}), "all_generated_pilot.parquet")      # e.g. pilot rerun after a fix
    assert pd.read_parquet(PATHS.ecgerr_dir / "all_generated_pilot.parquet")["x"].tolist() == [2]
    (old,) = (PATHS.ecgerr_dir / "archive").glob("*/all_generated_pilot.parquet")
    assert pd.read_parquet(old)["x"].tolist() == [1]
