"""SNOMED bridge 12SL -> SCP: the rule on a small synthetic concept tree (no PTB-XL+ needed).
The cases mirror what the real mapping does (see data/snomed_bridge.py)."""
from __future__ import annotations

import pandas as pd

from ecgmeta.data import snomed_bridge as sb

# concept -> ancestors.  1 root, 2 ECG finding, 10 MI, 11 inferior MI, 12 lateral MI, 20 SV arrhythmia,
# 21 atrial premature complex, 30 "EKG: heart block" (generic), 31 non-specific IVCD, 32 2nd degree AVB,
# 33 bifascicular block
ANC = {1: set(), 2: {1}, 10: {2, 1}, 11: {10, 2, 1}, 12: {10, 2, 1}, 20: {2, 1}, 21: {20, 2, 1},
       30: {2, 1}, 31: {2, 1}, 32: {2, 1}, 33: {30, 2, 1}}
SCP = {"IMI": {11, 10}, "IPMI": {11, 10}, "ILMI": {11, 10, 12}, "PAC": {21}, "SVARR": {20},
       "IVCD": {30, 31}, "2AVB": {30, 32}}


def test_most_specific_wins_over_generic_ancestor():
    # 12SL "premature atrial complexes": SVARR is only reached through an ancestor
    assert sb.strict_label([21], SCP, ANC) == ("PAC", "ok")
    assert set(sb.candidates([21], SCP, ANC)) == {"PAC", "SVARR"}       # loose keeps both (bank filter)


def test_parsimony_then_tie_is_unknown():
    # ILMI needs a lateral concept the statement does not have; IMI and IPMI share identical concepts
    code, why = sb.strict_label([11, 10], SCP, ANC)
    assert code is None and why == "tie:IMI,IPMI"


def test_shared_generic_concept_is_a_tie_not_a_label():
    # bifascicular block reaches IVCD and 2AVB only through the generic "EKG: heart block"
    assert sb.strict_label([33], SCP, ANC) == (None, "tie:2AVB,IVCD")
    assert sb.strict_label([31], SCP, ANC) == ("IVCD", "ok")


def test_cooccurrence_is_a_veto_only():
    assert sb.strict_label([21], SCP, ANC, cooc={"PAC": 0.01}, min_cooccurrence=0.05) == (None, "low:PAC(0.01)")
    assert sb.strict_label([21], SCP, ANC, cooc={"PAC": 0.2, "SVARR": 0.9})[0] == "PAC"
    assert sb.strict_label([99], SCP, ANC) == (None, sb.NO_SCP)


def test_render_group():
    text = {"PO": "Possible", "LAE": "Left atrial enlargement", "IMI": "Inferior infarct", "AU": ", age undetermined",
            "ST&": "ST &", "LT": "T wave abnormality, consider lateral ischemia", "BIFB": "*** Bifascicular block ***",
            "2ST": "?"}
    assert sb.render_group("PO;LAE", text) == "Possible left atrial enlargement"
    assert sb.render_group("IMI;AU", text) == "Inferior infarct, age undetermined"
    assert sb.render_group("ST&;LT", text) == "ST & T wave abnormality, consider lateral ischemia"
    assert sb.render_group("BIFB", text) == "Bifascicular block"
    assert sb.render_group("LAE;2ST", text) is None and sb.render_group("XYZ", text) is None


def test_group_labels_skip_unknown_groups():
    br = sb.Bridge(text={}, loose={"LAE": {"LAO/LAE"}, "PO": set()},
                   label={"LAE": "LAO/LAE", "PO": sb.MODIFIER, "RAD": sb.NO_SCP, "QRSV": sb.UNKNOWN},
                   table=pd.DataFrame())
    assert br.group_labels("PO;LAE") == {"LAO/LAE"}
    assert br.group_labels("RAD") == set()
    assert br.group_labels("LAE;QRSV") is None and br.group_labels("NEVERSEEN") is None
    assert br.group_candidates("PO;LAE") == {"LAO/LAE"}
