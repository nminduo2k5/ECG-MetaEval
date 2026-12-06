"""Step 2 (mục 5.2): structure-level error injection. One function per error type.

Each function takes a struct and an RNG and returns a list of (s_neg, detail) variants; an empty
list means the ECG does not satisfy the precondition. Consistency rules are applied after each
diagnostic change; the deliberate 'contradiction' type applies them to every field except the one it keeps.
Measurement types are
generated across ECGs in levels.py (matched L1/L2 pairs)."""
from __future__ import annotations

import random
from typing import Callable

from ..config import taxonomy
from . import struct as S
from .consistency import apply_on_add, cannot_add, contradictions

Variant = tuple[dict, dict]


def _sev(error_type: str) -> str:
    return taxonomy()["error_types"][error_type]["severity"]


def _detail(error_type: str, **kw) -> dict:
    d = {"error_type": error_type, "severity": _sev(error_type), "level": None}
    d.update(kw)
    return d


def _tx() -> dict:
    return taxonomy()["transforms"]


def _swap(s: dict, old: str, new: str, error_type: str, location: str) -> Variant | None:
    if not S.has(s, old) or S.has(s, new):
        return None
    sn = S.clone(s)
    S.replace_code(sn, old, new)
    adj = apply_on_add(sn, new)
    return sn, _detail(error_type, location=location, old=old, new=new, adjustments=adj, codes_touched=[old, new])


def rhythm_sub(s: dict, rng: random.Random) -> list[Variant]:
    out = [_swap(s, a, b, "rhythm_sub", "rhythm") for a, b in _tx()["rhythm_sub"]["pairs"]]
    return [v for v in out if v]


def bbb_swap(s: dict, rng: random.Random) -> list[Variant]:
    out = [_swap(s, a, b, "bbb_swap", "conduction") for a, b in _tx()["bbb_swap"]["pairs"]]
    return [v for v in out if v]


def avb_grade(s: dict, rng: random.Random) -> list[Variant]:
    out = [_swap(s, a, b, "avb_grade", "conduction") for a, b in _tx()["avb_grade"]["pairs"]]
    return [v for v in out if v]


def mi_location(s: dict, rng: random.Random) -> list[Variant]:
    group = _tx()["mi_location"]["group"]
    present = [c for c in group if S.has(s, c)]
    out = []
    for old in present:
        targets = [c for c in group if c not in present]
        rng.shuffle(targets)
        for new in targets[:3]:
            v = _swap(s, old, new, "mi_location", "infarction")
            if v:
                out.append(v)
    return out


def omission(s: dict, rng: random.Random) -> list[Variant]:
    cfg = _tx()["omission"]
    present = [c for c in cfg["primary_codes"] if S.has(s, c)]
    if not present:
        present = [c for c in cfg["secondary_codes"] if S.has(s, c)]
    out = []
    for c in present:
        sn = S.clone(s)
        f = S.get_finding(sn, c)
        S.remove_code(sn, c)
        out.append((sn, _detail("omission", location=c, old=c, new=None, certainty=f["certainty"], codes_touched=[c])))
    return out


def fabrication(s: dict, rng: random.Random) -> list[Variant]:
    present = S.codes(s, positive_only=False)
    groups = taxonomy()["code_groups"]
    out = []
    for c in _tx()["fabrication"]["candidates"]:
        if c in present:
            continue
        if cannot_add(s, c):
            continue
        # do not fabricate a second member of an exclusive group (that would be a swap, not a fabrication)
        if c in groups["rhythm"] and S.has_any(s, groups["rhythm"]):
            continue
        if c in groups["bbb"] and S.has_any(s, groups["bbb"]):
            continue
        if c in ("LVH",) and S.has_any(s, ["VCLVH", "LVH"]):
            continue
        if c in ("NORM",):
            continue
        sn = S.clone(s)
        S.add_code(sn, c, "definite")
        adj = apply_on_add(sn, c)
        if S.has(sn, "NORM"):
            S.remove_code(sn, "NORM")  # a fabricated abnormality cannot co-exist with "normal ECG"
            adj.append({"op": "drop_code", "code": "NORM"})
        out.append((sn, _detail("fabrication", location=c, old=None, new=c, adjustments=adj, codes_touched=[c])))
    return out


def negation(s: dict, rng: random.Random) -> list[Variant]:
    out = []
    for c in _tx()["negation"]["negatable"]:
        f = S.get_finding(s, c, include_negated=True)
        if f is None:
            continue
        sn = S.clone(s)
        g = S.get_finding(sn, c, include_negated=True)
        g["negated"] = not g.get("negated", False)
        g["certainty"] = "definite"
        adj = []
        if not g["negated"] and S.has(sn, "NORM"):
            S.remove_code(sn, "NORM")
            adj.append({"op": "drop_code", "code": "NORM"})
        out.append((sn, _detail("negation", location=c, old="absent" if f.get("negated") else "present",
                                new="present" if f.get("negated") else "absent", adjustments=adj, codes_touched=[c])))
    return out


def certainty(s: dict, rng: random.Random) -> list[Variant]:
    buckets = _tx()["certainty"]["buckets"]
    rhythm = set(taxonomy()["code_groups"]["rhythm"])
    out = []
    for f in s["findings"]:
        if f.get("negated") or f["code"] in rhythm or f["code"] == "NORM":
            continue
        others = [b for b in buckets if b != f["certainty"]]
        new = rng.choice(others)
        sn = S.clone(s)
        g = S.get_finding(sn, f["code"])
        g["certainty"] = new
        out.append((sn, _detail("certainty", location=f["code"], old=f["certainty"], new=new, codes_touched=[f["code"]])))
    return out


def contradiction(s: dict, rng: random.Random) -> list[Variant]:
    out = []
    for v in _tx()["contradiction"]["variants"]:
        to = v["to"]
        if S.has(s, to) or cannot_add(s, to):
            continue
        sn = S.clone(s)
        if "from_rhythm" in v:
            src = [c for c in v["from_rhythm"] if S.has(s, c)]
            if not src:
                continue
            S.replace_code(sn, src[0], to)
            old = src[0]
        else:
            if to in ("CLBBB", "CRBBB") and S.has_any(s, taxonomy()["code_groups"]["bbb"]):
                continue
            S.add_code(sn, to, "definite")
            old = None
        keep = v["keep"]
        if keep not in s["meas"]:
            continue
        # every other dependent field follows the consistency table, so the kept field is the only contradiction
        # (decision 28: e.g. AFIB still drops LAO/LAE, CLBBB still drops LAFB)
        adj = [a for a in apply_on_add(sn, to) if a.get("field") != keep]
        sn["meas"][keep] = s["meas"][keep]
        val = sn["meas"][keep]
        if "requires_qrs_below" in v and not val < v["requires_qrs_below"]:
            continue
        if "requires_pr_at_most" in v and not val <= v["requires_pr_at_most"]:
            continue
        if "requires_hr_at_most" in v and not val <= v["requires_hr_at_most"]:
            continue
        if "requires_hr_at_least" in v and not val >= v["requires_hr_at_least"]:
            continue
        if S.has(sn, "NORM") and to not in ("STACH", "SBRAD"):
            S.remove_code(sn, "NORM")
        found = contradictions(S.codes(sn), sn["meas"])
        if not found:
            continue
        out.append((sn, _detail("contradiction", location=to, old=old, new=to, kept_field=keep, adjustments=adj,
                                contradiction_ids=[c["id"] for c in found], codes_touched=[c for c in (old, to) if c])))
    return out


DIAGNOSTIC_FUNCS: dict[str, Callable[[dict, random.Random], list[Variant]]] = {
    "rhythm_sub": rhythm_sub,
    "bbb_swap": bbb_swap,
    "avb_grade": avb_grade,
    "mi_location": mi_location,
    "omission": omission,
    "fabrication": fabrication,
    "negation": negation,
    "certainty": certainty,
    "contradiction": contradiction,
}


def touched(detail: dict) -> tuple[set[str], set[str]]:
    """Codes and measurement fields an error touches (to avoid overlapping errors in E3)."""
    codes = set(detail.get("codes_touched") or [])
    fields = set()
    if detail.get("field"):
        fields.add(detail["field"])
    if detail.get("kept_field"):
        fields.add(detail["kept_field"])
    for a in detail.get("adjustments") or []:
        if "code" in a:
            codes.add(a["code"])
        if "field" in a:
            fields.add(a["field"])
    return codes, fields
