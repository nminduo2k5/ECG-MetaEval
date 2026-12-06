"""Step 2 (mục 5.2): structure-level error injection. One function per error type.

Each function takes a struct and an RNG and returns a list of (s_neg, detail) variants; an empty
list means the ECG does not satisfy the precondition. Consistency rules are applied after each
diagnostic change; the deliberate 'contradiction' type applies them to every field except the one it keeps.
Measurement types are
generated across ECGs in levels.py (matched L1/L2 pairs).

Omission deletes only MI / ischemia / injury codes per ECG; the secondary codes are a type-level fallback
(omission_pool), never a per-ECG one (ECGE-06, RULES.md §14)."""
from __future__ import annotations

import json
import random
from typing import Callable

from ..config import experiments, taxonomy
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


def code_group(code: str) -> str:
    """Name of the taxonomy code group a code belongs to ('other' if none)."""
    for g, members in taxonomy()["code_groups"].items():
        if code in members:
            return g
    return "other"


def omission(s: dict, rng: random.Random, tier: str = "primary") -> list[Variant]:
    """Delete one ischemia / infarction code (proposal 6.1, Table 13: group 'Thiếu máu, nhồi máu', 'Bỏ IMI').

    tier='primary' (the default) deletes only primary_codes (MI, ischemia and injury codes). ECGErr generation
    (build.generate_structured_pairs) goes through omission_pool(); DIAGNOSTIC_FUNCS (E8, multi-error chains,
    type_coverage) uses the primary tier only. tier='secondary' deletes only secondary_codes; it is used by
    omission_pool() when the whole type is short, never per ECG. Every variant records the dropped code's group and tier, so secondary triples
    can be reported separately."""
    cfg = _tx()["omission"]
    pool = cfg["primary_codes"] if tier == "primary" else cfg["secondary_codes"]
    sev = cfg.get("secondary_severity") if tier == "secondary" else None
    out = []
    for c in [c for c in pool if S.has(s, c)]:
        sn = S.clone(s)
        f = S.get_finding(sn, c)
        S.remove_code(sn, c)
        det = _detail("omission", location=c, old=c, new=None, certainty=f["certainty"], codes_touched=[c],
                      code_group=code_group(c), omission_tier=tier)
        if sev:
            det["severity"] = sev
        out.append((sn, det))
    return out


def omission_pool(structs: dict[int, dict], rng: random.Random, min_n: int | None = None,
                  per_ecg: int | None = None) -> dict[int, list[Variant]]:
    """Type-level omission rule (ECGE-06): primary codes for every ECG; secondary codes are added only when the
    number of primary variants over the whole pool (capped at max_variants_per_ecg_per_type per ECG) is below
    min_per_error_type. The decision is taken once for the type, not per ECG."""
    cfg = experiments()["ecgerr"]
    min_n = int(cfg["min_per_error_type"]) if min_n is None else min_n
    per_ecg = int(cfg["max_variants_per_ecg_per_type"]) if per_ecg is None else per_ecg
    out = {eid: omission(s, rng) for eid, s in structs.items()}
    n_primary = sum(min(len(v), per_ecg) for v in out.values())
    if n_primary < min_n:
        for eid, s in structs.items():
            if not out[eid]:
                out[eid] = omission(s, rng, tier="secondary")
    return out


def omission_tier(detail) -> str | None:
    """omission_tier ('primary' / 'secondary') of an omission error_detail (JSON text or dict), else None.

    Details written before the tier was recorded (older outputs, where secondary codes were used per ECG) get
    the tier of the dropped code from taxonomy.yaml; a code in neither list gives None."""
    if isinstance(detail, str):
        try:
            detail = json.loads(detail)
        except ValueError:
            return None
    if not isinstance(detail, dict) or detail.get("error_type") != "omission":
        return None
    if detail.get("omission_tier"):
        return str(detail["omission_tier"])
    cfg = _tx()["omission"]
    code = detail.get("old")
    return "primary" if code in cfg["primary_codes"] else "secondary" if code in cfg["secondary_codes"] else None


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
