"""Consistency rules (configs/consistency.yaml), applied after each diagnostic error injection
except the deliberate 'contradiction' type."""
from __future__ import annotations

import re

from ..config import consistency as consistency_cfg
from . import struct as S


def apply_on_add(s: dict, code: str) -> list[dict]:
    """Mutate s so that it stays internally consistent after `code` was added. Returns adjustments."""
    adj: list[dict] = []
    if code in (consistency_cfg().get("norm_incompatible") or []) and S.has(s, "NORM"):
        S.remove_code(s, "NORM")  # "normal ECG" cannot stand next to this finding
        adj.append({"op": "drop_code", "code": "NORM"})
    rules = consistency_cfg().get("on_add", {}).get(code)
    if not rules:
        return adj
    for c in rules.get("drop_codes", []) or []:
        if c != code and S.has(s, c):
            S.remove_code(s, c)
            adj.append({"op": "drop_code", "code": c})
    for f in rules.get("drop_measurements", []) or []:
        if f in s["meas"]:
            adj.append({"op": "drop_meas", "field": f, "old": s["meas"].pop(f)})
    for f, v in (rules.get("set_measurement_if_missing") or {}).items():
        if f not in s["meas"]:
            s["meas"][f] = int(v)
            adj.append({"op": "set_meas", "field": f, "new": int(v)})
    raise_to = rules.get("raise_to") or {}
    for f, lo in (rules.get("min_measurement") or {}).items():
        if f in s["meas"] and s["meas"][f] < lo:
            old = s["meas"][f]
            s["meas"][f] = int(raise_to.get(f, lo))
            adj.append({"op": "raise_meas", "field": f, "old": old, "new": s["meas"][f]})
    for f, lo in (rules.get("min_measurement_exclusive") or {}).items():
        if f in s["meas"] and s["meas"][f] <= lo:
            old = s["meas"][f]
            s["meas"][f] = int(raise_to.get(f, lo + 1))
            adj.append({"op": "raise_meas", "field": f, "old": old, "new": s["meas"][f]})
    lower_to = rules.get("lower_to") or {}
    for f, hi in (rules.get("max_measurement_exclusive") or {}).items():
        if f in s["meas"] and s["meas"][f] >= hi:
            old = s["meas"][f]
            s["meas"][f] = int(lower_to.get(f, hi - 1))
            adj.append({"op": "lower_meas", "field": f, "old": old, "new": s["meas"][f]})
    return adj


def cannot_add(s: dict, code: str) -> bool:
    """True if `code` must not be added to this ECG (consistency.yaml never_add_with)."""
    return S.has_any(s, (consistency_cfg().get("never_add_with") or {}).get(code, []))


def contradictions(codes: set[str], meas: dict[str, int]) -> list[dict]:
    """Internal-contradiction rules evaluated on one report (Struct-Rule + agent 6 reference)."""
    out = []
    for r in consistency_cfg().get("contradiction_rules", []):
        if "if_codes_all" in r and not set(r["if_codes_all"]) <= codes:
            continue
        if "if_codes_any" in r and not (set(r["if_codes_any"]) & codes):
            continue
        ok = True
        if "if_measurement_present" in r:
            ok &= r["if_measurement_present"] in meas
        for key, cmp in (("if_measurement_below", lambda a, b: a < b), ("if_measurement_at_most", lambda a, b: a <= b),
                         ("if_measurement_at_least", lambda a, b: a >= b)):
            for f, v in (r.get(key) or {}).items():
                ok &= f in meas and cmp(meas[f], v)
        if ok:
            out.append({"id": r["id"], "text": r["text"]})
    return out


def too_young_for_thresholds(s: dict) -> bool:
    """The diagnostic thresholds (RULES.md mục 4) are adult values; Part III puts the line at 16 years."""
    lim = consistency_cfg().get("measurement_min_age_exclusive")
    age = s.get("age")
    return lim is not None and age is not None and int(age) <= int(lim)


def measurement_excluded(s: dict, field: str) -> bool:
    excl = consistency_cfg().get("measurement_exclude_codes", {}).get(field, [])
    return S.has_any(s, excl) or too_young_for_thresholds(s)


def mimic_measurement_excluded(report: str, field: str) -> bool:
    kws = consistency_cfg().get("mimic_measurement_exclude_keywords", {}).get(field, [])
    low = (report or "").lower()
    pats = consistency_cfg().get("mimic_measurement_exclude_patterns_all") or []
    return any(k in low for k in kws) or any(re.search(p, low) for p in pats)
