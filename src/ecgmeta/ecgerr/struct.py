"""Structured-record helpers shared by error injection, rendering and controls.

A *struct* is {"findings": [{"code", "certainty", "negated"}], "meas": {field: int}, "sex": "M"|"F"|"U"}.
"""
from __future__ import annotations

import copy
from typing import Iterable

from ..config import RENDER_FIELDS, certainty_cfg, experiments

INJURY_OR_STE = {"STE_", "INJAS", "INJAL", "INJIN", "INJLA", "INJIL"}


def likelihood_to_certainty(lik: float) -> str:
    for rule in certainty_cfg()["likelihood_to_certainty"]:
        if rule["min"] <= float(lik) <= rule["max"]:
            return rule["certainty"]
    return "definite"


def base_struct(rec: dict, add_default_negative: bool = True) -> dict:
    """Structured record (data/structured.py) -> struct used for rendering.

    Adds one explicit negative statement "No ST elevation" when the ECG has no ST-elevation /
    injury code, so that the negation error has a target and reports read naturally (RULES.md)."""
    render_qt = bool(experiments()["ecgerr"].get("render_qt", False))
    fields = list(RENDER_FIELDS) + (["QT"] if render_qt else [])
    findings = [
        {"code": s["code"], "certainty": likelihood_to_certainty(s.get("likelihood", 0)), "negated": False}
        for s in rec.get("scp", [])
    ]
    meas = {f: int(v) for f, v in rec.get("meas", {}).items()
            if f in fields and rec.get("meas_valid", {}).get(f, True) and v is not None}
    # age: measurement errors skip ECGs of patients <= 16 y (consistency.measurement_excluded, RULES.md quyết định 25)
    s = {"findings": findings, "meas": meas, "sex": rec.get("sex", "U"), "age": rec.get("age")}
    if add_default_negative and not (codes(s) & INJURY_OR_STE):
        s["findings"].append({"code": "STE_", "certainty": "definite", "negated": True})
    return s


def clone(s: dict) -> dict:
    return copy.deepcopy(s)


def codes(s: dict, positive_only: bool = True) -> set[str]:
    return {f["code"] for f in s["findings"] if not (positive_only and f.get("negated"))}


def has(s: dict, code: str) -> bool:
    return code in codes(s)


def has_any(s: dict, cs: Iterable[str]) -> bool:
    return bool(codes(s) & set(cs))


def get_finding(s: dict, code: str, include_negated: bool = False) -> dict | None:
    for f in s["findings"]:
        if f["code"] == code and (include_negated or not f.get("negated")):
            return f
    return None


def remove_code(s: dict, code: str, include_negated: bool = False) -> None:
    s["findings"] = [f for f in s["findings"] if not (f["code"] == code and (include_negated or not f.get("negated")))]


def add_code(s: dict, code: str, certainty: str = "definite", negated: bool = False) -> None:
    # replace any existing mention of the code (e.g. "No ST elevation" -> "ST elevation")
    s["findings"] = [f for f in s["findings"] if f["code"] != code]
    s["findings"].append({"code": code, "certainty": certainty, "negated": negated})


def replace_code(s: dict, old: str, new: str) -> None:
    f = get_finding(s, old)
    cert = f["certainty"] if f else "definite"
    remove_code(s, old)
    add_code(s, new, cert)


def n_positive(s: dict) -> int:
    return len(codes(s))
