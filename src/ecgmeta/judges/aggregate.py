"""Deterministic aggregation shared by Struct-Rule, ECGJudge (agent 7) and the single-judge
baselines: severity from RULES.md tables, weights critical=3 / significant=2 / minor=1,
score = 1 - W / (W + K), K = 3."""
from __future__ import annotations

from ..config import score_from_weight, severity_weight, taxonomy
from ..ecgerr.levels import FIELD_ERROR_TYPE, severity_for

MEASUREMENT_TYPES = {"interval", "qtc", "axis", "hr"}


def severity_of(error: dict, alt: bool = False) -> str:
    et = error["type"]
    if et in MEASUREMENT_TYPES:
        level = error.get("level") or "L1"
        if level == "L0":
            return "none"
        field = error.get("field") or {"qtc": "QTc", "axis": "AXIS", "hr": "HR"}.get(et, "QRS")
        return severity_for(field, level, error.get("candidate_value"), error.get("reference_value"))
    spec = taxonomy()["error_types"].get(et)
    if spec is None:
        return "minor"
    return spec["severity_alt" if alt else "severity"]


def _key(e: dict) -> tuple:
    return (e["type"], str(e.get("field") or e.get("code") or e.get("candidate_statement") or e.get("reference_statement") or "").lower())


def ignored(e: dict) -> bool:
    """RULES.md mục 14.2: omitting NORM is not penalised on its own (same rule as Struct-Rule)."""
    code = str(e.get("code") or "").strip().upper()
    return e.get("type") == "omission" and code == "NORM"


def aggregate(errors: list[dict], alt: bool = False) -> dict:
    seen, out, total = set(), [], 0.0
    for e in errors:
        if ignored(e):
            continue
        k = _key(e)
        if k in seen:
            continue
        seen.add(k)
        sev = severity_of(e, alt=alt)
        w = severity_weight(sev)
        total += w
        out.append({**e, "severity": sev, "weight": w})
    expl = "; ".join(f"{e['type']}[{e['severity']}]: {e.get('explanation') or e.get('code') or e.get('field') or ''}"
                     for e in out) or "no errors"
    return {"score": score_from_weight(total), "total_weight": total, "n_errors": len(out), "errors": out,
            "explanation": expl}


def measurement_errors(ref: dict, cand: dict, sex: str | None = None) -> list[dict]:
    """Python comparison of normalised measurements (agent 3 / tool / Struct-Rule).
    Fields missing on either side are not compared (RULES.md)."""
    from ..ecgerr.levels import classify_change

    out = []
    for f in ("HR", "PR", "QRS", "QT", "QTc", "AXIS"):
        rv, cv = ref.get(f), cand.get(f)
        if rv is None or cv is None:
            continue
        try:
            rv, cv = float(rv), float(cv)
        except (TypeError, ValueError):
            continue
        lev = classify_change(f, rv, cv, sex)
        if lev == "L0":
            continue
        out.append({"type": FIELD_ERROR_TYPE[f], "field": f, "level": lev, "reference_value": rv,
                    "candidate_value": cv, "explanation": f"{f} {rv:g} -> {cv:g} ({lev})"})
    return out
