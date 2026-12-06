"""Measurement errors at three levels with matched magnitude (mục 5.2).

L0: |d| <= tolerance and on the same side of the threshold (not an error; stored separately)
L1: |Δ| > tolerance, does not cross the diagnostic threshold  -> minor
L2: crosses the threshold (Bảng 14: any change of side)       -> significant (QTc > 500: critical)
L1 and L2 are generated in pairs with the same Δ on different ECGs (pair_id)."""
from __future__ import annotations

import random
from collections import defaultdict

from ..config import thresholds
from . import struct as S
from .consistency import measurement_excluded

FIELD_ERROR_TYPE = {"PR": "interval", "QRS": "interval", "QTc": "qtc", "AXIS": "axis", "HR": "hr", "QT": "qtc"}


def abnormal(field: str, v: float, sex: str | None = None, variant: str = "primary") -> bool:
    th = thresholds()["diagnostic_thresholds"]
    if field == "PR":
        return v > th["PR"]["upper"]
    if field == "QRS":
        return v >= th["QRS"]["upper"]
    if field == "QTc":
        if variant == "sex":
            # secondary analysis: Part IV Recommendation (e246) says "460 ms or longer in women and 450 ms or longer
            # in men", so the sex-specific limits are inclusive (>=; decision 3, thầy duyệt 06/12/2026)
            lim = th["QTc"]["upper_female"] if sex == "F" else th["QTc"]["upper_male"]
            return v >= lim
        return v > th["QTc"]["upper"]
    if field == "AXIS":
        return v < th["AXIS"]["lower"] or v > th["AXIS"]["upper"]
    if field == "HR":
        return v < th["HR"]["lower"] or v > th["HR"]["upper"]
    if field == "QT":
        return False
    raise KeyError(field)


def classify_change(field: str, old: float, new: float, sex: str | None = None) -> str:
    """L0 / L1 / L2 for a measurement change (used by Struct-Rule, ECGJudge agent 3, E9).
    Proposal Bảng 14: L0 is within tolerance AND on the same side of the threshold, so a change of side is L2 even
    when it is within tolerance (quyết định 28)."""
    if abnormal(field, new, sex) != abnormal(field, old, sex):
        return "L2"
    tol = thresholds()["tolerances"][field]
    return "L0" if abs(new - old) <= tol else "L1"


def severity_for(field: str, level: str, new: float | None = None, old: float | None = None) -> str:
    ms = thresholds()["measurement_severity"]
    if level == "L2" and field == "QTc" and new is not None and abnormal("QTc", new) and (old is None or not abnormal("QTc", old)):
        return ms["QTc_L2_above_500"]
    return ms[level]


def _detail(field: str, old: int, new: int, level: str, delta: int, direction: str, sex: str, pair_id: str | None) -> dict:
    th = thresholds()["diagnostic_thresholds"]
    return {
        "error_type": FIELD_ERROR_TYPE[field],
        "field": field,
        "old": int(old),
        "new": int(new),
        "delta": int(delta),
        "direction": direction,
        "level": level,
        "severity": severity_for(field, level, new, old) if level != "L0" else "none",
        "crosses_threshold": bool(abnormal(field, new, sex) != abnormal(field, old, sex)),
        # secondary (sex-specific) QTc analysis: Part IV gives limits for men and women only, so unknown sex -> None
        "crosses_threshold_sex": (None if field == "QTc" and sex not in ("M", "F") else
                                  bool(field == "QTc" and abnormal("QTc", new, sex, "sex") != abnormal("QTc", old, sex, "sex"))),
        "threshold": th.get(field, {}).get("upper" if direction == "up" else "lower"),
        "pair_id": pair_id,
    }


def eligible(s: dict, field: str) -> bool:
    return field in s["meas"] and not measurement_excluded(s, field)


def generate_field(structs: dict[int, dict], field: str, rng: random.Random, max_pairs_per_cell: int,
                   n_l0: int) -> list[tuple[int, dict, dict]]:
    """Return [(ecg_id, s_neg, detail)] for L1/L2 matched pairs and L0 variants of one field."""
    design = thresholds()["level_design"][field]
    ids = sorted(eid for eid, s in structs.items() if eligible(s, field))
    use_count: dict[int, int] = defaultdict(int)
    out: list[tuple[int, dict, dict]] = []

    def pick(pool: list[int], k: int) -> list[int]:
        pool = sorted(pool, key=lambda e: (use_count[e], rng.random()))
        chosen = pool[:k]
        for e in chosen:
            use_count[e] += 1
        return chosen

    for direction in design["directions"]:
        sign = 1 if direction == "up" else -1
        for delta in design["deltas"]:
            l2, l1 = [], []
            for e in ids:
                s = structs[e]
                v = s["meas"][field]
                if abnormal(field, v, s.get("sex")):
                    continue
                nv = v + sign * delta
                if field == "AXIS" and not -180 <= nv <= 180:
                    continue
                (l2 if abnormal(field, nv, s.get("sex")) else l1).append(e)
            # for direction 'down' with an upper-threshold field (or vice versa) L2 must cross the
            # matching threshold only
            n = min(len(l2), len(l1), max_pairs_per_cell)
            for k, (e2, e1) in enumerate(zip(pick(l2, n), pick(l1, n))):
                pid = f"{field}_{direction}_{delta}_{k}"
                for e, lev in ((e2, "L2"), (e1, "L1")):
                    s = structs[e]
                    sn = S.clone(s)
                    old = sn["meas"][field]
                    sn["meas"][field] = int(old + sign * delta)
                    out.append((e, sn, _detail(field, old, sn["meas"][field], lev, sign * delta, direction, s.get("sex", "U"), pid)))
    # L0
    l0_cands = []
    for e in ids:
        s = structs[e]
        for d in design["l0_deltas"]:
            for sg in (1, -1):
                nv = s["meas"][field] + sg * d
                if abnormal(field, nv, s.get("sex")) == abnormal(field, s["meas"][field], s.get("sex")):
                    l0_cands.append((e, sg * d))
    rng.shuffle(l0_cands)
    seen = set()
    for e, d in l0_cands:
        if len(seen) >= n_l0:
            break
        if e in seen:
            continue
        seen.add(e)
        sn = S.clone(structs[e])
        old = sn["meas"][field]
        sn["meas"][field] = int(old + d)
        out.append((e, sn, _detail(field, old, old + d, "L0", d, "up" if d > 0 else "down", structs[e].get("sex", "U"), None)))
    return out


def random_measurement_error(s: dict, rng: random.Random, exclude_fields: set[str] = frozenset()) -> tuple[dict, dict] | None:
    """One L1 or L2 error on a random eligible field (used for multi-error variants, E3)."""
    fields = [f for f in ("PR", "QRS", "QTc", "AXIS", "HR") if eligible(s, f) and f not in exclude_fields]
    rng.shuffle(fields)
    for field in fields:
        design = thresholds()["level_design"][field]
        v = s["meas"][field]
        if abnormal(field, v, s.get("sex")):
            continue
        opts = [(d, dr) for d in design["deltas"] for dr in design["directions"]]
        rng.shuffle(opts)
        for delta, direction in opts:
            nv = v + (delta if direction == "up" else -delta)
            sn = S.clone(s)
            sn["meas"][field] = int(nv)
            lev = "L2" if abnormal(field, nv, s.get("sex")) else "L1"
            return sn, _detail(field, v, nv, lev, nv - v, direction, s.get("sex", "U"), None)
    return None
