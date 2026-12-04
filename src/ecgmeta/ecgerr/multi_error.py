"""Step 5.6: multi-error variants for E3 (C+, C-1, C-2, C-3): add a second and third error of a
different type, never on the same location (code or measurement field)."""
from __future__ import annotations

import random

from .errors import DIAGNOSTIC_FUNCS, touched
from .levels import FIELD_ERROR_TYPE, random_measurement_error

MEASUREMENT_TYPES = {"interval", "qtc", "axis", "hr"}


def add_error(s: dict, used_types: set[str], used_codes: set[str], used_fields: set[str],
              rng: random.Random) -> tuple[dict, dict] | None:
    types = [t for t in list(DIAGNOSTIC_FUNCS) + ["measurement"] if t not in used_types]
    rng.shuffle(types)
    for t in types:
        if t == "measurement":
            if used_types & MEASUREMENT_TYPES:
                continue
            res = random_measurement_error(s, rng, exclude_fields=used_fields)
            if res is None:
                continue
            sn, det = res
            if FIELD_ERROR_TYPE[det["field"]] in used_types:
                continue
            return sn, det
        variants = DIAGNOSTIC_FUNCS[t](s, rng)
        rng.shuffle(variants)
        for sn, det in variants:
            codes, fields = touched(det)
            if codes & used_codes or fields & used_fields:
                continue
            return sn, det
    return None


def build_chain(s_pos: dict, s_neg1: dict, detail1: dict, rng: random.Random, n_total: int = 3) -> list[tuple[dict, dict]]:
    """Return [(s_neg1, d1), (s_neg2, d2), (s_neg3, d3)] (possibly shorter if no error fits)."""
    chain = [(s_neg1, detail1)]
    used_types = {detail1["error_type"]}
    c, f = touched(detail1)
    used_codes, used_fields = set(c), set(f)
    cur = s_neg1
    while len(chain) < n_total:
        res = add_error(cur, used_types, used_codes, used_fields, rng)
        if res is None:
            break
        cur, det = res
        chain.append((cur, det))
        used_types.add(det["error_type"])
        c, f = touched(det)
        used_codes |= c
        used_fields |= f
    return chain
