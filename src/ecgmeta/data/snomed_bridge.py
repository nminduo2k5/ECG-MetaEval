"""SNOMED bridge 12SL -> SCP (kế hoạch mục 2.3, dòng 172): which SCP code a 12SL statement mentions.

Inputs (PTB-XL+ v1.0.1, labels/):
  mapping/12slv23ToSNOMED.csv   12SL acronym -> FullText + up to 5 SNOMED (OMOP concept) ids
  mapping/ptbxlToSNOMED.csv     SCP acronym  -> up to 4 SNOMED ids (ragged rows: read with csv, not pandas)
  snomed_description.csv        snomed_id -> list of ancestors (the "Is a" closure PTB-XL+ used)
  12sl_statements.csv           per ECG: `statements_cat` = groups of acronyms joined by ';' (one statement each)

The PTB-XL+ mapping is coarse: several SCP codes share the same concepts (IMI/IPMI/IPLMI; ISCIN/ISCIL), and
some SCP rows put a generic concept first (IVCD and 2AVB both start with "EKG: heart block"). So the bridge
has two levels:

  candidates(a)  LOOSE. SCP code c is a candidate for 12SL acronym a iff ids(c) shares a concept with
                 ids(a) or their ancestors. A superset; used only as a FILTER for the sentence bank
                 (keep a 12SL sentence iff the one code checker A finds is a candidate).
  label(a)       STRICT, for extractor B training labels (never taken from checker A):
                   1. M(c) = ids(c) ∩ up(a); keep the codes whose ancestor closure of M(c) is maximal
                      (no other candidate's closure strictly contains it): the most specific match.
                   2. parsimony: among those, keep the codes with the fewest ids NOT explained by up(a).
                   3. exactly one code must remain; a tie means the mapping cannot tell -> unknown.
                   4. sanity: the code must co-occur with the statement on >= min_cooccurrence of the
                      fit ECGs (folds 1-8, cardiologists' scp_codes). Catches rows of the mapping that are
                      plainly wrong (ACCEL "Accelerated" -> blocked PAC; BIFB -> 2AVB).
                 Co-occurrence is only a veto, never a tie-break: a tie-break would pull labels towards the
                 cardiologists' coding habits (e.g. "consider anterolateral ischemia" -> ISCAS).
Acronyms with no SNOMED id are modifiers (no finding), content without an SCP code, or unknown.
A group whose acronyms are all labelled or modifiers/no-code gets a label set; otherwise it is unknown.
"""
from __future__ import annotations

import ast
import csv
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Iterable

import pandas as pd

from ..config import PATHS, ptbxl_plus_columns

UNKNOWN = "unknown"     # label status values (besides a code)
NO_SCP = "no_scp"
MODIFIER = "modifier"


# ---------------------------------------------------------------- pure rule (tested without data)
def closure(ids: Iterable[int], anc: dict[int, set[int]]) -> set[int]:
    s = set(ids)
    for i in list(s):
        s |= anc.get(i, set())
    return s


def candidates(a_ids: Iterable[int], scp_ids: dict[str, set[int]], anc: dict[int, set[int]]) -> dict[str, set[int]]:
    """LOOSE: SCP code -> matched concepts M(c) = ids(c) ∩ up(a), for every code sharing a concept."""
    up = closure(a_ids, anc)
    return {c: ids & up for c, ids in scp_ids.items() if ids & up}


def strict_label(a_ids: Iterable[int], scp_ids: dict[str, set[int]], anc: dict[int, set[int]],
                 cooc: dict[str, float] | None = None, min_cooccurrence: float = 0.05) -> tuple[str | None, str]:
    """(code, reason) or (None, reason). Reason: 'ok', 'no_scp', 'tie:A,B', 'low:A(0.01)'."""
    a_ids = list(a_ids)
    up = closure(a_ids, anc)
    M = candidates(a_ids, scp_ids, anc)
    if not M:
        return None, NO_SCP
    K = {c: closure(m, anc) for c, m in M.items()}
    top = [c for c in M if not any(K[d] > K[c] for d in M)]
    extra = {c: len(scp_ids[c] - up) for c in top}
    top = sorted(c for c in top if extra[c] == min(extra.values()))
    if len(top) > 1:
        return None, "tie:" + ",".join(top)
    c = top[0]
    p = (cooc or {}).get(c, 0.0) if cooc is not None else 1.0
    if p < min_cooccurrence:
        return None, f"low:{c}({p:.2f})"
    return c, "ok"


def render_group(group: str, text: dict[str, str]) -> str | None:
    """'PO;LAE' -> 'Possible left atrial enlargement'. None if an acronym has no FullText."""
    parts = []
    for i, a in enumerate(group.split(";")):
        t = (text.get(a) or "").strip()
        if not t or t == "?":
            return None
        if i and len(t) > 1 and t[0].isupper() and t[1].islower():
            t = t[0].lower() + t[1:]          # 'Left atrial…' -> 'left atrial…'; keeps 'ST', 'QRS', 'AV'
        parts.append(t)
    s = " ".join(parts).replace(" ,", ",")
    s = " ".join(s.replace("*", " ").split())  # '*** Bifascicular block ***' -> 'Bifascicular block'
    return s[:1].upper() + s[1:] if s else None


# ---------------------------------------------------------------- data
def _rows(path: Path) -> list[list[str]]:
    with open(path, encoding="utf-8-sig", newline="") as fh:   # both files start with a BOM
        r = csv.reader(fh)
        next(r)
        return [x for x in r if x and any(v.strip() for v in x)]


def read_12sl_mapping(path: Path | None = None) -> tuple[dict[str, str], dict[str, list[int]]]:
    """12SL acronym -> FullText, acronym -> SNOMED ids (id1..id5 at columns 3, 6, 9, 12, 15)."""
    path = path or PATHS.ptbxl_plus_dir / ptbxl_plus_columns()["mapping"]["12sl_to_snomed"]
    text, ids = {}, {}
    for x in _rows(path):
        if len(x) < 3 or not x[1].strip():
            continue
        a = x[1].strip()
        text[a] = x[2]
        ids[a] = [int(x[i]) for i in (3, 6, 9, 12, 15) if i < len(x) and x[i].strip().isdigit()]
    return text, ids


def read_scp_mapping(path: Path | None = None) -> dict[str, set[int]]:
    """SCP acronym -> SNOMED ids (id1..id4 at columns 2, 4, 6, 8; rows are ragged)."""
    path = path or PATHS.ptbxl_plus_dir / ptbxl_plus_columns()["mapping"]["ptbxl_to_snomed"]
    out = {}
    for x in _rows(path):
        if x[0].strip():
            out[x[0].strip()] = {int(v) for v in x[2::2] if v.strip().isdigit()}
    return out


def read_ancestors(path: Path | None = None) -> dict[int, set[int]]:
    path = path or PATHS.ptbxl_plus_dir / ptbxl_plus_columns()["mapping"]["snomed_description"]
    sd = pd.read_csv(path)
    return {int(i): {int(x) for x in ast.literal_eval(a)} for i, a in zip(sd["snomed_id"], sd["ancestors"])}


@lru_cache(maxsize=1)
def statement_groups() -> pd.Series:
    """ecg_id -> list of statement groups ('PO;LAE', ...) from labels/12sl_statements.csv."""
    cfg = ptbxl_plus_columns()["statements"]
    st = pd.read_csv(PATHS.ptbxl_plus_dir / cfg["file"], index_col=0)
    return st[cfg["code_column"]].apply(ast.literal_eval)


@dataclass
class Bridge:
    text: dict[str, str]
    loose: dict[str, set[str]]                  # acronym -> candidate SCP codes
    label: dict[str, str]                       # acronym -> SCP code | NO_SCP | MODIFIER | UNKNOWN
    table: pd.DataFrame = field(repr=False)     # audit table (one row per acronym)

    def group_candidates(self, group: str) -> set[str]:
        return set().union(*[self.loose.get(a, set()) for a in group.split(";")])

    def content_acronyms(self, group: str) -> list[str]:
        """Acronyms that carry a finding (everything but connectives / certainty / age modifiers)."""
        return [a for a in group.split(";") if self.label.get(a, UNKNOWN) != MODIFIER]

    def group_labels(self, group: str) -> set[str] | None:
        """SCP codes the statement mentions, or None when any acronym is unknown."""
        out = set()
        for a in group.split(";"):
            v = self.label.get(a, UNKNOWN)
            if v == UNKNOWN:
                return None
            if v not in (NO_SCP, MODIFIER):
                out.add(v)
        return out

    def render(self, group: str) -> str | None:
        return render_group(group, self.text)


@lru_cache(maxsize=1)
def build_bridge() -> Bridge:
    """Bridge fitted on the folds in configs/ptbxl_plus_columns.yaml (snomed_bridge.fit_folds, 1-8)."""
    from . import ptbxl

    cfg = ptbxl_plus_columns()["snomed_bridge"]
    text, ids12 = read_12sl_mapping()
    scp_all = read_scp_mapping()
    lex = set(ptbxl.load_scp_statements().index)
    scp_ids = {c: v for c, v in scp_all.items() if c in lex and v}
    anc = read_ancestors()
    db = ptbxl.load_database()
    fit = db.index[db["strat_fold"].isin(cfg["fit_folds"])]
    groups = statement_groups().reindex(fit).dropna()
    scp_codes: dict = db["scp_codes"].to_dict()
    n, co = Counter(), defaultdict(Counter)
    for eid, gs in groups.items():
        codes = set(scp_codes[eid])
        for a in {a for g in gs for a in g.split(";")}:
            n[a] += 1
            for c in codes:
                co[a][c] += 1
    modifiers, no_code = set(cfg["modifiers"]), set(cfg["no_scp_code"])
    loose, label, rows = {}, {}, []
    for a in sorted(set(text) | set(n)):
        cand = candidates(ids12.get(a, []), scp_ids, anc)
        loose[a] = set(cand)
        if a in modifiers:
            lab, why = MODIFIER, "modifier"
        elif a in no_code:
            lab, why = NO_SCP, "no_scp_code (config)"
        elif not ids12.get(a):
            lab, why = UNKNOWN, "no SNOMED id"
        else:
            p = {c: co[a][c] / n[a] for c in cand} if n[a] else {}
            code, why = strict_label(ids12[a], scp_ids, anc, p, cfg["min_cooccurrence"])
            lab = code if code else (NO_SCP if why == NO_SCP else UNKNOWN)
        label[a] = lab
        rows.append({"acronym": a, "full_text": text.get(a, ""), "n_fit_ecgs": n[a], "label": lab, "reason": why,
                     "candidates": ",".join(sorted(cand)),
                     "cooccurrence": round(co[a][lab] / n[a], 3) if n[a] and lab in cand else None})
    return Bridge(text=text, loose=loose, label=label, table=pd.DataFrame(rows))


def group_samples(ecg_ids: Iterable[int], bridge: Bridge | None = None) -> tuple[list[tuple[str, set[str]]], dict]:
    """Extractor B source (ii): unique (text, SCP codes) from the 12SL statements of the given ECGs.

    Two granularities: one statement (group) and the whole 12SL interpretation of an ECG (groups joined by
    '. '); an ECG-level text is used only when every group is labelled. Labels come from the bridge only."""
    br = bridge or build_bridge()
    groups = statement_groups().reindex(list(ecg_ids)).dropna()
    seen, out, stats = set(), [], Counter()
    for gs in groups:
        parts, labs, ok = [], set(), True
        for g in gs:
            txt, lab = br.render(g), br.group_labels(g)
            if txt is None or lab is None:
                ok = False
                stats["group_unknown"] += 1
                continue
            stats["group_labelled"] += 1
            parts.append(txt)
            labs |= lab
            if txt not in seen:
                seen.add(txt)
                out.append((txt + ".", lab))
        if ok and len(parts) > 1:
            full = ". ".join(parts) + "."
            if full not in seen:
                seen.add(full)
                out.append((full, labs))
    stats["samples"] = len(out)
    return out, dict(stats)
