"""Prompt files (prompts/*.txt, committed). Lines starting with '#' and everything above a line
'---' are notes for humans and are stripped before sending. Placeholders use $NAME."""
from __future__ import annotations

import hashlib
from functools import lru_cache
from string import Template

from ..config import PATHS, thresholds
from ..ecgerr.lexicon import get_lexicon


@lru_cache(maxsize=None)
def load(rel: str) -> str:
    raw = (PATHS.prompts_dir / rel).read_text(encoding="utf-8")
    lines = raw.splitlines()
    if "---" in [l.strip() for l in lines]:
        lines = lines[[l.strip() for l in lines].index("---") + 1:]
    return "\n".join(l for l in lines if not l.lstrip().startswith("#")).strip() + "\n"


def prompt_hash(rel: str) -> str:
    return hashlib.sha1(load(rel).encode("utf-8")).hexdigest()[:10]


def fill(rel: str, **kw: str) -> str:
    base = {"SCP_LIST": scp_list(), "THRESHOLDS": thresholds_text(), "TOLERANCES": tolerances_text()}
    base.update(kw)
    return Template(load(rel)).safe_substitute(base)


@lru_cache(maxsize=1)
def scp_list() -> str:
    lex = get_lexicon()
    return "\n".join(f"{c} | {lex.kind(c)} | {lex.desc(c)}" for c in lex.codes)


def thresholds_text() -> str:
    t = thresholds()["diagnostic_thresholds"]
    return (f"PR > {t['PR']['upper']} ms; QRS >= {t['QRS']['upper']} ms; QTc > {t['QTc']['upper']} ms; "
            f"AXIS < {t['AXIS']['lower']}° or > {t['AXIS']['upper']}°; HR < {t['HR']['lower']} or > {t['HR']['upper']} bpm")


def tolerances_text() -> str:
    t = thresholds()["tolerances"]
    return f"PR ±{t['PR']} ms, QRS ±{t['QRS']} ms, QT/QTc ±{t['QTc']} ms, HR ±{t['HR']} bpm, AXIS ±{t['AXIS']}°"
