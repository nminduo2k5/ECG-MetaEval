"""Step 5 (mục 5.5): meaning-preserving controls of C+ (for FAR). Text-level, so they apply to
every realization. Each control must pass checker A: A(control) == A(C+).

    abbrev   : abbreviation <-> full form ("AFib" <-> "atrial fibrillation")
    reorder  : sentence order permuted
    units    : "QRS 96 ms" <-> "QRS 0.096 s"
L0 pairs are stored separately (ecgerr/l0_pairs.parquet), never pooled with language FAR.
"""
from __future__ import annotations

import random
import re

from . import checker_a, measure_regex
from .lexicon import get_lexicon

_SENT_SPLIT = re.compile(r"(?<=[.;!?])\s+(?=[A-Z0-9])")


def split_sentences(text: str) -> list[str]:
    return [s for s in _SENT_SPLIT.split(text.strip()) if s]


def abbrev_swap(text: str) -> str | None:
    lex = get_lexicon()
    p = checker_a.parse(text)
    pieces, last, changed = [], 0, False
    for f in sorted(p.findings, key=lambda x: x.start):
        if f.form == "neg":
            continue
        ab, full = lex.abbrevs(f.code), lex.full_phrases(f.code)
        if not ab:
            continue
        repl = full[0] if f.form == "abbrev" else ab[0]
        if repl.lower() == f.surface.lower():
            continue
        at_start = f.start == 0 or text[:f.start].rstrip().endswith((".", ";", ":", "!", "?"))
        if at_start:
            repl = repl[:1].upper() + repl[1:]
        elif f.form == "abbrev":  # abbrev -> full phrase in mid-sentence: lower-case first letter
            repl = repl if repl[:2].isupper() else repl[:1].lower() + repl[1:]
        pieces.append(text[last:f.start])
        pieces.append(repl)
        last = f.end
        changed = True
    if not changed:
        return None
    pieces.append(text[last:])
    return "".join(pieces)


def reorder(text: str, seed: int) -> str | None:
    sents = split_sentences(text)
    if len(sents) < 2:
        return None
    rng = random.Random(seed)
    for _ in range(10):
        perm = sents[:]
        rng.shuffle(perm)
        if perm != sents:
            return " ".join(perm)
    return " ".join(sents[1:] + sents[:1])


def units(text: str) -> str | None:
    out = measure_regex.ms_to_s_text(text)
    if out == measure_regex.normalize(text):
        out = measure_regex.s_to_ms_text(text)
    return None if out == measure_regex.normalize(text) else out


def make_controls(cpos: str, seed: int) -> list[dict]:
    """Return [{control_type, text, kept, reason}] for one C+."""
    out = []
    ref = checker_a.parse(cpos)
    for ctype, fn in (("abbrev", lambda t: abbrev_swap(t)), ("reorder", lambda t: reorder(t, seed)), ("units", units)):
        txt = fn(cpos)
        if txt is None:
            continue
        p = checker_a.parse(txt)
        kept = p.canon() == ref.canon() and p.clean and txt != cpos
        out.append({"control_type": ctype, "text": txt, "kept": kept,
                    "reason": "" if kept else str(checker_a.diff(ref.canon(), p.canon()))})
    return out
