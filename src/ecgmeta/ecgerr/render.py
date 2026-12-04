"""Step 3a (mục 5.3): template realization of a structured record.

render(struct, style_seed) -> English report.  R = render(s, A); C+ = render(s, B); C- = render(s', B).
C+ and C- share style B, so they differ only where the structure differs. Per-code synonym choice
and within-section order are keyed by (code, style_seed), never by position, so an unchanged
finding is rendered identically in C+ and C-."""
from __future__ import annotations

import zlib
from dataclasses import dataclass

from ..config import certainty_cfg, taxonomy
from .lexicon import Lexicon, get_lexicon

NEG_CUES = ["No", "No evidence of", "Absence of", "There is no"]
SECTION_ORDERS = [
    ["rhythm", "intervals", "axis", "conduction", "other", "negatives", "norm"],
    ["norm", "rhythm", "conduction", "other", "intervals", "axis", "negatives"],
    ["rhythm", "conduction", "other", "negatives", "intervals", "axis", "norm"],
]


def _h(*parts) -> int:
    return zlib.crc32("|".join(str(p) for p in parts).encode("utf-8"))


@dataclass(frozen=True)
class Style:
    seed: int
    order: int
    rhythm_hr: str        # at | comma | separate
    intervals: str        # long | short | separate
    axis_tpl: int
    join: str             # separate | comma
    neg_cue: int
    units: str = "ms"     # ms | s (unit control)
    abbrev: str = "mixed" # mixed | full | abbrev

    @classmethod
    def from_seed(cls, seed: int, **over) -> "Style":
        s = cls(
            seed=seed,
            order=_h("order", seed) % len(SECTION_ORDERS),
            rhythm_hr=["at", "comma", "separate"][_h("rhr", seed) % 3],
            intervals=["long", "short", "separate"][_h("int", seed) % 3],
            axis_tpl=_h("axis", seed) % 4,
            join=["separate", "comma"][_h("join", seed) % 2],
            neg_cue=_h("neg", seed) % len(NEG_CUES),
        )
        if over:
            s = cls(**{**s.__dict__, **over})
        return s


def _cap(s: str) -> str:
    return s[:1].upper() + s[1:] if s else s


def _groups() -> dict[str, set[str]]:
    g = taxonomy()["code_groups"]
    return {
        "conduction": set(g["bbb"]) | set(g["avb"]) | set(g["fascicular"]) | {"IVCD", "WPW", "LPR"},
        "rhythm": set(g["rhythm"]),
    }


def phrase_for(code: str, style: Style, lex: Lexicon) -> str:
    full, abbr = lex.full_phrases(code), lex.abbrevs(code)
    if style.abbrev == "full" or not abbr:
        pool = full
    elif style.abbrev == "abbrev":
        pool = abbr
    else:
        pool = full + abbr
    return pool[_h("code", code, style.seed) % len(pool)]


def _cue(certainty: str, style: Style) -> str:
    cues = certainty_cfg()["render_cues"][certainty]
    return cues[_h("cue", certainty, style.seed) % len(cues)]


def _finding_text(f: dict, style: Style, lex: Lexicon, cap: bool = True) -> str:
    code = f["code"]
    if f.get("negated"):
        negp = lex.neg_phrases(code)
        if negp and _h("negp", code, style.seed) % 2 == 0:
            return _cap(negp[_h("negpi", code, style.seed) % len(negp)])
        return f"{NEG_CUES[style.neg_cue]} {phrase_for(code, style, lex)}"
    cue = _cue(f.get("certainty", "definite"), style)
    p = phrase_for(code, style, lex)
    txt = f"{cue} {p}" if cue else p
    return _cap(txt) if cap else txt


def _fmt_t(v: int, style: Style) -> str:
    return f"{v / 1000:.3f} s" if style.units == "s" else f"{v} ms"


def _interval_sentences(meas: dict, style: Style) -> list[str]:
    order = [f for f in ("PR", "QRS", "QT", "QTc") if f in meas]
    if not order:
        return []
    if style.intervals == "long":
        names = {"PR": "PR interval", "QRS": "QRS duration", "QT": "QT interval", "QTc": "QTc"}
        return [", ".join(f"{names[f]} {_fmt_t(meas[f], style)}" for f in order) + "."]
    if style.intervals == "short":
        return [", ".join(f"{f} {_fmt_t(meas[f], style)}" for f in order) + "."]
    names = {"PR": "The PR interval is", "QRS": "The QRS duration is", "QT": "The QT interval is", "QTc": "The QTc is"}
    return [f"{names[f]} {_fmt_t(meas[f], style)}." for f in order]


AXIS_TPLS = ["Axis {a}°.", "QRS axis {a} degrees.", "Frontal plane axis {a}°.", "Electrical axis {a} degrees."]
HR_TPLS = ["Heart rate {v} bpm.", "Ventricular rate {v} bpm.", "Rate {v}/min.", "HR {v} bpm."]


def _order_key(code: str, style: Style) -> int:
    return _h("ord", code, style.seed)


def sentences(struct: dict, style: Style, lex: Lexicon | None = None, finding_text_fn=None) -> list[str]:
    """finding_text_fn(finding) -> full sentence or None. Used by the real-sentence bank: when
    given, every finding becomes its own sentence (bank text, or template text as fallback)."""
    lex = lex or get_lexicon()
    if finding_text_fn is not None:
        base = _finding_text

        def _ft(f, st, lx, cap=True):  # noqa: ANN001
            txt = finding_text_fn(f)
            return txt if txt else base(f, st, lx, cap=True)

        style = Style(**{**style.__dict__, "join": "separate", "rhythm_hr": "separate"})
        ftxt = _ft
    else:
        ftxt = _finding_text
    groups = _groups()
    meas = struct.get("meas", {})
    pos = [f for f in struct.get("findings", []) if not f.get("negated")]
    neg = [f for f in struct.get("findings", []) if f.get("negated")]
    rhythm = sorted([f for f in pos if f["code"] in groups["rhythm"]], key=lambda f: _order_key(f["code"], style))
    conduction = sorted([f for f in pos if f["code"] in groups["conduction"]], key=lambda f: _order_key(f["code"], style))
    norm = [f for f in pos if f["code"] == "NORM"]
    other = sorted(
        [f for f in pos if f["code"] not in groups["rhythm"] | groups["conduction"] | {"NORM"}],
        key=lambda f: _order_key(f["code"], style),
    )
    neg = sorted(neg, key=lambda f: _order_key(f["code"], style))

    sec: dict[str, list[str]] = {k: [] for k in SECTION_ORDERS[0]}
    hr_used = False
    if rhythm:
        if finding_text_fn is not None:
            rtxt = ". ".join(ftxt(f, style, lex).rstrip(".") for f in rhythm)
        else:
            rtxt = ", ".join([ftxt(rhythm[0], style, lex)] +
                             [ftxt(f, style, lex, cap=False) for f in rhythm[1:]])
        if "HR" in meas and style.rhythm_hr == "at":
            sec["rhythm"].append(f"{rtxt} at {meas['HR']} bpm.")
            hr_used = True
        elif "HR" in meas and style.rhythm_hr == "comma":
            sec["rhythm"].append(f"{rtxt}, heart rate {meas['HR']} bpm.")
            hr_used = True
        else:
            sec["rhythm"].append(f"{rtxt}.")
    if "HR" in meas and not hr_used:
        sec["rhythm"].append(HR_TPLS[_h("hr", style.seed) % len(HR_TPLS)].format(v=meas["HR"]))
    sec["intervals"] = _interval_sentences(meas, style)
    if "AXIS" in meas:
        sec["axis"].append(AXIS_TPLS[style.axis_tpl].format(a=meas["AXIS"]))

    def _pos_block(items: list[dict]) -> list[str]:
        if not items:
            return []
        if style.join == "comma" and len(items) > 1:
            txts = [ftxt(items[0], style, lex)] + [ftxt(f, style, lex, cap=False) for f in items[1:]]
            return [", ".join(txts) + "."]
        return [ftxt(f, style, lex) + "." for f in items]

    sec["conduction"] = _pos_block(conduction)
    sec["other"] = _pos_block(other)
    sec["negatives"] = [ftxt(f, style, lex) + "." for f in neg]
    sec["norm"] = [ftxt(f, style, lex) + "." for f in norm]
    out: list[str] = []
    for name in SECTION_ORDERS[style.order]:
        out.extend(sec[name])
    return out


def render(struct: dict, style: Style | int, lex: Lexicon | None = None) -> str:
    st = style if isinstance(style, Style) else Style.from_seed(int(style))
    return " ".join(sentences(struct, st, lex))


def render_pair_styles(struct: dict, seed_a: int, seed_b: int, lex: Lexicon | None = None,
                       max_tries: int = 20) -> tuple[Style, Style, str, str]:
    """Pick style B != A such that render(s,B) != render(s,A)."""
    sa = Style.from_seed(seed_a)
    r = render(struct, sa, lex)
    for k in range(max_tries):
        sb = Style.from_seed(seed_b + 7919 * k)
        if sb.seed == sa.seed:
            continue
        c = render(struct, sb, lex)
        if c != r:
            return sa, sb, r, c
    raise RuntimeError("could not find a distinct style B")
