"""Checker A (mục 5.4): rule-based, NO machine learning, independent of extractor B.

parse(text) -> Parse with
    codes : {code: (certainty, negated)}   certainty in {definite, probable, possible}
    meas  : {field: int}
Keep rules:
    C- kept  iff  diff(A(C+), A(C-)) == diff(canon(s_pos), canon(s_neg))   (exactly the injected change)
    C+ kept  iff  A(C+) == A(R)
    R  valid iff  A(R) == canon(s_pos)
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

from ..config import certainty_cfg
from . import measure_regex
from .lexicon import Lexicon, PhraseMatch, get_lexicon, phrase_key

NEG_PRE = ["no evidence of", "no signs of", "no sign of", "there is no", "there are no", "absence of",
           "negative for", "free of", "without", "not", "no"]
NEG_POST = ["not seen", "not present", "not identified", "not detected", "is absent", "are absent", "absent",
            "ruled out", "has been ruled out"]
# Post-position certainty cues must be multi-word: a bare "probable" after a finding is
# usually the pre-cue of the next finding ("sinus rhythm, probable AF").
CERT_POST = {"possible": ["cannot be excluded", "cannot be ruled out", "can not be excluded", "not excluded",
                          "is possible", "is questionable"],
             "probable": ["is likely", "is probable", "most likely", "very likely"]}
SCOPE_BREAK = re.compile(r"\b(but|however|although|though|except|apart from|whereas)\b", re.IGNORECASE)
SENT_BOUND = re.compile(r"[.;:!?](?=\s|$)|\n")
TOKEN = re.compile(r"[A-Za-z0-9°]+")

NEG_WINDOW = 5      # tokens between cue end and finding start (NegEx-style)
CERT_WINDOW = 3


def _cue_regex(cues: list[str]) -> re.Pattern:
    cues = sorted(set(cues), key=len, reverse=True)
    body = "|".join(r"[\s\-]+".join(re.escape(t) for t in c.split()) for c in cues)
    return re.compile(rf"(?<![A-Za-z0-9])(?:{body})(?![A-Za-z0-9])", re.IGNORECASE)


@lru_cache(maxsize=1)
def _cue_patterns() -> dict[str, re.Pattern]:
    det = certainty_cfg()["detect_cues"]
    return {
        "probable": _cue_regex(det["probable"]),
        "possible": _cue_regex(det["possible"]),
        "neg_pre": _cue_regex(NEG_PRE),
        "neg_post": _cue_regex(NEG_POST),
        "cert_post_possible": _cue_regex(CERT_POST["possible"]),
        "cert_post_probable": _cue_regex(CERT_POST["probable"]),
    }


@dataclass
class Finding:
    code: str
    certainty: str
    negated: bool
    start: int
    end: int
    form: str
    surface: str
    phrase: str = ""      # lexicon entry that matched


@dataclass
class Parse:
    codes: dict[str, tuple[str, bool]]
    meas: dict[str, int]
    findings: list[Finding] = field(default_factory=list)
    code_conflicts: list[str] = field(default_factory=list)
    meas_conflicts: list[str] = field(default_factory=list)

    def canon(self) -> dict[str, Any]:
        return {"codes": {k: [v[0], bool(v[1])] for k, v in sorted(self.codes.items())},
                "meas": dict(sorted(self.meas.items()))}

    @property
    def clean(self) -> bool:
        return not self.code_conflicts and not self.meas_conflicts

    def unrenderable(self, lex: Lexicon | None = None) -> set[str]:
        """render_exclude phrases used in the text (e.g. 'normal sinus rhythm': implies a rate of 60-100)."""
        lex = lex or get_lexicon()
        return {k for k in (phrase_key(f.phrase) for f in self.findings) if k in lex.no_render}


def _sentence_spans(text: str) -> list[tuple[int, int]]:
    spans, last = [], 0
    for m in SENT_BOUND.finditer(text):
        spans.append((last, m.end()))
        last = m.end()
    if last < len(text):
        spans.append((last, len(text)))
    return spans


def _ntokens(s: str) -> int:
    return len(TOKEN.findall(s))


def parse(text: str, lex: Lexicon | None = None) -> Parse:
    lex = lex or get_lexicon()
    t = measure_regex.normalize(text or "")
    pats = _cue_patterns()
    matches: list[PhraseMatch] = lex.find(t)
    finding_spans = [(m.start, m.end) for m in matches]

    def inside_findings(a: int, b: int) -> bool:
        return any(a >= s and b <= e for s, e in finding_spans)

    # certainty cue spans first (mask them so "cannot rule out" is not read as negation)
    cert_post: list[tuple[int, int, str]] = []
    for level in ("possible", "probable"):
        for m in pats[f"cert_post_{level}"].finditer(t):
            if not inside_findings(m.start(), m.end()):
                cert_post.append((m.start(), m.end(), level))
    cert_pre: list[tuple[int, int, str]] = []
    for level in ("possible", "probable"):
        for m in pats[level].finditer(t):
            span_used = any(m.start() >= a and m.end() <= b for a, b, _ in cert_pre + cert_post)
            if not inside_findings(m.start(), m.end()) and not span_used:
                cert_pre.append((m.start(), m.end(), level))
    masked = [(a, b) for a, b, _ in cert_pre + cert_post]

    def in_mask(a: int, b: int) -> bool:
        return any(a >= s and b <= e for s, e in masked) or inside_findings(a, b)

    neg_pre = [(m.start(), m.end()) for m in pats["neg_pre"].finditer(t) if not in_mask(m.start(), m.end())]
    neg_post = [(m.start(), m.end()) for m in pats["neg_post"].finditer(t) if not in_mask(m.start(), m.end())]

    sents = _sentence_spans(t)

    def sent_of(pos: int) -> tuple[int, int]:
        for a, b in sents:
            if a <= pos < b:
                return a, b
        return 0, len(t)

    findings: list[Finding] = []
    for idx, m in enumerate(matches):
        s0, s1 = sent_of(m.start)
        prev_end = max([matches[j].end for j in range(idx) if matches[j].end <= m.start and matches[j].end > s0] or [s0])
        next_start = min([matches[j].start for j in range(idx + 1, len(matches)) if matches[j].start < s1] or [s1])
        negated = m.form == "neg"
        if not negated:
            for a, b in neg_pre:
                if s0 <= a and b <= m.start:
                    between = t[b:m.start]
                    if _ntokens(between) <= NEG_WINDOW and not SCOPE_BREAK.search(between):
                        negated = True
                        break
        if not negated:
            for a, b in neg_post:
                if m.end <= a and b <= s1 and a < next_start:
                    between = t[m.end:a]
                    if _ntokens(between) <= 3 and not SCOPE_BREAK.search(between):
                        negated = True
                        break
        certainty = "definite"
        for a, b, level in sorted(cert_pre, key=lambda x: -x[0]):
            # only the first finding after the cue, same sentence, within window
            if s0 <= a and b <= m.start and a >= prev_end:
                if _ntokens(t[b:m.start]) <= CERT_WINDOW:
                    certainty = level
                    break
        if certainty == "definite":
            for a, b, level in sorted(cert_post, key=lambda x: x[0]):
                if m.end <= a and b <= s1 and a < next_start and _ntokens(t[m.end:a]) <= 3:
                    certainty = level
                    break
        findings.append(Finding(m.code, certainty, negated, m.start, m.end, m.form, m.surface, m.phrase))

    codes: dict[str, tuple[str, bool]] = {}
    conflicts: list[str] = []
    for f in findings:
        val = (f.certainty, f.negated)
        if f.code in codes and codes[f.code] != val:
            conflicts.append(f.code)
        codes.setdefault(f.code, val)
    meas, meas_conflicts = measure_regex.extract_dict(t)
    return Parse(codes, meas, findings, sorted(set(conflicts)), meas_conflicts)


def uncovered_tokens(text: str, p: Parse | None = None) -> list[str]:
    """Lower-case tokens of `text` that checker A does not account for: everything outside the finding spans
    and the certainty / negation cue spans. Measurement values are not removed (call it on text without
    measurements). Used by the sentence bank: a token checker A cannot read may carry a finding it cannot see."""
    t = measure_regex.normalize(text or "")
    p = p or parse(text)
    chars = list(t)
    for f in p.findings:
        chars[f.start:f.end] = " " * (f.end - f.start)
    rest = "".join(chars)
    for pat in _cue_patterns().values():
        rest = pat.sub(" ", rest)
    return [w.lower() for w in TOKEN.findall(rest)]


# ---------------------------------------------------------------------- canonical form + diff
def canon_struct(struct: dict) -> dict[str, Any]:
    """Canonical content of a structured record, in the same format as Parse.canon()."""
    codes = {}
    for f in struct.get("findings", []):
        codes[f["code"]] = [f.get("certainty", "definite"), bool(f.get("negated", False))]
    return {"codes": dict(sorted(codes.items())), "meas": dict(sorted((k, int(v)) for k, v in struct.get("meas", {}).items()))}


def diff(a: dict[str, Any], b: dict[str, Any]) -> list[tuple]:
    """Changes needed to go from canonical content a to b (sorted, hashable)."""
    out: list[tuple] = []
    ca, cb = a["codes"], b["codes"]
    for k in sorted(set(ca) | set(cb)):
        if k in ca and k not in cb:
            out.append(("code_removed", k, tuple(ca[k])))
        elif k in cb and k not in ca:
            out.append(("code_added", k, tuple(cb[k])))
        elif tuple(ca[k]) != tuple(cb[k]):
            out.append(("code_changed", k, tuple(ca[k]), tuple(cb[k])))
    ma, mb = a["meas"], b["meas"]
    for k in sorted(set(ma) | set(mb)):
        if k in ma and k not in mb:
            out.append(("meas_removed", k, ma[k]))
        elif k in mb and k not in ma:
            out.append(("meas_added", k, mb[k]))
        elif int(ma[k]) != int(mb[k]):
            out.append(("meas_changed", k, int(ma[k]), int(mb[k])))
    return out


@dataclass
class CheckResult:
    r_valid: bool
    pos_kept: bool
    neg_kept: bool
    reason: str
    parse_r: dict
    parse_pos: dict
    parse_neg: dict | None

    @property
    def kept(self) -> bool:
        return self.r_valid and self.pos_kept and self.neg_kept


def check_triple(R: str, Cpos: str, Cneg: str | None, s_pos: dict, s_neg: dict | None,
                 meas_only: bool = False) -> CheckResult:
    """Apply the keep rules. meas_only=True compares only measurements for R/C+ equality
    (MIMIC: free-text machine sentences have no SCP ground truth)."""
    pr, pp = parse(R), parse(Cpos)
    cr, cp = pr.canon(), pp.canon()
    expected_pos = canon_struct(s_pos)
    reasons = []
    if meas_only:
        r_valid = cr["meas"] == expected_pos["meas"] and pr.clean
        pos_kept = cp == cr and pp.clean
    else:
        r_valid = cr == expected_pos and pr.clean
        pos_kept = cp == cr and pp.clean
    if not r_valid:
        reasons.append(f"R_mismatch:{diff(expected_pos, cr)}")
    if not pos_kept:
        reasons.append(f"Cpos_vs_R:{diff(cr, cp)}")
    # a candidate may not bring in a render_exclude phrase R does not have (an LLM adding "normal" to
    # "sinus rhythm" at 54 bpm makes C+ contradict itself; templates / bank never write these phrases)
    in_r = pr.unrenderable()
    extra = pp.unrenderable() - in_r
    if extra:
        pos_kept = False
        reasons.append(f"Cpos_render_exclude:{sorted(extra)}")
    neg_kept, cn = True, None
    if Cneg is not None and s_neg is not None:
        pn = parse(Cneg)
        cn = pn.canon()
        got = diff(cp, cn)
        want = diff(expected_pos, canon_struct(s_neg))
        neg_kept = got == want and len(want) > 0 and pn.clean
        if not neg_kept:
            reasons.append(f"Cneg_diff:got={got} want={want}")
        extra = pn.unrenderable() - in_r
        if extra:
            neg_kept = False
            reasons.append(f"Cneg_render_exclude:{sorted(extra)}")
    return CheckResult(r_valid, pos_kept, neg_kept, " | ".join(reasons), cr, cp, cn)


def same_content(a: str, b: str) -> bool:
    pa, pb = parse(a), parse(b)
    return pa.canon() == pb.canon() and pa.clean and pb.clean
