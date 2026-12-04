"""Compiled SCP phrase matcher built from configs/scp_lexicon.yaml.

Matching rules: case-insensitive; whitespace or hyphen between words; optional plural -s/-es;
no match inside a longer word; at each position the longest phrase wins; scanning left to right
(leftmost match first)."""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

from ..config import lexicon as lexicon_cfg

_WORD_SPLIT = re.compile(r"[\s\-]+")


def _tokens(phrase: str) -> list[str]:
    return [t for t in _WORD_SPLIT.split(phrase.strip()) if t]


def _phrase_body(phrase: str) -> str:
    """Phrase regex without the leading word-boundary lookbehind."""
    body = r"[\s\-]+".join(re.escape(t) for t in _tokens(phrase))
    return rf"{body}(?:s|es)?(?![A-Za-z0-9])"


def phrase_to_regex(phrase: str) -> str:
    return rf"(?<![A-Za-z0-9]){_phrase_body(phrase)}"


def phrase_key(phrase: str) -> str:
    """Case / hyphen / spacing-insensitive key of a lexicon phrase."""
    return " ".join(_WORD_SPLIT.split(phrase.lower().strip()))


@dataclass(frozen=True)
class PhraseMatch:
    code: str
    start: int
    end: int
    form: str        # "phrase" | "abbrev" | "neg"
    surface: str
    phrase: str = ""  # the lexicon entry that matched


class Lexicon:
    def __init__(self, codes: dict | None = None) -> None:
        self.codes: dict[str, dict] = codes if codes is not None else lexicon_cfg()
        entries: list[tuple[str, str, str]] = []  # (phrase, code, form)
        for code, e in self.codes.items():
            for p in e.get("phrases", []):
                entries.append((str(p), code, "phrase"))
            for p in e.get("abbrev", []) or []:
                entries.append((str(p), code, "abbrev"))
            for p in e.get("neg_phrases", []) or []:
                entries.append((str(p), code, "neg"))
        # recognised by checker A, never written by templates / bank / controls (e.g. "normal sinus rhythm"
        # implies a rate of 60-100 that the record may not have)
        self.no_render: frozenset[str] = frozenset(
            phrase_key(str(p)) for e in self.codes.values() for p in (e.get("render_exclude") or []))
        for code, e in self.codes.items():
            own = {phrase_key(str(p)) for p in list(e.get("phrases", [])) + list(e.get("abbrev", []) or [])}
            bad = [p for p in (e.get("render_exclude") or []) if phrase_key(str(p)) not in own]
            if bad:
                raise ValueError(f"{code}: render_exclude {bad} is not one of its phrases / abbrev")
            if e.get("phrases") and not any(phrase_key(str(p)) not in self.no_render for p in e["phrases"]):
                raise ValueError(f"{code}: render_exclude leaves no phrase to write")
        seen: dict[str, tuple[str, str]] = {}
        for p, c, f in entries:
            key = phrase_key(p)
            if key in seen and seen[key][0] != c:
                raise ValueError(f"Phrase '{p}' maps to both {seen[key][0]} and {c}")
            seen[key] = (c, f)
        # longest first so that alternation prefers the longest phrase at a given position
        entries.sort(key=lambda x: (-len(x[0]), x[0]))
        self._entries = entries
        # Same language as one big alternation of phrase_to_regex(p), ~60x faster: the word-boundary
        # lookbehind is tested once per position, and a lookahead on the first character skips the
        # phrases that cannot start there. Order inside each group is the global order (longest first),
        # so the alternative chosen at a position is unchanged (checked on 5.6k texts, 03/12/2026).
        groups: dict[str, list[int]] = {}
        for i, (p, _, _) in enumerate(entries):
            toks = _tokens(p)
            if toks:
                groups.setdefault(toks[0][0].lower(), []).append(i)
        branches = []
        for ch, idx in groups.items():
            alts = "|".join(f"(?P<g{i}>{_phrase_body(entries[i][0])})" for i in idx)
            branches.append(f"(?={re.escape(ch)})(?:{alts})")
        self._regex = re.compile(r"(?<![A-Za-z0-9])(?:" + "|".join(branches) + ")", re.IGNORECASE)

    # ------------------------------------------------------------------ queries
    def find(self, text: str) -> list[PhraseMatch]:
        out = []
        for m in self._regex.finditer(text):
            gname = m.lastgroup
            assert gname is not None   # every alternative is a named group
            i = int(gname[1:])
            phrase, code, form = self._entries[i]
            out.append(PhraseMatch(code, m.start(), m.end(), form, m.group(0), phrase))
        return out

    def variants(self, code: str) -> list[str]:
        e = self.codes[code]
        return list(e.get("phrases", [])) + list(e.get("abbrev", []) or [])

    def full_phrases(self, code: str) -> list[str]:
        """Phrases text may be WRITTEN with (templates, controls): render_exclude removed."""
        return [p for p in self.codes[code].get("phrases", []) if phrase_key(str(p)) not in self.no_render]

    def abbrevs(self, code: str) -> list[str]:
        """Abbreviations text may be WRITTEN with: render_exclude removed."""
        return [p for p in self.codes[code].get("abbrev", []) or [] if phrase_key(str(p)) not in self.no_render]

    def renderable(self, surface: str) -> bool:
        """False if `surface` is matched by a render_exclude entry (text we never write ourselves)."""
        return all(phrase_key(m.phrase) not in self.no_render for m in self.find(surface))

    def neg_phrases(self, code: str) -> list[str]:
        return list(self.codes[code].get("neg_phrases", []) or [])

    def kind(self, code: str) -> str:
        return self.codes[code].get("kind", "diagnostic")

    def desc(self, code: str) -> str:
        return self.codes[code].get("desc", code)

    def __contains__(self, code: str) -> bool:
        return code in self.codes


@lru_cache(maxsize=1)
def get_lexicon() -> Lexicon:
    return Lexicon()
