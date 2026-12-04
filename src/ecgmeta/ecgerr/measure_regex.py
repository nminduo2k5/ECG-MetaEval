"""Regex extraction of measurements (PR, QRS, QT, QTc, AXIS, HR) from report text.

Accepts ms and s (0.096 s -> 96 ms). Shared by checker A and Struct-Rule (mục 5.4, 7)."""
from __future__ import annotations

import re
from dataclasses import dataclass

NUM = r"([+\-]?\d+(?:[.,]\d+)?)"
UNIT_T = r"(?:\s*(ms|msec|milliseconds?|s|secs?|seconds?)(?![A-Za-z]))?"
LINK = r"(?:[\s:=]*(?:interval|duration|width|of|is|was|measures?|measured\s+at|measuring|approximately|about|at|=|:)(?![A-Za-z]))*\s*[:=]?\s*"

_TIME_PATTERNS: dict[str, list[str]] = {
    "PR": [rf"(?<![A-Za-z])P[RQ](?![A-Za-z])(?!\s*(?:prolongation|segment)){LINK}{NUM}{UNIT_T}"],
    "QRS": [rf"(?<![A-Za-z])QRS(?![A-Za-z])(?!\s*(?:axis|voltage|complex|abnormal|morphology)){LINK}{NUM}{UNIT_T}"],
    "QTc": [
        rf"(?<![A-Za-z])QTc(?![A-Za-z]){LINK}{NUM}{UNIT_T}",
        rf"corrected\s+QT(?:\s+interval)?{LINK}{NUM}{UNIT_T}",
        rf"(?<![A-Za-z])QT\s+corrected{LINK}{NUM}{UNIT_T}",
    ],
    "QT": [rf"(?<![A-Za-z])(?<!corrected )QT(?![A-Za-z])(?!\s*(?:corrected|prolongation|/)){LINK}{NUM}{UNIT_T}"],
}
_QT_QTC_COMBINED = re.compile(r"(?<![A-Za-z])QT\s*/\s*QTc[:\s]*(\d+)\s*/\s*(\d+)\s*(ms)?", re.IGNORECASE)

_HR_PATTERNS = [
    rf"(?:heart\s+rate|ventricular\s+rate|(?<![A-Za-z])rate|(?<![A-Za-z])HR)(?![A-Za-z]){LINK}(\d{{2,3}})(?:\s*(?:bpm|/\s?min|beats\s+per\s+minute|beats/min|per\s+minute))?",
    r"(?<![\d.])(\d{2,3})\s*(?:bpm|beats\s+per\s+minute|beats/min|/\s?min)(?![A-Za-z])",
]
_AXIS_PATTERNS = [
    rf"(?:QRS\s+axis|frontal\s+(?:plane\s+)?axis|electrical\s+axis|cardiac\s+axis|(?<![A-Za-z])axis)(?![A-Za-z]){LINK}([+\-]?\d{{1,3}})\s*(?:°|degrees?|deg(?![A-Za-z]))?",
]

_COMPILED = {k: [re.compile(p, re.IGNORECASE) for p in v] for k, v in _TIME_PATTERNS.items()}
_HR = [re.compile(p, re.IGNORECASE) for p in _HR_PATTERNS]
_AXIS = [re.compile(p, re.IGNORECASE) for p in _AXIS_PATTERNS]


@dataclass(frozen=True)
class MeasMatch:
    field: str
    value: int
    start: int
    end: int
    unit: str


def normalize(text: str) -> str:
    """Length-preserving normalisation (unicode minus / dashes -> '-')."""
    return text.replace("−", "-").replace("–", "-").replace("—", "-")


def _to_ms(raw: str, unit: str | None) -> int:
    v = float(raw.replace(",", "."))
    unit = (unit or "").lower()
    if unit.startswith("s") and not unit.startswith("ms"):
        v *= 1000.0
    elif not unit and v < 3.0:
        v *= 1000.0  # bare seconds, e.g. "QRS 0.10"
    return int(round(v))


def extract(text: str) -> list[MeasMatch]:
    t = normalize(text)
    out: list[MeasMatch] = []
    taken: list[tuple[int, int]] = []

    def free(a: int, b: int) -> bool:
        return all(b <= s or a >= e for s, e in taken)

    for m in _QT_QTC_COMBINED.finditer(t):
        out.append(MeasMatch("QT", int(m.group(1)), m.start(), m.end(), "ms"))
        out.append(MeasMatch("QTc", int(m.group(2)), m.start(), m.end(), "ms"))
        taken.append((m.start(), m.end()))
    for field in ("QTc", "QT", "PR", "QRS"):
        for rx in _COMPILED[field]:
            for m in rx.finditer(t):
                if not free(m.start(), m.end()):
                    continue
                unit = m.group(2) if m.lastindex and m.lastindex >= 2 else None
                out.append(MeasMatch(field, _to_ms(m.group(1), unit), m.start(), m.end(), unit or ""))
                taken.append((m.start(), m.end()))
    for rx in _AXIS:
        for m in rx.finditer(t):
            if not free(m.start(), m.end()):
                continue
            out.append(MeasMatch("AXIS", int(m.group(1)), m.start(), m.end(), "deg"))
            taken.append((m.start(), m.end()))
    for rx in _HR:
        for m in rx.finditer(t):
            if not free(m.start(), m.end()):
                continue
            out.append(MeasMatch("HR", int(m.group(1)), m.start(), m.end(), "bpm"))
            taken.append((m.start(), m.end()))
    out.sort(key=lambda x: x.start)
    return out


def extract_dict(text: str) -> tuple[dict[str, int], list[str]]:
    """field -> value; second item lists fields reported with conflicting values."""
    vals: dict[str, int] = {}
    conflicts: list[str] = []
    for mm in extract(text):
        if mm.field in vals and vals[mm.field] != mm.value:
            conflicts.append(mm.field)
        vals.setdefault(mm.field, mm.value)
    return vals, sorted(set(conflicts))


def ms_to_s_text(text: str) -> str:
    """Unit control: 'QRS 96 ms' -> 'QRS 0.096 s' for PR/QRS/QT/QTc (mục 5.5)."""
    t = normalize(text)
    pieces, last = [], 0
    for mm in extract(t):
        if mm.field in ("PR", "QRS", "QT", "QTc") and mm.unit.lower() in ("ms", "msec", "millisecond", "milliseconds"):
            seg = t[mm.start:mm.end]
            seg2 = re.sub(r"(\d+)\s*(ms|msec|milliseconds?)\b", lambda m: f"{int(m.group(1)) / 1000:.3f} s", seg, count=1)
            pieces.append(t[last:mm.start])
            pieces.append(seg2)
            last = mm.end
    pieces.append(t[last:])
    return "".join(pieces)


def s_to_ms_text(text: str) -> str:
    t = normalize(text)
    return re.sub(r"(?<![\d.])(0[.,]\d{2,3})\s*(s|sec|seconds?)\b", lambda m: f"{_to_ms(m.group(1), 's')} ms", t)
