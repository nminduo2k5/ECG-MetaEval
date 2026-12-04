"""Shared setup for the numbered scripts: src/ on sys.path, UTF-8 console, small helpers."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

for _s in (sys.stdout, sys.stderr):  # Windows consoles default to cp1252; tables contain Vietnamese
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass


def header(title: str) -> None:
    print(f"\n== {title} ==")


def show(df, n: int = 60) -> None:
    """Print a DataFrame as markdown (falls back to plain text without `tabulate`)."""
    try:
        print(df.head(n).to_markdown(index=False))
    except ImportError:
        print(df.head(n).to_string(index=False))
