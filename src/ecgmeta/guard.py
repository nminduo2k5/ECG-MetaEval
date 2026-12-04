"""Enforcement of the three golden rules (mục 0.3).

1. No metric on held-out ECGs before the rules file is committed (git tag `rules-frozen`).
2. Tuning (prompts, rules, thresholds) only on dev ECG ∩ dev error types.
3. Raw outputs are always saved (see io_utils / metrics.runner).

Also: no change to ECGJudge prompts after tag `judge-frozen` (mục 8.3).
"""
from __future__ import annotations

import os
import subprocess

import pandas as pd

from .config import REPO_ROOT, error_split

RULES_TAG = "rules-frozen"
JUDGE_TAG = "judge-frozen"


class GoldenRuleViolation(RuntimeError):
    pass


def _git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, timeout=30)


def tag_exists(tag: str) -> bool:
    try:
        return _git("rev-parse", "-q", "--verify", f"refs/tags/{tag}").returncode == 0
    except Exception:
        return False


def _override() -> bool:
    # Only for unit tests on synthetic data. Never set this on the real data.
    return os.environ.get("ECGMETA_UNSAFE_SKIP_GUARD") == "1"


def assert_heldout_allowed(splits: pd.Series | list[str] | set[str], what: str = "metric") -> None:
    """Rule 1. Call before scoring anything; `splits` are the ECG splits of the rows."""
    values = set(pd.Series(list(splits)).dropna().astype(str))
    if "heldout" not in values:
        return
    if _override():
        return
    if not tag_exists(RULES_TAG):
        raise GoldenRuleViolation(
            f"Refusing to run {what} on held-out ECGs: git tag '{RULES_TAG}' does not exist. "
            "Commit RULES.md + splits/ + configs/ and tag them first (scripts/04_freeze_rules.py)."
        )
    # Files frozen at the tag must not be modified or deleted (new files, e.g. splits/eval5000.csv
    # created after ECGErr is built, are allowed).
    diff = _git("diff", "--name-only", "--diff-filter=MD", RULES_TAG, "--", "configs", "splits")
    changed = [x for x in diff.stdout.split() if x]
    if changed:
        raise GoldenRuleViolation(
            f"Files frozen at '{RULES_TAG}' have changed: {changed}. Revert, or record the change in "
            "RULES.md 'Sai lệch so với kế hoạch' with a new dated tag before scoring held-out data."
        )


def tuning_mask(df: pd.DataFrame) -> pd.Series:
    """Rule 2. Rows usable for tuning: ECG split == dev AND error type split == dev."""
    ecg_dev = df["split"].astype(str).eq("dev")
    if "error_split" in df.columns:
        err_dev = df["error_split"].astype(str).eq("dev")
    else:
        err_dev = df["error_type"].map(lambda t: error_split(t) if isinstance(t, str) else "dev").eq("dev")
    return ecg_dev & err_dev


def assert_tuning_only(df: pd.DataFrame, what: str = "tuning") -> None:
    bad = ~tuning_mask(df)
    if bad.any() and not _override():
        raise GoldenRuleViolation(
            f"{what}: {int(bad.sum())} rows are not dev-ECG ∩ dev-error-type. Tuning must use only those."
        )


def assert_judge_frozen() -> None:
    """Before held-out ECGJudge runs: prompts must equal the `judge-frozen` tag."""
    if _override():
        return
    if not tag_exists(JUDGE_TAG):
        raise GoldenRuleViolation(f"git tag '{JUDGE_TAG}' missing: freeze ECGJudge prompts first (mục 8.3).")
    diff = _git("diff", "--name-only", JUDGE_TAG, "--", "prompts/ecgjudge", "prompts/single_judge",
                "src/ecgmeta/judges")
    changed = [x for x in diff.stdout.split() if x]
    if changed:
        raise GoldenRuleViolation(f"ECGJudge files changed after '{JUDGE_TAG}': {changed}")
