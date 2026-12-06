"""Enforcement of the three golden rules (mục 0.3).

1. No metric on held-out ECGs before the rules file is committed (git tag `rules-frozen`).
2. Tuning (prompts, rules, thresholds) only on dev ECG ∩ dev error types.
3. Raw outputs are always saved (see io_utils / metrics.runner).

Also: no change to ECGJudge prompts after tag `judge-frozen` (mục 8.3), and the model-family rule of the rewriters
(proposal L393; `check_family_separation`).

Frozen files. At `rules-frozen`: RULES.md, configs/, splits/, the analysis code (src/ecgmeta/stats,
src/ecgmeta/experiments, judges/aggregate.py, ecgerr/consistency.py + levels.py) and the rubric prompts. A frozen
file may not be modified or deleted afterwards (new files are allowed, e.g. splits/eval5000.csv). The only way to
change one is a re-freeze: a row in RULES.md §16 that names a new dated tag `rules-frozen-YYYYMMDD`, committed and
tagged; the guard then compares against the newest such tag. `judge-frozen` works the same way.

Every check takes an optional `commit`: None checks the working tree of this repo, a sha checks that commit (used
when outputs computed on a Colab/Kaggle session at commit X are synced home)."""
from __future__ import annotations

import os
import re
import subprocess

import pandas as pd

from .config import REPO_ROOT, error_split

RULES_TAG = "rules-frozen"
JUDGE_TAG = "judge-frozen"

RULES_FROZEN_PATHS = (
    "RULES.md", "configs", "splits", "prompts/rubrics",
    "src/ecgmeta/stats", "src/ecgmeta/experiments", "src/ecgmeta/judges/aggregate.py",
    "src/ecgmeta/ecgerr/consistency.py", "src/ecgmeta/ecgerr/levels.py",
)
JUDGE_FROZEN_PATHS = ("prompts/ecgjudge", "prompts/single_judge", "src/ecgmeta/judges")


class GoldenRuleViolation(RuntimeError):
    pass


def _git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, timeout=30,
                          encoding="utf-8", errors="replace")


def tag_exists(tag: str) -> bool:
    try:
        return _git("rev-parse", "-q", "--verify", f"refs/tags/{tag}").returncode == 0
    except Exception:
        return False


def _override() -> bool:
    # Only for unit tests on synthetic data. Never set this on the real data (runtime records it in every manifest).
    return os.environ.get("ECGMETA_UNSAFE_SKIP_GUARD") == "1"


def is_ancestor(ancestor: str, commit: str | None = None) -> bool:
    """True when `ancestor` (tag or sha) is `commit` (default HEAD) or one of its ancestors."""
    return _git("merge-base", "--is-ancestor", f"{ancestor}^{{commit}}", commit or "HEAD").returncode == 0


def rules_section(text: str, number: int) -> str:
    """Body of '## <number>. ...' in RULES.md up to the next '## ' heading ('' when absent)."""
    m = re.search(rf"^## {number}\.[^\n]*\n(.*?)(?=^## |\Z)", text or "", flags=re.M | re.S)
    return m.group(1) if m else ""


def _rules_at(ref: str) -> str:
    out = _git("show", f"{ref}:RULES.md")
    return out.stdout if out.returncode == 0 else ""


def freeze_tags(base: str) -> list[str]:
    """`base` and its dated re-freeze tags `base-YYYYMMDD`, oldest first (only the tags that exist)."""
    out = _git("tag", "--list", base, f"{base}-*")
    tags = [t.strip() for t in out.stdout.split() if t.strip()]
    dated = sorted(t for t in tags if re.fullmatch(rf"{re.escape(base)}-\d{{8}}", t))
    return ([base] if base in tags else []) + dated


def active_freeze_tag(base: str, commit: str | None = None) -> str | None:
    """The newest freeze tag of `base` that `commit` (default HEAD) descends from, or None when `base` itself is
    missing or not an ancestor. A dated tag counts only when RULES.md at that tag names it in §16 (the re-freeze
    record); a dated tag without that row is refused instead of silently skipped."""
    tags = [t for t in freeze_tags(base) if is_ancestor(t, commit)]
    if base not in tags:
        return None
    latest = tags[-1]
    if latest != base and latest not in rules_section(_rules_at(latest), 16):
        raise GoldenRuleViolation(
            f"tag '{latest}' re-freezes '{base}' but RULES.md §16 at that tag has no row naming '{latest}': add the "
            "row (date, change, reason, effect), commit, and move the tag")
    return latest


def frozen_changes(tag: str, paths: tuple[str, ...], commit: str | None = None,
                   diff_filter: str | None = "MD") -> list[str]:
    """Frozen files modified or deleted between `tag` and `commit` (default: the working tree)."""
    args = ["diff", "--name-only"]
    if diff_filter:
        args.append(f"--diff-filter={diff_filter}")
    args.append(tag)
    if commit:
        args.append(commit)
    out = _git(*args, "--", *paths)
    if out.returncode != 0:
        raise GoldenRuleViolation(f"git diff against '{tag}' failed: {out.stderr.strip()}")
    return [x for x in out.stdout.splitlines() if x.strip()]


def assert_heldout_allowed(splits: pd.Series | list[str] | set[str], what: str = "metric",
                           commit: str | None = None) -> None:
    """Rule 1. Call before scoring anything; `splits` are the ECG splits of the rows. `commit`: check that commit
    instead of the working tree (outputs synced from a GPU session)."""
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
    tag = active_freeze_tag(RULES_TAG, commit)
    if tag is None:
        raise GoldenRuleViolation(
            f"Refusing to run {what} on held-out ECGs: {commit or 'HEAD'} does not descend from '{RULES_TAG}'.")
    changed = frozen_changes(tag, RULES_FROZEN_PATHS, commit)
    if changed:
        raise GoldenRuleViolation(
            f"Files frozen at '{tag}' have changed: {changed}. Revert, or record the change in RULES.md §16 "
            f"'Sai lệch so với kế hoạch' with a new dated tag ({RULES_TAG}-YYYYMMDD) before scoring held-out "
            "data."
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


def assert_judge_frozen(commit: str | None = None) -> None:
    """Before held-out ECGJudge runs: prompts and judge code must equal the `judge-frozen` tag (or its newest
    dated re-freeze), at `commit` or in the working tree."""
    if _override():
        return
    if not tag_exists(JUDGE_TAG):
        raise GoldenRuleViolation(f"git tag '{JUDGE_TAG}' missing: freeze ECGJudge prompts first (mục 8.3).")
    tag = active_freeze_tag(JUDGE_TAG, commit)
    if tag is None:
        raise GoldenRuleViolation(f"{commit or 'HEAD'} does not descend from '{JUDGE_TAG}'.")
    changed = frozen_changes(tag, JUDGE_FROZEN_PATHS, commit, diff_filter=None)
    if changed:
        raise GoldenRuleViolation(f"ECGJudge files changed after '{tag}': {changed}")


# ---------------------------------------------------------------- model families (proposal L393)
def llm_judge_families(mcfg: dict) -> dict[str, str]:
    """'<section>.<key>' -> family of every LLM judge: the judge backbones and the transfer metrics that run an
    LLM (GREEN, CRIMSON: `family` in configs/models.yaml)."""
    out = {f"judges.{k}": v["family"] for k, v in (mcfg.get("judges") or {}).items()
           if isinstance(v, dict) and v.get("family")}
    out.update({f"transfer_metrics.{k}": v["family"] for k, v in (mcfg.get("transfer_metrics") or {}).items()
                if isinstance(v, dict) and v.get("family")})
    return out


def check_family_separation(role: str, mcfg: dict | None = None, rules_text: str | None = None) -> list[dict]:
    """The rewriter `role` must differ in family from every LLM judge. A clash passes only through an entry of
    models.yaml `family_rule.exceptions` (rewriter, judge, rules_id) whose rules_id appears in RULES.md. Returns
    the exceptions used (to be logged); raises GoldenRuleViolation otherwise."""
    from .config import models

    mcfg = mcfg or models()
    fam = mcfg["rewriters"][role]["family"]
    clashes = sorted(k for k, f in llm_judge_families(mcfg).items() if f == fam)
    if not clashes:
        return []
    if rules_text is None:
        p = REPO_ROOT / "RULES.md"
        rules_text = p.read_text(encoding="utf-8") if p.exists() else ""
    excs = (mcfg.get("family_rule") or {}).get("exceptions") or []
    used, bad = [], []
    for judge in clashes:
        exc = next((e for e in excs if e.get("rewriter") == role and e.get("judge") == judge), None)
        rid = str((exc or {}).get("rules_id") or "")
        if exc is None:
            bad.append(f"{judge} (no family_rule.exceptions entry)")
        elif not rid or rid not in rules_text:
            bad.append(f"{judge} (exception rules_id {rid!r} not recorded in RULES.md)")
        else:
            used.append(dict(exc))
    if bad:
        raise GoldenRuleViolation(
            f"rewriter '{role}' ({fam}) shares its family with LLM judge(s): {', '.join(bad)}. Use another family, "
            "or record an advisor-approved exception in RULES.md and in configs/models.yaml family_rule.exceptions.")
    return used
