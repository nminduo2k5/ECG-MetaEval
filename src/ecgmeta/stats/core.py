"""Statistics (mục 10, đề cương 7.3): D_p, ties, FAR, bootstrap BY ECG (1.000 resamples), paired
bootstrap, Holm, TOST, Kendall tau-b, monotonicity, win rate, Wilson, Cohen kappa, Krippendorff alpha.

Bootstrap by ECG is implemented with multinomial resampling weights over ECGs, which is exactly
equivalent to concatenating resampled ECG groups but vectorised (same weights reused for paired tests)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

from ..config import thresholds


def _cfg():
    return thresholds()["decision"]


# ------------------------------------------------------------------ D_p
def win_vector(s_pos, s_neg) -> np.ndarray:
    s_pos, s_neg = np.asarray(s_pos, float), np.asarray(s_neg, float)
    return (s_pos > s_neg).astype(float) + 0.5 * (s_pos == s_neg)


def dp(s_pos, s_neg) -> tuple[float, float]:
    """D_p = share of triples with score(C+,R) > score(C-,R); ties count 0.5. Returns (D_p, tie rate)."""
    s_pos, s_neg = np.asarray(s_pos, float), np.asarray(s_neg, float)
    if len(s_pos) == 0:
        return float("nan"), float("nan")
    return float(win_vector(s_pos, s_neg).mean()), float((s_pos == s_neg).mean())


# ------------------------------------------------------------------ bootstrap by ECG
def bootstrap_weights(groups: np.ndarray, n: int | None = None, seed: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return (unique_groups, W) with W[b, g] = number of times group g is drawn in resample b."""
    n = n or int(_cfg()["bootstrap_n"])
    seed = int(_cfg()["bootstrap_seed"]) if seed is None else seed
    ug = np.unique(groups)
    rng = np.random.default_rng(seed)
    W = rng.multinomial(len(ug), np.full(len(ug), 1.0 / len(ug)), size=n).astype(float)
    return ug, W


def _group_sums(groups: np.ndarray, values: np.ndarray, ug: np.ndarray) -> np.ndarray:
    idx = np.searchsorted(ug, groups)
    return np.bincount(idx, weights=values, minlength=len(ug))


def ratio_bootstrap(groups, numer, denom=None, n=None, seed=None, ug_W=None) -> dict:
    """Bootstrap by group of sum(numer)/sum(denom) (denom defaults to 1 per row)."""
    groups = np.asarray(groups)
    numer = np.asarray(numer, float)
    denom = np.ones_like(numer) if denom is None else np.asarray(denom, float)
    ug, W = ug_W if ug_W is not None else bootstrap_weights(groups, n, seed)
    gn, gd = _group_sums(groups, numer, ug), _group_sums(groups, denom, ug)
    stats = (W @ gn) / np.maximum(W @ gd, 1e-12)
    point = numer.sum() / max(denom.sum(), 1e-12)
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return {"point": float(point), "lo": float(lo), "hi": float(hi), "boot": stats}


def dp_ci(df: pd.DataFrame, pos: str = "s_pos", neg: str = "s_neg", group: str = "ecg_id", **kw) -> dict:
    d = df.dropna(subset=[pos, neg])
    if d.empty:
        return {"dp": np.nan, "lo": np.nan, "hi": np.nan, "ties": np.nan, "n": 0, "n_ecg": 0}
    w = win_vector(d[pos], d[neg])
    r = ratio_bootstrap(d[group].to_numpy(), w, **kw)
    return {"dp": r["point"], "lo": r["lo"], "hi": r["hi"], "ties": float((d[pos] == d[neg]).mean()),
            "n": len(d), "n_ecg": d[group].nunique(), "boot": r["boot"]}


def bootstrap_by_ecg(df: pd.DataFrame, stat_fn, n: int = 1000, seed: int = 0):
    """Generic (slow) version from the plan: resample ECGs, recompute stat_fn on the concatenation."""
    rng = np.random.default_rng(seed)
    groups = {k: g for k, g in df.groupby("ecg_id")}
    ids = np.array(list(groups))
    stats = []
    for _ in range(n):
        pick = rng.choice(ids, size=len(ids), replace=True)
        stats.append(stat_fn(pd.concat([groups[i] for i in pick])))
    return np.percentile(stats, [2.5, 97.5]), np.array(stats)


def paired_dp_diff(df_a: pd.DataFrame, df_b: pd.DataFrame, key: str = "triple_id", group: str = "ecg_id",
                   n: int | None = None, seed: int | None = None, margin: float = 0.0) -> dict:
    """D_p(A) - D_p(B) on the SAME triples, same ECG resamples for both (paired bootstrap).
    p_one_sided = share of resamples with diff <= margin (H: diff > margin)."""
    m = df_a[[key, group, "s_pos", "s_neg"]].merge(df_b[[key, "s_pos", "s_neg"]], on=key, suffixes=("_a", "_b")).dropna()
    if m.empty:
        return {"diff": np.nan}
    wa, wb = win_vector(m["s_pos_a"], m["s_neg_a"]), win_vector(m["s_pos_b"], m["s_neg_b"])
    g = m[group].to_numpy()
    ug, W = bootstrap_weights(g, n, seed)
    ga, gb, gc = _group_sums(g, wa, ug), _group_sums(g, wb, ug), _group_sums(g, np.ones_like(wa), ug)
    da, db = (W @ ga) / (W @ gc), (W @ gb) / (W @ gc)
    diff = da - db
    point = wa.mean() - wb.mean()
    return {"diff": float(point), "lo": float(np.percentile(diff, 2.5)), "hi": float(np.percentile(diff, 97.5)),
            "lo90": float(np.percentile(diff, 5)), "hi90": float(np.percentile(diff, 95)),
            "p_one_sided": float(np.mean(diff <= margin)), "n": len(m), "n_ecg": len(ug), "boot": diff}


def holm(pvals: list[float], alpha: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    from statsmodels.stats.multitest import multipletests

    rej, p_adj, _, _ = multipletests(pvals, alpha=alpha, method="holm")
    return rej, p_adj


def tost_equivalent(boot_diff: np.ndarray, margin: float | None = None, ci: float | None = None) -> dict:
    """TOST via the (1-2a) CI: equivalent iff the 90% CI lies entirely inside [-margin, margin]."""
    margin = float(_cfg()["h7a_equivalence_margin"]) if margin is None else margin
    ci = float(_cfg()["tost_ci"]) if ci is None else ci
    a = (1 - ci) / 2 * 100
    lo, hi = np.percentile(boot_diff, [a, 100 - a])
    return {"lo": float(lo), "hi": float(hi), "margin": margin, "equivalent": bool(lo > -margin and hi < margin)}


# ------------------------------------------------------------------ FAR
def far_delta(drops_significant_dev: np.ndarray) -> float:
    """δ = fraction (0.5) x median drop that the metric gives significant errors on dev ECGs (RULES.md)."""
    frac = float(thresholds()["far"]["fraction_of_median_significant_drop"])
    d = np.asarray(drops_significant_dev, float)
    d = d[~np.isnan(d)]
    return float(frac * np.median(d)) if len(d) else float("nan")


def far_ci(df: pd.DataFrame, delta: float, pos: str = "s_pos", ctrl: str = "s_ctrl", group: str = "ecg_id", **kw) -> dict:
    """FAR = share of meaning-preserving pairs whose drop score(C+,R) - score(control,R) >= δ."""
    d = df.dropna(subset=[pos, ctrl])
    if d.empty or not np.isfinite(delta):
        return {"far": np.nan, "lo": np.nan, "hi": np.nan, "n": len(d), "delta": delta}
    fa = ((d[pos] - d[ctrl]) >= delta).astype(float) if delta > 0 else ((d[pos] - d[ctrl]) > 0).astype(float)
    r = ratio_bootstrap(d[group].to_numpy(), fa.to_numpy(), **kw)
    return {"far": r["point"], "lo": r["lo"], "hi": r["hi"], "n": len(d), "delta": delta, "boot": r["boot"]}


# ------------------------------------------------------------------ severity / monotonicity
def kendall_tau_b(x, y) -> tuple[float, float]:
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = ~(np.isnan(x) | np.isnan(y))
    if ok.sum() < 3:
        return float("nan"), float("nan")
    t = kendalltau(x[ok], y[ok], variant="b")
    return float(t.statistic if hasattr(t, "statistic") else t[0]), float(t.pvalue)


def monotonicity_violation(chain_scores: pd.DataFrame) -> dict:
    """chain_scores: one row per chain with columns s0 (C+), s1, s2[, s3]. Violation (strict) if the
    score does not strictly decrease at every added error; weak = only increases count."""
    cols = [c for c in ("s0", "s1", "s2", "s3") if c in chain_scores.columns]
    M = chain_scores[cols].to_numpy(float)
    strict, weak, n = [], [], 0
    for row in M:
        row = row[~np.isnan(row)]
        if len(row) < 3:
            continue
        n += 1
        diffs = np.diff(row)
        strict.append(bool(np.any(diffs >= 0)))
        weak.append(bool(np.any(diffs > 0)))
    return {"n": n, "violation_strict": float(np.mean(strict)) if n else np.nan,
            "violation_weak": float(np.mean(weak)) if n else np.nan}


# ------------------------------------------------------------------ E7 win rate
def win_rate(df: pd.DataFrame, real: str = "s_real", other: str = "s_other", group: str = "ecg_id", **kw) -> dict:
    d = df.dropna(subset=[real, other])
    w = win_vector(d[real], d[other])
    r = ratio_bootstrap(d[group].to_numpy(), w, **kw)
    return {"W": r["point"], "lo": r["lo"], "hi": r["hi"], "n": len(d), "ties": float((d[real] == d[other]).mean())}


# ------------------------------------------------------------------ agreement
def wilson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float, float]:
    from statsmodels.stats.proportion import proportion_confint

    if n == 0:
        return float("nan"), float("nan"), float("nan")
    lo, hi = proportion_confint(k, n, alpha=alpha, method="wilson")
    return k / n, float(lo), float(hi)


def cohen_kappa(a, b) -> float:
    from sklearn.metrics import cohen_kappa_score

    return float(cohen_kappa_score(a, b))


def krippendorff_alpha_interval(data: np.ndarray) -> float:
    """data: raters x units (np.nan = missing). Uses the `krippendorff` package if present."""
    data = np.asarray(data, float)
    try:
        import krippendorff

        return float(krippendorff.alpha(reliability_data=data, level_of_measurement="interval"))
    except ImportError:
        pass
    # fallback: interval alpha = 1 - D_o / D_e
    units = [u[~np.isnan(u)] for u in data.T]
    units = [u for u in units if len(u) >= 2]
    if not units:
        return float("nan")
    n = sum(len(u) for u in units)
    do = sum(((u[:, None] - u[None, :]) ** 2).sum() / (len(u) - 1) for u in units) / n
    allv = np.concatenate(units)
    de = ((allv[:, None] - allv[None, :]) ** 2).sum() / (n * (n - 1))
    return float(1 - do / de) if de > 0 else 1.0


@dataclass
class Decision:
    dp_ok: bool
    far_ok: bool

    @property
    def passes(self) -> bool:
        return self.dp_ok and self.far_ok


def decision(dp_value: float, far_value: float, dp_min: float | None = None) -> Decision:
    c = _cfg()
    return Decision(dp_value >= (c["dp_min"] if dp_min is None else dp_min), far_value <= c["far_max"])
