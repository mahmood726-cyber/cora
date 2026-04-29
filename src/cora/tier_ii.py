"""Tier (ii) — g-formula on empirical baseline-risk distribution (PRIMARY).

Spec §5 Tier (ii). For each MA, the empirical baseline-risk distribution is
the per-study control-arm risks. We compute counterfactual treated-arm risks
under each study's observed effect, marginalise over the empirical
distribution, and back-transform to a population-average OR.

This is the comparator that Tier-(i) lower-bounds and Tier-(iii) upper-bounds.
"""
import numpy as np
import pandas as pd
from scipy import stats


def empirical_baseline_distribution(rows: pd.DataFrame) -> np.ndarray:
    """Return per-study control-arm baseline risks (cases/N), dropping NaN."""
    valid = rows.dropna(subset=["Control.cases", "Control.N"])
    return (valid["Control.cases"].astype(float) / valid["Control.N"].astype(float)).to_numpy()


def per_study_log_or(rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Per-study log-OR + variance. Adds +0.5 to all four cells of a study
    iff any of its four cells is zero (per advanced-stats.md zero-cell rule)."""
    valid = rows.dropna(subset=["Experimental.cases", "Experimental.N",
                                "Control.cases", "Control.N"])
    a = valid["Experimental.cases"].astype(float).to_numpy()
    b = valid["Experimental.N"].astype(float).to_numpy() - a
    c = valid["Control.cases"].astype(float).to_numpy()
    d = valid["Control.N"].astype(float).to_numpy() - c
    has_zero = (a == 0) | (b == 0) | (c == 0) | (d == 0)
    a = np.where(has_zero, a + 0.5, a)
    b = np.where(has_zero, b + 0.5, b)
    c = np.where(has_zero, c + 0.5, c)
    d = np.where(has_zero, d + 0.5, d)
    log_or = np.log((a * d) / (b * c))
    var = 1/a + 1/b + 1/c + 1/d
    return log_or, var


def pool_log_or(rows: pd.DataFrame, alpha: float = 0.05) -> dict:
    """DL random-effects meta-analysis of log-OR.

    Returns dict with keys: log_or (pooled), se, ci_low, ci_high, tau2, q, k.
    """
    lor, v = per_study_log_or(rows)
    nz = v > 0
    lor, v = lor[nz], v[nz]
    k = len(lor)
    if k < 2:
        raise ValueError(f"pool_log_or needs k>=2; got k={k}")
    w_fe = 1.0 / v
    fe = float(np.sum(w_fe * lor) / np.sum(w_fe))
    q = float(np.sum(w_fe * (lor - fe) ** 2))
    df_ = k - 1
    c_ = float(np.sum(w_fe) - np.sum(w_fe ** 2) / np.sum(w_fe))
    tau2 = max(0.0, (q - df_) / c_) if c_ > 0 else 0.0
    w_re = 1.0 / (v + tau2)
    re = float(np.sum(w_re * lor) / np.sum(w_re))
    se = float(np.sqrt(1.0 / np.sum(w_re)))
    z = stats.norm.ppf(1 - alpha / 2)
    return {"log_or": re, "se": se, "ci_low": re - z*se, "ci_high": re + z*se,
            "tau2": tau2, "q": q, "k": k}
