"""Tier (ii) — g-formula on empirical baseline-risk distribution (PRIMARY).

Spec §5 Tier (ii). For each MA, the empirical baseline-risk distribution is
the per-study control-arm risks. We compute counterfactual treated-arm risks
under each study's observed effect, marginalise over the empirical
distribution, and back-transform to a population-average OR.

This is the comparator that Tier-(i) lower-bounds and Tier-(iii) upper-bounds.
"""
import numpy as np
import pandas as pd


def empirical_baseline_distribution(rows: pd.DataFrame) -> np.ndarray:
    """Return per-study control-arm baseline risks (cases/N), dropping NaN."""
    valid = rows.dropna(subset=["Control.cases", "Control.N"])
    return (valid["Control.cases"].astype(float) / valid["Control.N"].astype(float)).to_numpy()
