"""Tier (i) — pooled risk-difference via DerSimonian-Laird inverse-variance.

Spec §5 lower-bound comparator: RD is collapsible; pooled-IV RD recovers
average causal RD. Cross-validated against R `meta::metabin(sm='RD')`
in Task 11.
"""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy import stats

_EPS = 1e-10


@dataclass(frozen=True)
class RDPoolResult:
    rd: float
    se: float
    ci_low: float
    ci_high: float
    tau2: float
    q: float
    k: int


def _per_study_rd(rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    e_c = rows["Experimental.cases"].astype(float).to_numpy()
    e_n = rows["Experimental.N"].astype(float).to_numpy()
    c_c = rows["Control.cases"].astype(float).to_numpy()
    c_n = rows["Control.N"].astype(float).to_numpy()
    p_e = e_c / e_n
    p_c = c_c / c_n
    rd = p_e - p_c
    var = (p_e * (1 - p_e)) / e_n + (p_c * (1 - p_c)) / c_n
    return rd, var


def pool_rd(rows: pd.DataFrame, alpha: float = 0.05) -> RDPoolResult:
    valid = rows.dropna(subset=["Experimental.cases", "Experimental.N",
                                "Control.cases", "Control.N"])
    rd_i, v_i = _per_study_rd(valid)
    nz = v_i > 0
    rd_i, v_i = rd_i[nz], v_i[nz]
    k = len(rd_i)
    if k < 2:
        raise ValueError(f"pool_rd needs k>=2 after filtering; got k={k}")
    w_fe = 1.0 / v_i
    rd_fe = float(np.sum(w_fe * rd_i) / np.sum(w_fe))
    q = float(np.sum(w_fe * (rd_i - rd_fe) ** 2))
    df = k - 1
    c = float(np.sum(w_fe) - np.sum(w_fe ** 2) / np.sum(w_fe))
    tau2 = max(0.0, (q - df) / c) if c > 0 else 0.0
    w_re = 1.0 / (v_i + tau2)
    rd_re = float(np.sum(w_re * rd_i) / np.sum(w_re))
    se_re = float(np.sqrt(1.0 / np.sum(w_re)))
    z = stats.norm.ppf(1 - alpha / 2)
    return RDPoolResult(
        rd=rd_re, se=se_re,
        ci_low=rd_re - z * se_re, ci_high=rd_re + z * se_re,
        tau2=tau2, q=q, k=k,
    )


def implied_or_at_baseline(rd: float, baseline_risk: float) -> float:
    """Convert pooled RD to implied OR at the given baseline risk.

    Per lessons.md "logit(0)/logit(1)" — clamp probabilities into [eps, 1-eps].
    """
    p_c = min(max(baseline_risk, _EPS), 1 - _EPS)
    p_t = min(max(p_c + rd, _EPS), 1 - _EPS)
    return (p_t / (1 - p_t)) / (p_c / (1 - p_c))


def population_baseline_risk(rows: pd.DataFrame) -> float:
    """Mean of per-study control-arm risks."""
    valid = rows.dropna(subset=["Control.cases", "Control.N"])
    return float((valid["Control.cases"].astype(float) / valid["Control.N"].astype(float)).mean())


def pool_rd_with_or(rows: pd.DataFrame, alpha: float = 0.05) -> tuple[RDPoolResult, float, float, float]:
    """Returns (RDPoolResult, implied_or_at_pop_baseline, implied_or_low, implied_or_high)."""
    r = pool_rd(rows, alpha=alpha)
    p_c = population_baseline_risk(rows)
    return (r,
            implied_or_at_baseline(r.rd, p_c),
            implied_or_at_baseline(r.ci_low, p_c),
            implied_or_at_baseline(r.ci_high, p_c))
