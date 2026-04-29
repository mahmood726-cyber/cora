import math
import numpy as np
import pandas as pd
from cora.tier_ii import empirical_baseline_distribution, per_study_log_or, pool_log_or


def _bin(e_c, e_n, c_c, c_n):
    n = len(e_c)
    return pd.DataFrame({
        "Analysis.group": [1]*n, "Analysis.number": [1]*n, "Subgroup.number": [np.nan]*n,
        "Experimental.cases": e_c, "Experimental.N": e_n,
        "Control.cases": c_c, "Control.N": c_n,
        "Experimental.mean": [np.nan]*n, "Experimental.SD": [np.nan]*n,
        "Control.mean": [np.nan]*n, "Control.SD": [np.nan]*n,
    })


def test_empirical_baseline_distribution_returns_per_study_risks():
    df = _bin([5,10,15],[100,100,100],[10,20,30],[100,100,100])
    risks = empirical_baseline_distribution(df)
    assert list(risks) == [0.10, 0.20, 0.30]


def test_empirical_baseline_distribution_drops_invalid_rows():
    df = _bin([5,10,15],[100,100,100],[10,20,30],[100,100,100])
    df.loc[1, "Control.N"] = np.nan
    risks = empirical_baseline_distribution(df)
    assert list(risks) == [0.10, 0.30]


def test_per_study_log_or_zero_cell_correction_only_when_zero():
    df = _bin([0, 5], [100, 100], [10, 10], [100, 100])
    lor, var = per_study_log_or(df)
    assert not math.isnan(lor[0])  # row 0 has zero → continuity-corrected
    p_e, p_c = 5/100, 10/100  # row 1 has no zero → exact log-OR
    expected = math.log((p_e/(1-p_e)) / (p_c/(1-p_c)))
    assert math.isclose(lor[1], expected, abs_tol=1e-9)


def test_pool_log_or_basic_dl():
    df = _bin([5,10,15,20],[100,100,100,100],[10,20,30,40],[100,100,100,100])
    p = pool_log_or(df)
    assert p["log_or"] < 0  # treatment lowers risk
    assert p["k"] == 4
    assert p["tau2"] >= 0


def test_gformula_marginal_or_basic():
    from cora.tier_ii import gformula_marginal_or
    df = _bin([5,10,15,20],[100,100,100,100],[10,20,30,40],[100,100,100,100])
    res = gformula_marginal_or(df)
    assert res["marginal_or"] < 1.0
    assert 0 < res["marginal_p_c"] < 1
    assert 0 < res["marginal_p_t"] < 1
    assert res["log_or_pooled"] < 0


def test_gformula_marginal_or_recovers_per_study_or_when_baseline_uniform():
    from cora.tier_ii import gformula_marginal_or
    # All studies share baseline → marginal OR ≈ exp(pooled log_or)
    df = _bin([5,5,5,5],[100,100,100,100],[10,10,10,10],[100,100,100,100])
    res = gformula_marginal_or(df)
    expected_or = (5/95) / (10/90)
    assert math.isclose(res["marginal_or"], expected_or, rel_tol=1e-3)


def test_bootstrap_ci_brackets_point_and_is_seed_stable():
    from cora.tier_ii import gformula_marginal_or_with_ci
    df = _bin([5,10,15,20],[100,100,100,100],[10,20,30,40],[100,100,100,100])
    a = gformula_marginal_or_with_ci(df, n_boot=2000, seed=42)
    b = gformula_marginal_or_with_ci(df, n_boot=2000, seed=42)
    assert a["ci_low"] < a["marginal_or"] < a["ci_high"]
    assert math.isclose(a["ci_low"], b["ci_low"], abs_tol=1e-12)
    assert math.isclose(a["ci_high"], b["ci_high"], abs_tol=1e-12)
