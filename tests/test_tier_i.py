import math
import numpy as np
import pandas as pd
from cora.tier_i import RDPoolResult, pool_rd


def _df(e_c, e_n, c_c, c_n):
    n = len(e_c)
    return pd.DataFrame({
        "Analysis.group": [1]*n, "Analysis.number": [1]*n, "Subgroup.number": [np.nan]*n,
        "Experimental.cases": e_c, "Experimental.N": e_n,
        "Control.cases": c_c, "Control.N": c_n,
        "Experimental.mean": [np.nan]*n, "Experimental.SD": [np.nan]*n,
        "Control.mean": [np.nan]*n, "Control.SD": [np.nan]*n,
    })


def test_pool_rd_returns_dataclass_with_required_fields():
    df = _df([10,12,8,15],[100,100,100,100],[20,22,18,25],[100,100,100,100])
    r = pool_rd(df)
    assert isinstance(r, RDPoolResult)
    assert -1.0 <= r.rd <= 1.0
    assert r.se > 0
    assert r.ci_low < r.rd < r.ci_high
    assert r.k == 4
    assert r.tau2 >= 0


def test_pool_rd_sign_correct_when_treatment_protects():
    df = _df([5,5,5,5],[100,100,100,100],[20,22,18,25],[100,100,100,100])
    r = pool_rd(df)
    assert r.rd < 0
    assert r.ci_high < 0


def test_implied_or_back_transform_known_case():
    from cora.tier_i import implied_or_at_baseline
    # baseline 0.20, RD = -0.10 → treated 0.10 → OR = (0.10/0.90)/(0.20/0.80)
    o = implied_or_at_baseline(rd=-0.10, baseline_risk=0.20)
    assert math.isclose(o, (0.10/0.90)/(0.20/0.80), rel_tol=1e-9)


def test_implied_or_clamps_treated_into_unit_interval():
    from cora.tier_i import implied_or_at_baseline
    o_lo = implied_or_at_baseline(rd=-0.30, baseline_risk=0.20)
    assert o_lo > 0
    o_hi = implied_or_at_baseline(rd=+0.85, baseline_risk=0.20)
    assert o_hi > 0 and not math.isinf(o_hi)
