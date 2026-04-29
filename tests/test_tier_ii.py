import math
import numpy as np
import pandas as pd
from cora.tier_ii import empirical_baseline_distribution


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
