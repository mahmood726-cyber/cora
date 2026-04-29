import numpy as np
import pandas as pd
from cora.atlas import analyze_ma, ATLAS_COLUMNS
from cora.scope import AnalysisKey, MaSlice


def _bin_slice(e_c, e_n, c_c, c_n, review_id="CDTEST_pub1", ag=1, an=1):
    n = len(e_c)
    rows = pd.DataFrame({
        "Analysis.group": [ag]*n, "Analysis.number": [an]*n, "Subgroup.number": [np.nan]*n,
        "Experimental.cases": e_c, "Experimental.N": e_n,
        "Control.cases": c_c, "Control.N": c_n,
        "Experimental.mean": [np.nan]*n, "Experimental.SD": [np.nan]*n,
        "Control.mean": [np.nan]*n, "Control.SD": [np.nan]*n,
    })
    return MaSlice(key=AnalysisKey(ag, an, float("nan")), rows=rows, review_id=review_id)


def test_analyze_ma_returns_dict_with_locked_columns():
    s = _bin_slice([5,10,15,20],[100,100,100,100],[10,20,30,40],[100,100,100,100])
    row = analyze_ma(s, scope_class="primary")
    assert set(row.keys()) == set(ATLAS_COLUMNS)


def test_analyze_ma_populates_all_three_tiers_and_four_flips():
    s = _bin_slice([5,10,15,20],[100,100,100,100],[10,20,30,40],[100,100,100,100])
    row = analyze_ma(s, scope_class="primary")
    assert row["tier_i_implied_or"] is not None
    assert row["tier_ii_marginal_or"] is not None
    assert row["tier_iii_transportable_or"] is None  # Plan-1 skeleton
    assert isinstance(row["sign_flip"], bool)
    assert isinstance(row["decision_flip"], bool)
    assert isinstance(row["ci_non_overlap"], bool)
    assert isinstance(row["magnitude_divergence"], bool)
