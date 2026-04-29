import numpy as np
import pandas as pd
import pytest
from cora.scope import is_binary_ma, AnalysisKey


def _binary_rows(n=4):
    e_cases = [10, 12, 8, 15][:n]
    c_cases = [20, 22, 18, 25][:n]
    return pd.DataFrame({
        "Analysis.group": [1]*n, "Analysis.number": [1]*n, "Subgroup.number": [np.nan]*n,
        "Experimental.cases": e_cases, "Experimental.N": [100]*n,
        "Control.cases": c_cases, "Control.N": [100]*n,
        "Experimental.mean": [np.nan]*n, "Experimental.SD": [np.nan]*n,
        "Control.mean": [np.nan]*n, "Control.SD": [np.nan]*n,
    })


def _continuous_rows(n=4):
    return pd.DataFrame({
        "Analysis.group": [1]*n, "Analysis.number": [1]*n, "Subgroup.number": [np.nan]*n,
        "Experimental.cases": [np.nan]*n, "Experimental.N": [np.nan]*n,
        "Control.cases": [np.nan]*n, "Control.N": [np.nan]*n,
        "Experimental.mean": [1.1, 1.2, 0.9, 1.0], "Experimental.SD": [0.3]*n,
        "Control.mean": [1.5, 1.4, 1.6, 1.5], "Control.SD": [0.3]*n,
    })


def test_pure_binary_is_binary():
    assert is_binary_ma(_binary_rows()) is True


def test_pure_continuous_is_not_binary():
    assert is_binary_ma(_continuous_rows()) is False


def test_too_few_studies_is_not_binary():
    assert is_binary_ma(_binary_rows(n=2)) is False


def test_count_exceeds_n_is_rejected():
    df = _binary_rows()
    df.loc[0, "Experimental.cases"] = 999  # > N=100
    with pytest.raises(ValueError, match="cases > N"):
        is_binary_ma(df)
