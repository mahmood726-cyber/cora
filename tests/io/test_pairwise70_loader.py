import pandas as pd
from cora.io.pairwise70_loader import list_review_ids, load_review

REQUIRED_COLS = {
    "Analysis.group", "Analysis.number", "Analysis.name",
    "Subgroup.number", "Study", "Study.year",
    "Experimental.cases", "Experimental.N",
    "Control.cases", "Control.N",
    "GIV.Mean", "GIV.SE",
    "Experimental.mean", "Experimental.SD",
    "Control.mean", "Control.SD",
}


def test_list_review_ids_returns_at_least_100():
    ids = list_review_ids()
    assert len(ids) >= 100, f"expected >=100 review ids, got {len(ids)}"
    # Cochrane IDs are CDXXXXXX_pubN
    assert all(i.startswith("CD") and "_pub" in i for i in ids[:5])


def test_load_review_returns_dataframe_with_required_cols():
    df = load_review("CD000028_pub4")
    assert isinstance(df, pd.DataFrame)
    missing = REQUIRED_COLS - set(df.columns)
    assert not missing, f"missing columns: {missing}"
    assert len(df) > 0
