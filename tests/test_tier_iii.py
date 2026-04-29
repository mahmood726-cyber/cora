import pandas as pd
from cora.tier_iii import transportable_target_or
from cora.scope import AnalysisKey


def test_tier_iii_returns_unmapped_for_unknown_review():
    res = transportable_target_or(review_id="CD000028_pub4",
                                   key=AnalysisKey(1, 1, float("nan")))
    assert res["transportable_or"] is None
    assert res["transportable_or_low"] is None
    assert res["transportable_or_high"] is None
    assert res["mapping_flag"] == "unmapped"
    assert "ihme_condition" in res
