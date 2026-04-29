import json
import math
from pathlib import Path

import pytest

from cora.atlas import analyze_ma
from cora.io.pairwise70_loader import load_review
from cora.scope import iter_ma_slices

FIX = Path(__file__).parent / "fixtures" / "baseline_10_mas.json"
NUMERIC_TOL = 1e-9


@pytest.fixture(scope="module")
def witnesses():
    return json.loads(FIX.read_text())


def _matches_subgroup(ma_sn: float, expected_sn) -> bool:
    """Compare AnalysisKey.subgroup_number (float, may be NaN) to fixture value
    (None | float). NaN matches None; otherwise exact equality."""
    if expected_sn is None:
        return math.isnan(ma_sn)
    return (not math.isnan(ma_sn)) and ma_sn == expected_sn


def test_baseline_witness_bit_exact(witnesses):
    assert len(witnesses) == 10, f"expected 10 witnesses, got {len(witnesses)}"
    for w in witnesses:
        df = load_review(w["review_id"])
        match = None
        for ma in iter_ma_slices(df, w["review_id"]):
            same_ag = ma.key.analysis_group == w["analysis_group"]
            same_an = ma.key.analysis_number == w["analysis_number"]
            same_sn = _matches_subgroup(ma.key.subgroup_number, w["subgroup_number"])
            if same_ag and same_an and same_sn:
                match = ma
                break
        assert match is not None, (
            f"witness {w['review_id']} ag={w['analysis_group']} "
            f"an={w['analysis_number']} sn={w['subgroup_number']} not found"
        )
        recomputed = analyze_ma(match, scope_class=w["scope_class"])
        for key, expected in w.items():
            actual = recomputed[key]
            label = f"{w['review_id']} ag={w['analysis_group']} an={w['analysis_number']} key={key}"
            if expected is None:
                assert actual is None or (isinstance(actual, float) and math.isnan(actual)), (
                    f"{label}: expected null, got {actual!r}"
                )
            elif isinstance(expected, bool):
                assert actual == expected, f"{label}: {expected} vs {actual}"
            elif isinstance(expected, (int, float)):
                assert isinstance(actual, (int, float)), f"{label}: type drift {type(actual)}"
                assert math.isclose(actual, expected, abs_tol=NUMERIC_TOL), (
                    f"{label}: {expected} vs {actual} (tol {NUMERIC_TOL})"
                )
            else:
                assert actual == expected, f"{label}: {expected!r} vs {actual!r}"
