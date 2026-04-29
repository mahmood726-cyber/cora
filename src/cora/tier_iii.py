"""Tier (iii) — transportable target-population ATE.

Spec §5 upper-bound comparator. Plan 1 ships this as a SKELETON: every MA
returns `mapping_flag='unmapped'` and `transportable_or=None`. Plan 2 wires
the IHME baseline-risk lookup table at D:/Projects/ihme-data-lakehouse and
replaces None with real numbers without changing the return schema.
"""
from .scope import AnalysisKey


def transportable_target_or(review_id: str, key: AnalysisKey) -> dict:
    """Return Tier-(iii) result for (review, MA-key). Plan-1 returns null
    transport with `mapping_flag='unmapped'` for every input — by design."""
    return {
        "transportable_or": None,
        "transportable_or_low": None,
        "transportable_or_high": None,
        "mapping_flag": "unmapped",  # Plan-2 replaces with 'mapped'|'ambiguous'|'unmapped'
        "ihme_condition": None,
    }
