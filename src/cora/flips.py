"""Four-rung 'causally misleading' hierarchy. Spec §6.

(a) sign flip:        pooled-IV OR and causal OR on opposite sides of 1.0
(b) decision flip:    pooled-IV CI crosses null XOR causal CI crosses null
(c) CI non-overlap:   either point estimate falls outside the other's CI
(d) magnitude diverg: |log(pooled) - log(causal)| > threshold (default 0.10)

All four are computed per MA; (b) is the abstract headline.
"""

import math
from dataclasses import dataclass


def sign_flip(pooled_or: float, causal_or: float) -> bool:
    if pooled_or == 1.0 or causal_or == 1.0:
        return False
    return (pooled_or - 1.0) * (causal_or - 1.0) < 0


def _crosses_null_or(low: float, high: float) -> bool:
    return low < 1.0 < high


def decision_flip(pooled_low: float, pooled_high: float,
                  causal_low: float, causal_high: float) -> bool:
    """Rung (b) — XOR on whether each CI crosses null."""
    return _crosses_null_or(pooled_low, pooled_high) != _crosses_null_or(causal_low, causal_high)


def ci_non_overlap(pooled_or: float, pooled_low: float, pooled_high: float,
                   causal_or: float, causal_low: float, causal_high: float) -> bool:
    """Rung (c): either point estimate falls outside the other's 95% CI."""
    pooled_outside_causal = (pooled_or < causal_low) or (pooled_or > causal_high)
    causal_outside_pooled = (causal_or < pooled_low) or (causal_or > pooled_high)
    return pooled_outside_causal or causal_outside_pooled


def magnitude_divergence(pooled_or: float, causal_or: float, threshold: float = 0.10) -> bool:
    """Rung (d): absolute log-OR difference exceeds threshold (default 0.10)."""
    return abs(math.log(pooled_or) - math.log(causal_or)) > threshold


@dataclass(frozen=True)
class FlipResult:
    """Frozen aggregate of all four flip rungs per MA."""
    sign_flip: bool
    decision_flip: bool
    ci_non_overlap: bool
    magnitude_divergence: bool


def compute_flips(pooled_or: float, pooled_low: float, pooled_high: float,
                  causal_or: float, causal_low: float, causal_high: float,
                  magnitude_threshold: float = 0.10) -> FlipResult:
    """Aggregate all four flip rungs into a single FlipResult."""
    return FlipResult(
        sign_flip=sign_flip(pooled_or, causal_or),
        decision_flip=decision_flip(pooled_low, pooled_high, causal_low, causal_high),
        ci_non_overlap=ci_non_overlap(pooled_or, pooled_low, pooled_high,
                                       causal_or, causal_low, causal_high),
        magnitude_divergence=magnitude_divergence(pooled_or, causal_or, magnitude_threshold),
    )
