"""Four-rung 'causally misleading' hierarchy. Spec §6.

(a) sign flip:        pooled-IV OR and causal OR on opposite sides of 1.0
(b) decision flip:    pooled-IV CI crosses null XOR causal CI crosses null
(c) CI non-overlap:   either point estimate falls outside the other's CI
(d) magnitude diverg: |log(pooled) - log(causal)| > threshold (default 0.10)

All four are computed per MA; (b) is the abstract headline.
"""


def sign_flip(pooled_or: float, causal_or: float) -> bool:
    if pooled_or == 1.0 or causal_or == 1.0:
        return False
    return (pooled_or - 1.0) * (causal_or - 1.0) < 0
