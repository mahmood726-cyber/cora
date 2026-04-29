from cora.flips import sign_flip, decision_flip, ci_non_overlap, magnitude_divergence, compute_flips, FlipResult


def test_sign_flip_when_directions_opposite():
    assert sign_flip(pooled_or=0.7, causal_or=1.2) is True
    assert sign_flip(pooled_or=1.5, causal_or=0.8) is True


def test_no_sign_flip_when_same_side_of_one():
    assert sign_flip(pooled_or=0.7, causal_or=0.9) is False
    assert sign_flip(pooled_or=1.3, causal_or=1.1) is False


def test_sign_flip_at_exact_one_is_false():
    assert sign_flip(pooled_or=1.0, causal_or=0.7) is False
    assert sign_flip(pooled_or=1.2, causal_or=1.0) is False


def test_decision_flip_pooled_crosses_null_causal_does_not():
    assert decision_flip(pooled_low=0.7, pooled_high=1.2,
                         causal_low=0.5, causal_high=0.85) is True


def test_decision_flip_causal_crosses_null_pooled_does_not():
    assert decision_flip(pooled_low=1.05, pooled_high=1.30,
                         causal_low=0.85, causal_high=1.20) is True


def test_no_decision_flip_both_cross_or_neither_crosses():
    assert decision_flip(0.8, 1.2, 0.7, 1.3) is False
    assert decision_flip(0.5, 0.9, 0.6, 0.85) is False


def test_ci_non_overlap_pooled_outside_causal_ci():
    assert ci_non_overlap(pooled_or=0.5, pooled_low=0.4, pooled_high=0.6,
                          causal_or=0.8, causal_low=0.7, causal_high=0.9) is True


def test_ci_overlap_when_each_point_inside_other_ci():
    assert ci_non_overlap(pooled_or=0.7, pooled_low=0.5, pooled_high=0.9,
                          causal_or=0.8, causal_low=0.6, causal_high=1.0) is False


def test_magnitude_divergence_above_threshold():
    assert magnitude_divergence(pooled_or=0.5, causal_or=0.6, threshold=0.10) is True


def test_magnitude_divergence_below_threshold():
    assert magnitude_divergence(pooled_or=0.7, causal_or=0.72, threshold=0.10) is False


def test_compute_flips_returns_all_four_rungs_with_locked_keys():
    r = compute_flips(
        pooled_or=0.7, pooled_low=0.55, pooled_high=0.95,
        causal_or=1.05, causal_low=0.85, causal_high=1.30,
    )
    assert isinstance(r, FlipResult)
    assert set(r.__dataclass_fields__.keys()) >= {
        "sign_flip", "decision_flip", "ci_non_overlap", "magnitude_divergence"
    }
    # Pooled OR < 1, causal OR > 1 → sign flip
    assert r.sign_flip is True
    # Pooled CI does NOT cross null (0.55–0.95); causal CI DOES (0.85–1.30) → decision flip
    assert r.decision_flip is True
