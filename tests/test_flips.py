from cora.flips import sign_flip


def test_sign_flip_when_directions_opposite():
    assert sign_flip(pooled_or=0.7, causal_or=1.2) is True
    assert sign_flip(pooled_or=1.5, causal_or=0.8) is True


def test_no_sign_flip_when_same_side_of_one():
    assert sign_flip(pooled_or=0.7, causal_or=0.9) is False
    assert sign_flip(pooled_or=1.3, causal_or=1.1) is False


def test_sign_flip_at_exact_one_is_false():
    assert sign_flip(pooled_or=1.0, causal_or=0.7) is False
    assert sign_flip(pooled_or=1.2, causal_or=1.0) is False
