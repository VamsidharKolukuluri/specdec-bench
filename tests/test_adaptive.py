import math

import pytest

from specdec_bench.drafters import AcceptanceEstimator, choose_k, expected_tokens


def test_expected_tokens_closed_form():
    assert expected_tokens(0.0, 5) == 1.0
    assert expected_tokens(1.0, 4) == 5.0
    a, k = 0.6, 3
    assert math.isclose(expected_tokens(a, k), sum(a**i for i in range(k + 1)))


def test_choose_k_flat_cost_and_high_alpha_prefers_long_drafts():
    flat = [0.0] + [1.0] * 12
    assert choose_k(0.95, flat, 0.0, 1, 8) == 8


def test_choose_k_steep_cost_or_low_alpha_prefers_short_drafts():
    steep = [0.0] + [1.0 + 0.5 * L for L in range(1, 13)]
    assert choose_k(0.3, steep, 0.05, 1, 8) == 1
    assert choose_k(0.9, steep, 0.05, 1, 8) > choose_k(0.5, steep, 0.05, 1, 8)


def test_estimator_tracks_acceptance():
    e = AcceptanceEstimator(decay=1.0, prior=0.0)
    e.update(4, 4)  # 4 successes, no failure
    e.update(4, 1)  # 1 success, 1 failure
    assert e.alpha == pytest.approx(5 / 6)
    e2 = AcceptanceEstimator(decay=0.5)
    for _ in range(30):
        e2.update(4, 0)
    assert e2.alpha == pytest.approx(1 / 4)  # prior 1 vs. decayed failures -> 2
