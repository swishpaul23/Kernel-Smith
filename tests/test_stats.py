import pytest

from kernelsmith.stats import median, speedup_with_ci


def test_median_ignores_one_outlier():
    assert median([1.0, 1.0, 1.0, 1.0, 900.0]) == 1.0


def test_speedup_is_reference_over_candidate():
    speedup, low, high = speedup_with_ci([4.0] * 10, [2.0] * 10)
    assert (speedup, low, high) == (2.0, 2.0, 2.0)


def test_interval_contains_the_estimate_and_widens_with_noise():
    ref = [4.0] * 10
    calm = speedup_with_ci(ref, [2.0, 2.01] * 5)
    noisy = speedup_with_ci(ref, [1.0, 3.0] * 5)
    for s, low, high in (calm, noisy):
        assert low <= s <= high
    assert noisy[2] - noisy[1] > calm[2] - calm[1]


def test_interval_is_reproducible():
    ref, cand = [4.0, 4.1, 3.9, 4.2], [2.0, 2.2, 1.9, 2.1]
    assert speedup_with_ci(ref, cand) == speedup_with_ci(ref, cand)


def test_mismatched_lengths_are_an_error():
    with pytest.raises(ValueError):
        speedup_with_ci([1.0], [1.0, 2.0])
