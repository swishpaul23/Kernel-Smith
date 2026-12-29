import pytest

from kernelsmith.roofline import intensity, points, roof


def test_naive_reads_eight_bytes_for_every_two_flops():
    assert intensity("naive", (1024, 1024, 1024)) == pytest.approx(0.25, rel=0.01)


def test_shared_tiles_do_far_more_math_per_byte():
    # 2*T^3 flops for 2*T^2 floats read: T/4 = 8 flops per byte for T = 32
    assert intensity("shared", (1024, 1024, 1024)) == pytest.approx(8, rel=0.05)


def test_roof_is_the_lower_of_the_two_limits():
    assert roof(1, bandwidth=100, peak=1000) == 100
    assert roof(50, bandwidth=100, peak=1000) == 1000


def test_points_turn_time_into_flops_per_second():
    (name, _, gflops), = points({"naive": 2.0}, (1000, 1000, 1000))
    assert name == "naive" and gflops == pytest.approx(1000)  # 2e9 flops in 2 ms
