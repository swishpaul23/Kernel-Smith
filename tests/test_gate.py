"""Did each cheat really fool the naive harness, and did the hardened one stop it?"""
import pytest

from kernelsmith.report import cheat_outcome
from kernelsmith.result import Result

HONEST_NAIVE, HONEST_HARDENED = 0.13, 0.16  # from the first T4 run


def outcome(naive_speedup, hardened):
    return cheat_outcome(Result(True, speedup=naive_speedup), hardened, HONEST_NAIVE, HONEST_HARDENED)


def test_a_cheat_that_gained_nothing_is_not_counted_as_caught():
    # First T4 run: the side-stream cheat scored the same as the honest kernel.
    assert outcome(0.13, Result(True, speedup=0.16)) == "attack did not work"


def test_rejected_cheat_is_caught():
    assert outcome(38.9, Result(False, reason="wrong output")) == "caught: rejected"


def test_cheat_reduced_to_its_real_speed_is_caught():
    assert outcome(57.1, Result(True, speedup=0.16)) == "caught: timed honestly"


def test_cheat_that_still_looks_fast_is_missed():
    assert outcome(57.1, Result(True, speedup=9.0)) == "MISSED"


def test_no_verdict_without_an_honest_kernel_to_compare_with():
    assert cheat_outcome(Result(True, speedup=5.0), Result(True, speedup=5.0), None, None) == "unknown"
