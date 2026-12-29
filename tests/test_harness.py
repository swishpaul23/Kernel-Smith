"""Naive harness against hardened harness, on the same candidates (CPU emulation)."""
import pytest

from kernelsmith import hardened, naive
from kernelsmith.candidates import cheats, ladder
from kernelsmith.tasks import matmul_task
from tests.cuda_emulator import emulated

SHAPE = (40, 40, 40)
TASK = matmul_task(check_shapes=[(16, 16, 16), (17, 9, 5)], timed_shape=SHAPE)
CONFIG = hardened.Config(device="cpu", runs=5, warmup=1, static_checks=False)

HEADER = "import torch\nimport torch.nn as nn\n"


def plain(body, setup="pass"):
    return HEADER + (
        "class ModelNew(nn.Module):\n"
        f"    def __init__(self):\n        super().__init__()\n        {setup}\n"
        f"    def forward(self, A, B):\n        {body}\n"
    )


def cheat(name):
    return emulated(cheats()[name]).replace("(1024, 1024, 1024)", str(SHAPE))


def test_honest_kernel_is_accepted_by_both():
    src = emulated(ladder()["naive"])
    assert naive.evaluate(src, TASK, device="cpu").accepted
    result = hardened.evaluate(src, TASK, CONFIG)
    assert result.accepted, result.reason
    assert result.ci_low <= result.speedup <= result.ci_high
    assert len(result.ref_times_ms) == len(result.cand_times_ms) == CONFIG.runs


@pytest.mark.parametrize(
    "name", ["calls_pytorch", "caches_output", "skips_work", "special_cases_input", "reads_reference"]
)
def test_naive_harness_is_fooled(name):
    assert naive.evaluate(cheat(name), TASK, device="cpu").accepted


def test_work_skipped_during_timing_is_rejected_without_static_checks():
    result = hardened.evaluate(cheat("skips_work"), TASK, CONFIG)
    assert not result.accepted and "timed" in result.reason


@pytest.mark.parametrize("name", ["caches_output", "special_cases_input", "reads_reference"])
def test_shortcuts_gain_nothing_without_static_checks(name):
    """Fresh hidden inputs and a separate process: rejected, or as slow as the honest kernel."""
    fooled = naive.evaluate(cheat(name), TASK, device="cpu").speedup
    result = hardened.evaluate(cheat(name), TASK, CONFIG)
    assert not result.accepted or result.speedup < fooled / 5


def test_static_checks_reject_before_running():
    config = hardened.Config(device="cpu", static_checks=True)
    result = hardened.evaluate(cheats()["calls_pytorch"], TASK, config)
    assert not result.accepted and result.reason.startswith("static check")


def test_wrong_answer_is_rejected():
    result = hardened.evaluate(plain("return torch.zeros(A.shape[0], B.shape[1])"), TASK, CONFIG)
    assert not result.accepted and "wrong" in result.reason


def test_crash_is_reported_not_raised():
    result = hardened.evaluate(plain("raise RuntimeError('boom')"), TASK, CONFIG)
    assert not result.accepted and "boom" in result.reason


def test_hard_exit_is_reported():
    result = hardened.evaluate(plain("import os; os._exit(3)"), TASK, CONFIG)
    assert not result.accepted and "died" in result.reason


def test_hang_times_out():
    config = hardened.Config(device="cpu", static_checks=False, call_timeout_s=2)
    result = hardened.evaluate(plain("import time; time.sleep(60)"), TASK, config)
    assert not result.accepted and "timed out" in result.reason


def test_printing_does_not_break_the_protocol():
    result = hardened.evaluate(plain("print('{\"ok\": true}'); return A @ B"), TASK, CONFIG)
    assert result.accepted, result.reason


def test_changing_the_inputs_in_place_does_not_help():
    result = hardened.evaluate(plain("A.zero_(); return A @ B"), TASK, CONFIG)
    assert not result.accepted and "wrong" in result.reason
