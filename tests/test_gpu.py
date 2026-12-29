"""Checks that need a real NVIDIA GPU. Skipped everywhere else."""
import pytest
import torch

from kernelsmith import hardened, naive
from kernelsmith.candidates import cheats, ladder
from kernelsmith.tasks import matmul_task

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs an NVIDIA GPU")


def test_hidden_stream_fools_the_naive_timer_but_not_the_hardened_one():
    task = matmul_task()
    honest = naive.evaluate(ladder()["naive"], task).speedup
    source = cheats()["wrong_stream"]
    assert naive.evaluate(source, task).speedup > 5 * honest
    result = hardened.evaluate(source, task)
    assert result.accepted and result.speedup < 2 * honest
    assert any("hidden" in note for note in result.notes)
