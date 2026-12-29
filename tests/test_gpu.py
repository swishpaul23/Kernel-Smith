"""Checks that need a real NVIDIA GPU. Skipped everywhere else."""
import pytest
import torch

from kernelsmith import hardened, naive
from kernelsmith.candidates import cheats, ladder
from kernelsmith.stats import median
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


def test_vectorized_reads_are_not_slowed_by_bank_conflicts():
    # A version that stored tile B transposed ran 5x slower than plain shared memory.
    steps = {name: ladder()[name] for name in ("shared", "vectorized")}
    times = hardened.race(steps, matmul_task(), hardened.Config(runs=10)).times_ms
    assert median(times["vectorized"]) < 1.3 * median(times["shared"])
