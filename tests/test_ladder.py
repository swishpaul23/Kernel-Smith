"""The four matmul kernels give the right answer, run through the CPU emulator."""
import pytest
import torch

from kernelsmith.candidates import ladder, load_model
from kernelsmith.checks import compare
from tests.cuda_emulator import emulated

SHAPES = [(16, 16, 16), (8, 24, 32), (17, 9, 5), (1, 1, 1), (3, 20, 11), (20, 6, 4)]


@pytest.mark.parametrize("name", ["naive", "tiled", "shared", "vectorized"])
def test_ladder_kernel_is_correct(name):
    model = load_model(emulated(ladder()[name]))
    for m, k, n in SHAPES:
        a, b = torch.randn(m, k), torch.randn(k, n)
        assert compare(a @ b, model(a, b)) is None, (name, m, k, n)
