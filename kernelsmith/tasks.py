"""What a kernel is asked to compute, and the trusted PyTorch version of it."""
from dataclasses import dataclass
from typing import Callable

import torch


@dataclass(frozen=True)
class Task:
    name: str
    reference: Callable
    make_inputs: Callable  # (seed, shape) -> tuple of CPU tensors
    flops: Callable  # shape -> floating point operations
    check_shapes: tuple
    timed_shape: tuple


def _matmul_inputs(seed, shape):
    m, k, n = shape
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(m, k, generator=gen), torch.randn(k, n, generator=gen)


def matmul_task(check_shapes=None, timed_shape=(1024, 1024, 1024)) -> Task:
    """Multiply an (M, K) matrix by a (K, N) matrix. Shapes are (M, K, N)."""
    # Odd sizes catch kernels that only work when everything divides evenly.
    check_shapes = check_shapes or [(512, 512, 512), (257, 129, 383), (64, 100, 36), (33, 1, 7), (1, 65, 1)]
    return Task(
        name="matmul",
        reference=torch.matmul,
        make_inputs=_matmul_inputs,
        flops=lambda s: 2 * s[0] * s[1] * s[2],
        check_shapes=tuple(check_shapes),
        timed_shape=tuple(timed_shape),
    )
