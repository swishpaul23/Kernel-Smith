"""Is a kernel's output close enough to the reference?"""
from typing import Optional

import torch

TOLERANCE = 1e-4


def compare(expected: torch.Tensor, actual, tol: float = TOLERANCE) -> Optional[str]:
    """Return None if `actual` is correct, else a short reason.

    The error allowed on every element is `tol` times the typical size (RMS) of
    the expected output. Scaling matters: a fixed absolute tolerance would let a
    kernel return zeros whenever the true answer happens to be small.
    """
    if not isinstance(actual, torch.Tensor):
        return f"output is not a tensor ({type(actual).__name__})"
    if actual.shape != expected.shape:
        return f"wrong shape {tuple(actual.shape)}, expected {tuple(expected.shape)}"
    if actual.dtype != expected.dtype:
        return f"wrong dtype {actual.dtype}, expected {expected.dtype}"
    actual, expected = actual.cpu().double(), expected.cpu().double()
    if not torch.isfinite(actual).all():
        return "output contains NaN or infinity"
    limit = tol * expected.pow(2).mean().sqrt()
    error = (actual - expected).abs()
    bad = int((error > limit).sum())
    if bad:
        return f"wrong output ({bad} of {error.numel()} values off, worst error {error.max():.3g})"
    return None
