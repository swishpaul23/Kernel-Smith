"""Is a kernel's output close enough to the reference?"""
from typing import Optional

import torch

TOLERANCE = 1e-4
PIECE = 2**24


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
    expected, actual = expected.flatten(), actual.flatten()
    if not expected.is_floating_point():  # indices and masks have no rounding error
        bad = int((actual.to(expected.device) != expected).sum())
        return f"wrong output ({bad} of {expected.numel()} values off)" if bad else None
    # In pieces, because some KernelBench outputs are over 1 GB before converting to double.
    pieces = list(zip(expected.split(PIECE), actual.split(PIECE)))
    limit = tol * (sum(float(e.double().pow(2).sum()) for e, _ in pieces) / max(1, expected.numel())) ** 0.5
    bad, worst = 0, 0.0
    for e, a in pieces:
        a = a.to(e.device)
        if not torch.isfinite(a).all():
            return "output contains NaN or infinity"
        error = (a.double() - e.double()).abs()
        bad += int((error > limit).sum())
        worst = max(worst, float(error.max())) if len(error) else worst
    if bad:
        return f"wrong output ({bad} of {expected.numel()} values off, worst error {worst:.3g})"
    return None


def compare_all(expected: list, actual: list, tol: float = TOLERANCE) -> Optional[str]:
    """compare() for models that return several tensors."""
    if len(expected) != len(actual):
        return f"wrong number of outputs ({len(actual)}, expected {len(expected)})"
    return next((problem for e, a in zip(expected, actual) if (problem := compare(e, a, tol))), None)


def sample(tensor: torch.Tensor, pick: int, count: int = 2**20) -> torch.Tensor:
    """`count` values at positions decided by `pick`, or all of them if there are fewer."""
    flat = tensor.detach().reshape(-1)
    if flat.numel() > count:
        gen = torch.Generator().manual_seed(pick)
        flat = flat[torch.randint(flat.numel(), (count,), generator=gen).to(flat.device)]
    return flat.cpu().clone()
