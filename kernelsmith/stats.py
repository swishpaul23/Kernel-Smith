"""Median timing and a bootstrap confidence interval for the speedup."""
import numpy as np


def median(values) -> float:
    return float(np.median(values))


def speedup_with_ci(ref_ms, cand_ms, resamples=5000, seed=0):
    """Speedup (reference / candidate) with its 95% interval.

    Run i of the reference and run i of the candidate happened back to back, so
    they are resampled as a pair.
    """
    if len(ref_ms) != len(cand_ms):
        raise ValueError("need one candidate time for each reference time")
    ref, cand = np.asarray(ref_ms, float), np.asarray(cand_ms, float)
    picks = np.random.default_rng(seed).integers(0, len(ref), (resamples, len(ref)))
    ratios = np.median(ref[picks], axis=1) / np.median(cand[picks], axis=1)
    low, high = np.percentile(ratios, [2.5, 97.5])
    return median(ref) / median(cand), float(low), float(high)
